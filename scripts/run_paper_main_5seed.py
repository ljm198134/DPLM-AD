#!/usr/bin/env python3
"""
Task 1: Official Paper Main Benchmark (5-seed x 1/2/4-shot across all 27 categories).

Locked final configuration:
  - Backbone: dinov3_vitl16 @ 512px, layers=[13..19] mean aggregation
  - Debiasing: 12 low-frequency probes, full-rank orthogonal complement B_perp (s=32)
  - Local Manifold: Cosine k-means++ M=12, K_c=12 exact hard-min (beta=0.0),
                    per-cluster OAS-shrunk Euclidean PCA (tau=0.95, r_max=192,
                    alpha=0.0, sigma_power=0.0, dof_norm=False)
  - Post-processing: Raw-feature-guided edge-preserving graph diffusion
                    (w_g=5, tau_g=0.1, eta=0.5, T=3) + bilinear upsample + Top-1% TVaR

Paired baselines:
  1. SubspaceAD (Exp0: global Euclidean PCA ev=0.99 + Gaussian sigma=4)
  2. Ours (LRM-AD: Euclid-M12, s=32)

Caches per-category test raw features `F_test` to disk so Task 1 (3 shots x 5 seeds)
and Task 2 (1-shot x 5 seeds x 6 ablations) run Backbone forward ONCE per category
while measuring exact per-image `Backbone (ms/img)`.

Outputs:
  - results/paper_main_5seed_raw.csv
  - results/paper_main_5seed_report.md
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from lrm_ad.manifold import LocalRiemannianManifold
from lrm_ad.pipeline import estimate_pca_params_memory_mb
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    NO_AUG_CATEGORIES,
    FastExactEvaluator,
    _sync_cuda,
    set_global_seed,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.core.pca import PCAModel
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.data.transforms import get_augmentation_transform
from src.subspacead.post_process.scoring import (
    calculate_anomaly_scores,
    post_process_map,
)

MAIN_COLS = [
    "dataset",
    "category",
    "k_shot",
    "seed",
    "method",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "Fit (ms)",
    "Backbone (ms/img)",
    "Scoring (ms/img)",
    "Inf Total (ms/img)",
    "Memory (MB)",
]

DEFAULT_TEST_CACHE_DIR = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_dinov3_vitl16_512"


def load_completed(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["dataset"]), str(r["category"]), int(r["k_shot"]), int(r["seed"]), str(r["method"]))
        for _, r in df.iterrows()
    }


def append_row(raw_csv: Path, row: Dict[str, Any]) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not raw_csv.exists() or raw_csv.stat().st_size == 0
    with open(raw_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MAIN_COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in MAIN_COLS})
        f.flush()


@torch.no_grad()
def load_or_extract_test_features(
    extractor: Optional[FeatureExtractor],
    ds_name: str,
    ds_root: str,
    cat: str,
    image_res: int,
    layers: List[int],
    batch_size: int,
    device: torch.device,
    cache_dir: Optional[Path] = DEFAULT_TEST_CACHE_DIR,
) -> Dict[str, Any]:
    """
    Extract test raw features `F_test` ONCE per category and cache to disk (.pt).
    Reused across all (k_shot, seed) in Task 1 and all ablations in Task 2.
    """
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{ds_name}__{cat}.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            test_raw_t = payload["test_raw_t"].to(dtype=torch.float32)
            return {
                "test_raw_t": test_raw_t,
                "test_raw_np": test_raw_t.numpy(),
                "img_labels": payload["img_labels"],
                "gt_masks": payload["gt_masks"],
                "backbone_ms": float(payload["backbone_ms"]),
                "from_cache": True,
            }

    assert extractor is not None, f"Cache miss at {cache_path} and no extractor provided."
    handler = get_dataset_handler(ds_name, ds_root, cat)
    test_paths = handler.get_test_paths()
    test_pils = [Image.open(p).convert("RGB") for p in test_paths]
    img_labels = [
        0 if ("good" in Path(p).parts or "Normal" in Path(p).parts) else 1
        for p in test_paths
    ]
    gt_masks: List[np.ndarray] = []
    for p in test_paths:
        gt_path = handler.get_ground_truth_path(p)
        if not gt_path or not os.path.exists(gt_path):
            gt_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
        else:
            gt_pil = Image.open(gt_path).convert("L").resize(
                (image_res, image_res), Image.Resampling.NEAREST
            )
            gt_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

    # Warmup 1st image before measuring per-image Backbone latency
    _ = extractor.extract_tokens(
        test_pils[:1], image_res, layers, "mean", [], False, False, return_saliency=False
    )
    _sync_cuda(device)
    t0 = time.perf_counter()
    te_chunks = []
    for st in range(0, len(test_pils), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            test_pils[st : st + batch_size],
            image_res,
            layers,
            "mean",
            [],
            False,
            False,
            return_saliency=False,
        )
        for j in range(toks_b.shape[0]):
            te_chunks.append(toks_b[j])
    _sync_cuda(device)
    backbone_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_pils), 1)
    test_raw_np = np.stack(te_chunks, axis=0).astype(np.float32)
    test_raw_t = torch.from_numpy(test_raw_np)

    if cache_path is not None:
        tmp_path = cache_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "test_raw_t": test_raw_t,
                "img_labels": img_labels,
                "gt_masks": gt_masks,
                "backbone_ms": backbone_ms,
            },
            tmp_path,
        )
        tmp_path.replace(cache_path)

    return {
        "test_raw_t": test_raw_t,
        "test_raw_np": test_raw_np,
        "img_labels": img_labels,
        "gt_masks": gt_masks,
        "backbone_ms": backbone_ms,
        "from_cache": False,
    }


@torch.no_grad()
def extract_train_kshot(
    extractor: FeatureExtractor,
    all_train_paths: List[str],
    cat: str,
    k_shot: int,
    seed: int,
    image_res: int,
    layers: List[int],
    aug_count: int,
    batch_size: int,
) -> Tuple[np.ndarray, float]:
    """
    Strictly aligned k-shot sampling + rotation augmentation (transistor disables aug).
    Returns `(train_raw_np, train_extract_ms)`.
    """
    set_global_seed(seed)
    paths = list(all_train_paths)
    random.shuffle(paths)
    chosen = paths[:k_shot]

    use_aug = (cat not in NO_AUG_CATEGORIES) and (aug_count > 0)
    aug_tf = get_augmentation_transform(["rotate"], image_res) if use_aug else None

    ref_imgs: List[Image.Image] = []
    for p in chosen:
        pil = Image.open(p).convert("RGB")
        ref_imgs.append(pil)
        if aug_tf is not None:
            for _ in range(aug_count):
                ref_imgs.append(aug_tf(pil))

    t0 = time.perf_counter()
    tr_chunks = []
    for st in range(0, len(ref_imgs), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            ref_imgs[st : st + batch_size],
            image_res,
            layers,
            "mean",
            [],
            False,
            False,
            return_saliency=False,
        )
        tr_chunks.append(toks_b.reshape(-1, toks_b.shape[-1]))
    tr_np = np.concatenate(tr_chunks, axis=0).astype(np.float32)
    extract_ms = (time.perf_counter() - t0) * 1000.0
    return tr_np, extract_ms


def run_subspace_ad(
    train_raw_np: np.ndarray,
    test_raw_np: np.ndarray,
    image_res: int,
) -> Tuple[List[np.ndarray], List[float], float, float, float]:
    n_tokens, d_raw = train_raw_np.shape
    batch_tok = 4096

    def _gen():
        for st in range(0, n_tokens, batch_tok):
            yield train_raw_np[st : st + batch_tok]

    t_fit0 = time.perf_counter()
    pca_params = PCAModel(k=None, ev=0.99, whiten=False).fit(
        _gen, d_raw, n_tokens, (n_tokens + batch_tok - 1) // batch_tok
    )
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0
    mem_mb = estimate_pca_params_memory_mb(pca_params)

    n_test, h_p, w_p, _ = test_raw_np.shape
    t_sc0 = time.perf_counter()
    maps, scores = [], []
    for i in range(n_test):
        sc = calculate_anomaly_scores(
            test_raw_np[i].reshape(-1, d_raw), pca_params, "reconstruction", drop_k=0
        )
        amap = post_process_map(sc.reshape(h_p, w_p), image_res, blur=True)
        maps.append(amap)
        scores.append(float(tvar_image_score(amap, rho=1.0)))
    sc_ms = ((time.perf_counter() - t_sc0) * 1000.0) / max(n_test, 1)
    return maps, scores, fit_ms, sc_ms, mem_mb


@torch.no_grad()
def run_ours_lrm_ad(
    train_raw_np: np.ndarray,
    test_raw_t: torch.Tensor,
    debiaser: OrthogonalPositionDebiaser,
    diffuser: EdgePreservingGraphDiffusion,
    n_clusters: int,
    tau: float,
    r_max: int,
    seed: int,
    image_res: int,
    device: torch.device,
    metric: str = "cone_euclidean",
    post_smooth: str = "manifold_diffusion",
) -> Tuple[List[np.ndarray], List[float], float, float, float]:
    _sync_cuda(device)
    t_fit0 = time.perf_counter()
    tr_t = torch.from_numpy(train_raw_np).to(device=device, dtype=torch.float32)
    tr_deb, _ = debiaser.transform(tr_t)
    mf = LocalRiemannianManifold(
        n_clusters=n_clusters,
        tau=tau,
        r_max=r_max,
        shrinkage="oas",
        metric=metric,
        seed=seed,
        device=device,
    ).fit(tr_deb)
    _sync_cuda(device)
    fit_ms = (time.perf_counter() - t_fit0) * 1000.0
    mem_mb = mf.memory_footprint_mb()

    n_test = test_raw_t.shape[0]
    # Warmup 1st test image before timing scoring
    f0 = test_raw_t[0].to(device=device, dtype=torch.float32)
    d0, _ = debiaser.transform(f0)
    _ = mf.score(d0, k_c=n_clusters, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
    _sync_cuda(device)

    t_sc0 = time.perf_counter()
    maps, scores = [], []
    for i in range(n_test):
        f_raw = test_raw_t[i].to(device=device, dtype=torch.float32)
        f_deb, _ = debiaser.transform(f_raw)
        s0 = mf.score(
            f_deb,
            k_c=n_clusters,
            alpha=0.0,
            beta=0.0,
            sigma_power=0.0,
            dof_norm=False,
        )
        if post_smooth == "manifold_diffusion":
            s_d = diffuser.diffuse(f_raw, s0)
            amap = (
                upsample_anomaly_map(s_d, target_size=(image_res, image_res))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        elif post_smooth == "gaussian":
            amap = post_process_map(
                s0.detach().cpu().numpy().astype(np.float32), image_res, blur=True
            )
        else:
            amap = (
                upsample_anomaly_map(s0, target_size=(image_res, image_res))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
        maps.append(amap)
        scores.append(float(tvar_image_score(amap, rho=1.0)))
    _sync_cuda(device)
    sc_ms = ((time.perf_counter() - t_sc0) * 1000.0) / max(n_test, 1)
    return maps, scores, fit_ms, sc_ms, mem_mb


def write_main_report(raw_csv: Path, report_path: Path, args: argparse.Namespace) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]
    ours_name = "Ours (LRM-AD)"
    base_name = "SubspaceAD"

    lines: List[str] = []
    lines.append("# 论文主表全量正式评测报告：`SubspaceAD` vs `Ours (LRM-AD: Euclid-M12, s=32)`")
    lines.append("")
    lines.append(
        f"*(Backbone: `{args.backbone}` @ `{args.image_res}px`, `layers=[13..19]`, "
        f"Shots: `{args.shots}`, Seeds: `{args.seeds}`, `M={args.num_clusters}`, `s={args.debias_rank}`, "
        f"`tau={args.pca_tau}`, `r_max={args.r_max}`, `shrinkage='oas'`, `K_c={args.num_clusters}`, "
        f"`beta=0.0`, `alpha=0.0`, `sigma_power=0.0`, `dof_norm=False`, `diff=(w=5, tau=0.1, eta=0.5, T=3)`)*"
    )
    lines.append("")

    def _seed_mean_std(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        # Standard benchmark convention: macro-average over categories per seed, then mean +/- std across seeds
        sm = sub.groupby("seed")[col].mean()
        mu = float(sm.mean())
        sd = float(sm.std(ddof=1)) if len(sm) > 1 else 0.0
        return mu, sd

    for scope_title, scope_df in [
        ("一、All 27 Categories (MVTec-AD 15 + VisA 12)", df),
        ("二、MVTec-AD (15 Categories)", df[df["dataset"] == "mvtec_ad"]),
        ("三、VisA (12 Categories)", df[df["dataset"] == "visa"]),
    ]:
        if scope_df.empty:
            continue
        lines.append(f"## {scope_title}")
        lines.append("")
        lines.append(
            "| Shot | Method | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | Composite (%) | Fit (ms) | Backbone (ms) | Scoring (ms) | Inf Total (ms) | Mem (MB) |"
        )
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k in sorted(scope_df["k_shot"].unique()):
            for m in [base_name, ours_name]:
                sub = scope_df[(scope_df["k_shot"] == k) & (scope_df["method"] == m)]
                if sub.empty:
                    continue
                m_cells = []
                for col in metrics:
                    mu, sd = _seed_mean_std(sub, col)
                    m_cells.append(f"{mu * 100:.2f} ± {sd * 100:.2f}")
                fit_m = float(sub["Fit (ms)"].mean())
                bb_m = float(sub["Backbone (ms/img)"].mean())
                sc_m = float(sub["Scoring (ms/img)"].mean())
                inf_m = float(sub["Inf Total (ms/img)"].mean())
                mem_m = float(sub["Memory (MB)"].mean())
                lbl = f"**{m}**" if m == ours_name else m
                lines.append(
                    f"| {k}-shot | {lbl} | {m_cells[0]} | {m_cells[1]} | {m_cells[2]} | "
                    f"{m_cells[3]} | **{m_cells[4]}** | {fit_m:.1f} | {bb_m:.2f} | {sc_m:.2f} | {inf_m:.2f} | {mem_m:.3f} |"
                )
            sub0 = scope_df[(scope_df["k_shot"] == k) & (scope_df["method"] == base_name)]
            sub1 = scope_df[(scope_df["k_shot"] == k) & (scope_df["method"] == ours_name)]
            if not sub0.empty and not sub1.empty:
                d_cells = []
                for col in metrics:
                    mu0, _ = _seed_mean_std(sub0, col)
                    mu1, _ = _seed_mean_std(sub1, col)
                    d_cells.append(f"**{(mu1 - mu0) * 100:+.2f}**")
                lines.append(
                    f"| {k}-shot | *Δ (Ours − SubspaceAD)* | {d_cells[0]} | {d_cells[1]} | {d_cells[2]} | "
                    f"{d_cells[3]} | {d_cells[4]} | - | - | - | - | - |"
                )
        lines.append("")

    # Per-category 5-seed mean tables for each shot
    for k in sorted(df["k_shot"].unique()):
        lines.append(f"## 四、逐类 {k}-shot（5-Seed 均值）明细表")
        lines.append("")
        lines.append(
            "| Dataset | Category | SubspaceAD I-AUROC | Ours I-AUROC | Δ I | SubspaceAD P-AUROC | Ours P-AUROC | SubspaceAD PRO | Ours PRO | Δ PRO | SubspaceAD Comp | Ours Comp | Δ Comp |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        dfk = df[df["k_shot"] == k]
        wins = 0
        total_c = 0
        for ds_n in ("mvtec_ad", "visa"):
            for cat in sorted(dfk[dfk["dataset"] == ds_n]["category"].unique()):
                s0 = dfk[(dfk["dataset"] == ds_n) & (dfk["category"] == cat) & (dfk["method"] == base_name)]
                s1 = dfk[(dfk["dataset"] == ds_n) & (dfk["category"] == cat) & (dfk["method"] == ours_name)]
                if s0.empty or s1.empty:
                    continue
                total_c += 1
                i0, i1 = float(s0["I-AUROC"].mean()), float(s1["I-AUROC"].mean())
                p0, p1 = float(s0["P-AUROC"].mean()), float(s1["P-AUROC"].mean())
                r0, r1 = float(s0["PRO"].mean()), float(s1["PRO"].mean())
                c0, c1 = float(s0["Composite"].mean()), float(s1["Composite"].mean())
                if c1 >= c0 - 1e-6:
                    wins += 1
                lines.append(
                    f"| {ds_n} | `{cat}` | {i0*100:.2f} | **{i1*100:.2f}** | {(i1-i0)*100:+.2f} | "
                    f"{p0*100:.2f} | **{p1*100:.2f}** | {r0*100:.2f} | **{r1*100:.2f}** | {(r1-r0)*100:+.2f} | "
                    f"{c0*100:.2f} | **{c1*100:.2f}** | {(c1-c0)*100:+.2f} |"
                )
        lines.append("")
        if total_c > 0:
            lines.append(f"- {k}-shot Composite 胜率：**{wins} / {total_c}** 类持平或超越 `SubspaceAD`。")
            lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 1: Official 5-seed x 1/2/4-shot Paper Main Benchmark.")
    parser.add_argument("--debias_rank", type=int, default=32)
    parser.add_argument("--num_clusters", type=int, default=12)
    parser.add_argument("--pca_tau", type=float, default=0.95)
    parser.add_argument("--r_max", type=int, default=192)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--datasets", type=str, nargs="+", default=["mvtec_ad", "visa"])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--test_cache_dir", type=str, default=str(DEFAULT_TEST_CACHE_DIR))
    parser.add_argument("--raw_csv", type=str, default="results/paper_main_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/paper_main_5seed_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Task 1] Using device: {device} | Config: Euclid-M{args.num_clusters}, s={args.debias_rank}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    test_cache_dir = Path(args.test_cache_dir)

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    debiaser = OrthogonalPositionDebiaser(
        position_rank=args.debias_rank,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")

    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    completed = load_completed(raw_csv)
    t_all = time.perf_counter()

    for ds_name in args.datasets:
        ds_root = ds_paths[ds_name]
        cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
        print(f"\n==================== Task 1 Main Benchmark: {ds_name} ({len(cats)} cats) ====================")

        for idx_c, cat in enumerate(cats, 1):
            needed_jobs = [
                (k, sd)
                for k in args.shots
                for sd in args.seeds
                if (
                    (ds_name, cat, k, sd, "SubspaceAD") not in completed
                    or (ds_name, cat, k, sd, "Ours (LRM-AD)") not in completed
                )
            ]
            if not needed_jobs:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: already completed, skipping.")
                continue

            t_cat = time.perf_counter()
            handler = get_dataset_handler(ds_name, ds_root, cat)
            all_train_paths = handler.get_train_paths()
            te_data = load_or_extract_test_features(
                extractor,
                ds_name,
                ds_root,
                cat,
                args.image_res,
                layers,
                args.extract_batch_size,
                device,
                cache_dir=test_cache_dir,
            )
            evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
            bb_ms = te_data["backbone_ms"]
            tag_cache = "CACHE" if te_data["from_cache"] else "EXTRACTED"
            print(
                f"\n  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} "
                f"(N_test={len(te_data['img_labels'])}, F_test={tag_cache}, bb={bb_ms:.2f}ms/img)"
            )

            for k_shot, sd in needed_jobs:
                need_base = (ds_name, cat, k_shot, sd, "SubspaceAD") not in completed
                need_ours = (ds_name, cat, k_shot, sd, "Ours (LRM-AD)") not in completed

                tr_np, _ = extract_train_kshot(
                    extractor,
                    all_train_paths,
                    cat,
                    k_shot,
                    sd,
                    args.image_res,
                    layers,
                    args.aug_count,
                    args.extract_batch_size,
                )

                met0 = met1 = None
                if need_base:
                    m0, sc0, fit0, sc_ms0, mem0 = run_subspace_ad(
                        tr_np, te_data["test_raw_np"], args.image_res
                    )
                    met0 = evaluator.evaluate(m0, sc0)
                    append_row(
                        raw_csv,
                        {
                            "dataset": ds_name,
                            "category": cat,
                            "k_shot": k_shot,
                            "seed": sd,
                            "method": "SubspaceAD",
                            **met0,
                            "Fit (ms)": fit0,
                            "Backbone (ms/img)": bb_ms,
                            "Scoring (ms/img)": sc_ms0,
                            "Inf Total (ms/img)": bb_ms + sc_ms0,
                            "Memory (MB)": mem0,
                        },
                    )
                    completed.add((ds_name, cat, k_shot, sd, "SubspaceAD"))

                if need_ours:
                    m1, sc1, fit1, sc_ms1, mem1 = run_ours_lrm_ad(
                        tr_np,
                        te_data["test_raw_t"],
                        debiaser,
                        diffuser,
                        args.num_clusters,
                        args.pca_tau,
                        args.r_max,
                        sd,
                        args.image_res,
                        device,
                    )
                    met1 = evaluator.evaluate(m1, sc1)
                    append_row(
                        raw_csv,
                        {
                            "dataset": ds_name,
                            "category": cat,
                            "k_shot": k_shot,
                            "seed": sd,
                            "method": "Ours (LRM-AD)",
                            **met1,
                            "Fit (ms)": fit1,
                            "Backbone (ms/img)": bb_ms,
                            "Scoring (ms/img)": sc_ms1,
                            "Inf Total (ms/img)": bb_ms + sc_ms1,
                            "Memory (MB)": mem1,
                        },
                    )
                    completed.add((ds_name, cat, k_shot, sd, "Ours (LRM-AD)"))

                if met0 is not None and met1 is not None:
                    print(
                        f"    k={k_shot} s={sd} | SubspaceAD: I={met0['I-AUROC']:.4f} Comp={met0['Composite']:.4f} "
                        f"| Ours: I={met1['I-AUROC']:.4f} ({met1['I-AUROC']-met0['I-AUROC']:+.4f}) "
                        f"Comp={met1['Composite']:.4f} ({met1['Composite']-met0['Composite']:+.4f})"
                    )

            print(f"  --> {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")
            write_main_report(raw_csv, report_path, args)

    print(f"\n[Task 1 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_main_report(raw_csv, report_path, args)


if __name__ == "__main__":
    main()
