#!/usr/bin/env python3
"""
Exp 1: Same-Backbone Paired Benchmark vs LocalSubspaceAD + Orthogonal Stacking + P-AUPR.

Backbone: `dinov3_vitl16 @ 512px`, All 27 categories (MVTec-AD 15 + VisA 12), 5 seeds `0..4`.

Phase A (1-shot x 5 seeds — runs FIRST across all 27 categories):
  1. SubspaceAD (layers=13..19 avg, M=1, Gauss) — adds P-AUPR
  2. DPLM-AD (Ours) (layers=13..19 avg, s=32, M=12, OAS, tau=0.95, r_max=192, Diff, no-crop) — adds P-AUPR
  3. LocalSubspaceAD (K=12, same budget) (layers={16,20,24}, tau=0.99, pooled sigma_l^2, Gauss, crop_border_2=True)
  4. LocalSubspaceAD (K=128, official) (same, crop_border_2=True; PLUS companion row `LocalSubspaceAD (K=128, no-crop)`)
  5. LocalSubspaceAD (K=12) + Debias (s=32)
  6. LocalSubspaceAD (K=12) + Debias (s=32) + Graph Diffusion

Phase B (2-shot & 4-shot x 5 seeds — runs SECOND across all 27 categories):
  Core 3 paired methods:
    - SubspaceAD
    - LocalSubspaceAD (K=128, official) (+ companion `LocalSubspaceAD (K=128, no-crop)`)
    - DPLM-AD (Ours)

Records all 6 metrics (I-AUROC, I-AUPR, P-AUROC, P-AUPR, PRO, Composite) +
exact CUDA-synchronized Fit (s/cat), Backbone (ms/img), Scoring (ms/img),
Total Inf (ms/img), Memory FP32 (MB), and Memory FP16 (MB).

Outputs:
  - results/vs_localsubspace_5seed_raw.csv
  - results/vs_localsubspace_5seed_report.md
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import EdgePreservingGraphDiffusion
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    FastExactEvaluator,
    _sync_cuda,
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    load_or_extract_test_features,
    run_ours_lrm_ad,
    run_subspace_ad,
)
from src.local_subspace_ad import (
    DPLM_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
    LocalSubspaceAD,
    extract_train_kshot_dual,
    fit_multilayer_debiasers,
    load_or_extract_test_multilayer,
)
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.core.pca import PCAModel
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.post_process.scoring import calculate_anomaly_scores, post_process_map
from lrm_ad.diffusion import tvar_image_score

COLS = [
    "dataset",
    "category",
    "k_shot",
    "seed",
    "method",
    "I-AUROC",
    "I-AUROC_nocrop",
    "I-AUPR",
    "P-AUROC",
    "P-AUPR",
    "PRO",
    "Composite",
    "Fit (s)",
    "Backbone (ms/img)",
    "Scoring (ms/img)",
    "Total Inf (ms/img)",
    "Memory FP32 (MB)",
    "Memory FP16 (MB)",
]

M_SUB = "SubspaceAD"
M_OURS = "DPLM-AD (Ours)"
M_LS12 = "LocalSubspaceAD (K=12)"
M_LS128 = "LocalSubspaceAD (K=128, official)"
M_LS128_NC = "LocalSubspaceAD (K=128, no-crop)"
M_LS12_DEB = "LocalSubspaceAD (K=12) + Debias"
M_LS12_FULL = "LocalSubspaceAD (K=12) + Debias + Diff"
M_LS128_DEB = "LocalSubspaceAD (K=128) + Debias"
M_LS128_FULL = "LocalSubspaceAD (K=128) + Debias + Diff"

METHODS_1SHOT = [
    M_SUB,
    M_LS12,
    M_LS128,
    M_LS128_NC,
    M_LS12_DEB,
    M_LS12_FULL,
    M_LS128_DEB,
    M_LS128_FULL,
    M_OURS,
]
METHODS_24SHOT = [M_SUB, M_LS128, M_LS128_NC, M_OURS]


def load_done(raw_csv: Path) -> set:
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
        w = csv.DictWriter(f, fieldnames=COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in COLS})
        f.flush()


def run_subspace_ad_exact_mem(
    train_raw_np: np.ndarray,
    test_raw_np: np.ndarray,
    image_res: int,
) -> Tuple[List[np.ndarray], List[float], float, float, float, float]:
    """Run SubspaceAD and compute exact stored FP32/FP16 memory of B:[D,k] + mu:[D]."""
    n_tokens, d_raw = train_raw_np.shape
    batch_tok = 4096

    def _gen():
        for st in range(0, n_tokens, batch_tok):
            yield train_raw_np[st : st + batch_tok]

    t_fit0 = time.perf_counter()
    pca_params = PCAModel(k=None, ev=0.99, whiten=False).fit(
        _gen, d_raw, n_tokens, (n_tokens + batch_tok - 1) // batch_tok
    )
    fit_s = time.perf_counter() - t_fit0

    k_ret = int(pca_params["k"])
    n_params = d_raw * k_ret + d_raw
    mem_fp32 = float(n_params * 4) / (1024.0 * 1024.0)
    mem_fp16 = float(n_params * 2) / (1024.0 * 1024.0)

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
    return maps, scores, fit_s, sc_ms, mem_fp32, mem_fp16


def _paired_stats(df_sub: pd.DataFrame, m_a: str, m_b: str, col: str) -> Tuple[float, float, float, float]:
    """
    Compute paired difference (m_a - m_b) across seeds (seed-level macro means) and across categories
    (category-level seed means), returning `(delta_pp, seed_std_pp, p_seed, p_cat)`.
    """
    sa = df_sub[df_sub["method"] == m_a]
    sb = df_sub[df_sub["method"] == m_b]
    if sa.empty or sb.empty:
        return np.nan, np.nan, np.nan, np.nan

    # Seed-level paired test
    ma_s = sa.groupby("seed")[col].mean()
    mb_s = sb.groupby("seed")[col].mean()
    common_s = ma_s.index.intersection(mb_s.index)
    diffs_s = (ma_s.loc[common_s] - mb_s.loc[common_s]).values * 100.0
    delta_pp = float(np.mean(diffs_s))
    std_pp = float(np.std(diffs_s, ddof=1)) if len(diffs_s) > 1 else 0.0
    if len(diffs_s) > 1 and np.std(diffs_s, ddof=1) > 1e-12:
        p_seed = float(stats.ttest_rel(ma_s.loc[common_s], mb_s.loc[common_s]).pvalue)
    else:
        p_seed = 1.0

    # Category-level paired test (averaging seeds per category first)
    ma_c = sa.groupby(["dataset", "category"])[col].mean()
    mb_c = sb.groupby(["dataset", "category"])[col].mean()
    common_c = ma_c.index.intersection(mb_c.index)
    if len(common_c) > 1:
        p_cat = float(stats.ttest_rel(ma_c.loc[common_c], mb_c.loc[common_c]).pvalue)
    else:
        p_cat = 1.0
    return delta_pp, std_pp, p_seed, p_cat


def write_report(raw_csv: Path, report_path: Path, seeds: List[int]) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    if df.empty:
        return

    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR", "PRO", "Composite"]

    def _seed_mean_std(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        sm = sub.groupby("seed")[col].mean()
        mu = float(sm.mean())
        sd = float(sm.std(ddof=1)) if len(sm) > 1 else 0.0
        return mu, sd

    lines: List[str] = []
    lines.append("# 实验 1 报告：DPLM-AD vs. LocalSubspaceAD 同骨干（DINOv3-L/16 @ 512px）配对决战与正交叠加")
    lines.append("")
    lines.append(
        f"*(All 27 Categories: MVTec-AD 15 + VisA 12 | Seeds: `{seeds}` | 含 `P-AUPR` 补齐、官方裁边量化及真实 CUDA 同步耗时与 FP32/FP16 存储)*"
    )
    lines.append("")

    for scope_title, scope_df in [
        ("一、All 27 Categories (MVTec-AD 15 + VisA 12)", df),
        ("二、MVTec-AD (15 Categories)", df[df["dataset"] == "mvtec_ad"]),
        ("三、VisA (12 Categories)", df[df["dataset"] == "visa"]),
    ]:
        if scope_df.empty:
            continue
        lines.append(f"## {scope_title}")
        lines.append("")
        for k_shot in sorted(scope_df["k_shot"].unique()):
            dfk = scope_df[scope_df["k_shot"] == k_shot]
            m_list = METHODS_1SHOT if k_shot == 1 else METHODS_24SHOT
            n_cats_k = dfk.groupby(["dataset", "category"]).ngroups
            lines.append(f"### {k_shot}-shot ({n_cats_k} categories)")
            lines.append("")
            lines.append(
                "| Method | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | P-AUPR (%) | PRO (%) | Composite (%) | Fit (s) | Scoring (ms) | Total Inf (ms) | Mem FP32 (MB) | Mem FP16 (MB) |"
            )
            lines.append(
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
            )
            for m in m_list:
                sub = dfk[dfk["method"] == m]
                if sub.empty:
                    continue
                cells = []
                for col in metrics:
                    mu, sd = _seed_mean_std(sub, col)
                    cells.append(f"{mu*100:.2f} ± {sd*100:.2f}")
                fit_s = float(sub["Fit (s)"].mean())
                sc_ms = float(sub["Scoring (ms/img)"].mean())
                tot_ms = float(sub["Total Inf (ms/img)"].mean())
                m32 = float(sub["Memory FP32 (MB)"].mean())
                m16 = float(sub["Memory FP16 (MB)"].mean())
                lbl = f"**{m}**" if m in (M_OURS, M_LS12_FULL, M_LS128_FULL) else m
                lines.append(
                    f"| {lbl} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | **{cells[5]}** | "
                    f"{fit_s:.2f} | {sc_ms:.2f} | {tot_ms:.2f} | {m32:.2f} | {m16:.2f} |"
                )
            lines.append("")

            # Paired significance block
            pairs = [(M_OURS, M_LS128), (M_OURS, M_LS128_NC)]
            if k_shot == 1:
                pairs.extend([
                    (M_LS12_DEB, M_LS128),
                    (M_LS12_FULL, M_LS128),
                    (M_LS128_DEB, M_LS128),
                    (M_LS128_FULL, M_LS128),
                    (M_LS128, M_LS128_NC),
                ])
            lines.append(f"**{k_shot}-shot 配对差值与显著性检验（Δ mean ± seed-std, seed-paired p / cat-paired p）：**")
            lines.append("")
            lines.append("| Comparison (A − B) | Δ I-AUROC | Δ P-AUPR | Δ PRO | Δ Composite | Fit Ratio (B/A) | Mem Ratio (B/A) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
            for ma, mb in pairs:
                sa = dfk[dfk["method"] == ma]
                sb = dfk[dfk["method"] == mb]
                if sa.empty or sb.empty:
                    continue
                p_cells = []
                for col in ("I-AUROC", "P-AUPR", "PRO", "Composite"):
                    d_pp, s_pp, ps, pc = _paired_stats(dfk, ma, mb, col)
                    p_cells.append(f"{d_pp:+.2f} ± {s_pp:.2f} (p_s={ps:.3g}, p_c={pc:.3g})")
                fit_ratio = float(sb["Fit (s)"].mean()) / max(float(sa["Fit (s)"].mean()), 1e-6)
                mem_ratio = float(sb["Memory FP32 (MB)"].mean()) / max(float(sa["Memory FP32 (MB)"].mean()), 1e-6)
                lines.append(
                    f"| `{ma}` − `{mb}` | {p_cells[0]} | {p_cells[1]} | {p_cells[2]} | {p_cells[3]} | {fit_ratio:.2f}× | {mem_ratio:.2f}× |"
                )
            lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 1: 5-seed Paired Benchmark vs LocalSubspaceAD.")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--datasets", type=str, nargs="+", default=["mvtec_ad", "visa"])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--raw_csv", type=str, default="results/vs_localsubspace_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/vs_localsubspace_5seed_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    ds_paths = {
        "mvtec_ad": str(REPO_ROOT / args.mvtec_root),
        "visa": str(REPO_ROOT / args.visa_root),
    }
    lsad_cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_dinov3_vitl16_512_L16_20_24"

    print("=" * 88)
    print(f"[Exp 1] Full Paired Benchmark vs LocalSubspaceAD | Shots={args.shots} | Seeds={args.seeds}")
    print("=" * 88)

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )
    deb_dplm = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=list(DPLM_LAYERS_0INDEXED), agg_method="mean")
    deb_lsad = fit_multilayer_debiasers(
        extractor,
        resolution=args.image_res,
        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_multilayer_L16_20_24",
        probe_seed=0,
    )
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)

    done = load_done(raw_csv)
    t_all = time.perf_counter()

    # Strictly run shot-by-shot (1-shot all 6 variants FIRST across all 27 cats, then 2-shot, then 4-shot!)
    for k_shot in args.shots:
        req_methods = METHODS_1SHOT if k_shot == 1 else METHODS_24SHOT
        print(f"\n==================== Exp 1 Phase: {k_shot}-shot ({len(req_methods)} variants) ====================")
        t_shot = time.perf_counter()

        for ds_name in args.datasets:
            ds_root = ds_paths[ds_name]
            cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])

            for idx_c, cat in enumerate(cats, 1):
                needed_seeds = [
                    sd
                    for sd in args.seeds
                    if any((ds_name, cat, k_shot, sd, m) not in done for m in req_methods)
                ]
                if not needed_seeds:
                    print(f"  [k={k_shot}] [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: completed, skipping.")
                    continue

                t_cat = time.perf_counter()
                handler = get_dataset_handler(ds_name, ds_root, cat)
                train_paths = handler.get_train_paths()

                te_dplm = load_or_extract_test_features(
                    extractor,
                    ds_name,
                    ds_root,
                    cat,
                    args.image_res,
                    list(DPLM_LAYERS_0INDEXED),
                    args.batch_size,
                    device,
                    cache_dir=DEFAULT_TEST_CACHE_DIR,
                )
                te_lsad = load_or_extract_test_multilayer(
                    extractor,
                    ds_name,
                    ds_root,
                    cat,
                    image_res=args.image_res,
                    layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                    batch_size=args.batch_size,
                    device=device,
                    cache_dir=lsad_cache_dir,
                )
                evaluator = FastExactEvaluator(te_lsad["img_labels"], te_lsad["gt_masks"], device)
                bb_dplm = te_dplm["backbone_ms"]
                bb_lsad = te_lsad["backbone_ms"]

                print(
                    f"\n  [k={k_shot}] [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} "
                    f"(N_test={len(te_lsad['img_labels'])}, seeds={needed_seeds}, "
                    f"lsad_cache={te_lsad['from_cache']})"
                )

                for sd in needed_seeds:
                    tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
                        extractor,
                        train_paths,
                        cat=cat,
                        k_shot=k_shot,
                        seed=sd,
                        image_res=args.image_res,
                        aug_count=args.aug_count,
                        batch_size=args.batch_size,
                    )

                    # 1. SubspaceAD
                    if (ds_name, cat, k_shot, sd, M_SUB) not in done:
                        m0, sc0, fit0_s, sc0_ms, m32, m16 = run_subspace_ad_exact_mem(
                            tr_dplm_np, te_dplm["test_raw_np"], args.image_res
                        )
                        met0 = evaluator.evaluate(m0, sc0)
                        append_row(
                            raw_csv,
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "k_shot": k_shot,
                                "seed": sd,
                                "method": M_SUB,
                                **met0,
                                "I-AUROC_nocrop": met0["I-AUROC"],
                                "Fit (s)": fit0_s,
                                "Backbone (ms/img)": bb_dplm,
                                "Scoring (ms/img)": sc0_ms,
                                "Total Inf (ms/img)": bb_dplm + sc0_ms,
                                "Memory FP32 (MB)": m32,
                                "Memory FP16 (MB)": m16,
                            },
                        )
                        done.add((ds_name, cat, k_shot, sd, M_SUB))

                    # 2. DPLM-AD (Ours)
                    if (ds_name, cat, k_shot, sd, M_OURS) not in done:
                        m1, sc1, fit1_ms, sc1_ms, m32 = run_ours_lrm_ad(
                            tr_dplm_np,
                            te_dplm["test_raw_t"],
                            deb_dplm,
                            diffuser,
                            n_clusters=12,
                            tau=0.95,
                            r_max=192,
                            seed=sd,
                            image_res=args.image_res,
                            device=device,
                        )
                        met1 = evaluator.evaluate(m1, sc1)
                        append_row(
                            raw_csv,
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "k_shot": k_shot,
                                "seed": sd,
                                "method": M_OURS,
                                **met1,
                                "I-AUROC_nocrop": met1["I-AUROC"],
                                "Fit (s)": fit1_ms / 1000.0,
                                "Backbone (ms/img)": bb_dplm,
                                "Scoring (ms/img)": sc1_ms,
                                "Total Inf (ms/img)": bb_dplm + sc1_ms,
                                "Memory FP32 (MB)": m32,
                                "Memory FP16 (MB)": m32 * 0.5,
                            },
                        )
                        done.add((ds_name, cat, k_shot, sd, M_OURS))

                    # Helper for LocalSubspaceAD variants
                    def _run_lsad_variant(
                        m_name: str,
                        k_val: int,
                        use_deb: bool,
                        use_diff: bool,
                        also_log_nocrop_name: str = "",
                    ) -> None:
                        need_main = (ds_name, cat, k_shot, sd, m_name) not in done
                        need_nc = bool(also_log_nocrop_name) and (
                            (ds_name, cat, k_shot, sd, also_log_nocrop_name) not in done
                        )
                        if not need_main and not need_nc:
                            return
                        mdl = LocalSubspaceAD(
                            n_clusters=k_val,
                            tau=0.99,
                            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                            ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
                            crop_border_2=True,
                            debiasers=deb_lsad if use_deb else None,
                            diffuser=diffuser if use_diff else None,
                            diffuse_guide="layer20",
                            chunk_size=16,
                            seed=sd,
                            device=device,
                        )
                        _sync_cuda(device)
                        tf0 = time.perf_counter()
                        mdl.fit(tr_lsad_dict)
                        _sync_cuda(device)
                        fit_s = time.perf_counter() - tf0
                        maps, sc_crop, sc_nc, sc_ms = mdl.score_dataset(
                            te_lsad["test_layers"], image_res=args.image_res, crop_border_2=True
                        )
                        met_c = evaluator.evaluate(maps, sc_crop)
                        i_auc_nc = float(roc_auc_score(evaluator.img_labels, sc_nc))
                        i_ap_nc = float(average_precision_score(evaluator.img_labels, sc_nc))
                        met_nc = {
                            "I-AUROC": i_auc_nc,
                            "I-AUPR": i_ap_nc,
                            "P-AUROC": met_c["P-AUROC"],
                            "P-AUPR": met_c["P-AUPR"],
                            "PRO": met_c["PRO"],
                            "Composite": (i_auc_nc + met_c["P-AUROC"] + met_c["PRO"]) / 3.0,
                        }
                        m32 = mdl.memory_footprint_mb("fp32")
                        m16 = mdl.memory_footprint_mb("fp16")

                        if need_main:
                            append_row(
                                raw_csv,
                                {
                                    "dataset": ds_name,
                                    "category": cat,
                                    "k_shot": k_shot,
                                    "seed": sd,
                                    "method": m_name,
                                    **met_c,
                                    "I-AUROC_nocrop": met_nc["I-AUROC"],
                                    "Fit (s)": fit_s,
                                    "Backbone (ms/img)": bb_lsad,
                                    "Scoring (ms/img)": sc_ms,
                                    "Total Inf (ms/img)": bb_lsad + sc_ms,
                                    "Memory FP32 (MB)": m32,
                                    "Memory FP16 (MB)": m16,
                                },
                            )
                            done.add((ds_name, cat, k_shot, sd, m_name))
                        if need_nc:
                            append_row(
                                raw_csv,
                                {
                                    "dataset": ds_name,
                                    "category": cat,
                                    "k_shot": k_shot,
                                    "seed": sd,
                                    "method": also_log_nocrop_name,
                                    **met_nc,
                                    "I-AUROC_nocrop": met_nc["I-AUROC"],
                                    "Fit (s)": fit_s,
                                    "Backbone (ms/img)": bb_lsad,
                                    "Scoring (ms/img)": sc_ms,
                                    "Total Inf (ms/img)": bb_lsad + sc_ms,
                                    "Memory FP32 (MB)": m32,
                                    "Memory FP16 (MB)": m16,
                                },
                            )
                            done.add((ds_name, cat, k_shot, sd, also_log_nocrop_name))

                    # 4. LocalSubspaceAD (K=128, official + no-crop)
                    _run_lsad_variant(M_LS128, 128, False, False, also_log_nocrop_name=M_LS128_NC)

                    # 3, 5, 6, 7, 8: 1-shot extra & equal-capacity K=128 orthogonal stacking variants
                    if k_shot == 1:
                        _run_lsad_variant(M_LS12, 12, False, False)
                        _run_lsad_variant(M_LS12_DEB, 12, True, False)
                        _run_lsad_variant(M_LS12_FULL, 12, True, True)

                        need_128_deb = (ds_name, cat, k_shot, sd, M_LS128_DEB) not in done
                        need_128_full = (ds_name, cat, k_shot, sd, M_LS128_FULL) not in done
                        if need_128_deb or need_128_full:
                            mdl128 = LocalSubspaceAD(
                                n_clusters=128,
                                tau=0.99,
                                layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                                ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
                                crop_border_2=True,
                                debiasers=deb_lsad,
                                diffuser=None,
                                diffuse_guide="layer20",
                                chunk_size=16,
                                seed=sd,
                                device=device,
                            )
                            _sync_cuda(device)
                            tf0 = time.perf_counter()
                            mdl128.fit(tr_lsad_dict)
                            _sync_cuda(device)
                            fit_s128 = time.perf_counter() - tf0
                            m32_128 = mdl128.memory_footprint_mb("fp32")
                            m16_128 = mdl128.memory_footprint_mb("fp16")

                            tl = te_lsad["test_layers"]
                            n_te = int(tl[LOCAL_SUBSPACE_REF_LAYER_0INDEXED].shape[0])
                            # Warmup 1st test image
                            if n_te > 0:
                                _ = mdl128.score_patches({l: tl[l][0] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED})
                                _sync_cuda(device)

                            # Time exact shared patch residual scoring once
                            _sync_cuda(device)
                            tc0 = time.perf_counter()
                            patch_maps = [
                                mdl128.score_patches({l: tl[l][i] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED})
                                for i in range(n_te)
                            ]
                            _sync_cuda(device)
                            core_ms = ((time.perf_counter() - tc0) * 1000.0) / max(n_te, 1)

                            if need_128_deb:
                                mdl128.diffuser = None
                                _sync_cuda(device)
                                tg0 = time.perf_counter()
                                maps_g, sc_gc, sc_gnc = [], [], []
                                for i in range(n_te):
                                    am, s_c, s_nc = mdl128.post_process_image(
                                        patch_maps[i], image_res=args.image_res, X_test_layers_raw=None, crop_border_2=True
                                    )
                                    maps_g.append(am)
                                    sc_gc.append(s_c)
                                    sc_gnc.append(s_nc)
                                _sync_cuda(device)
                                sc_ms_g = core_ms + ((time.perf_counter() - tg0) * 1000.0) / max(n_te, 1)
                                met_g = evaluator.evaluate(maps_g, sc_gc)
                                i_nc_g = float(roc_auc_score(evaluator.img_labels, sc_gnc))
                                append_row(
                                    raw_csv,
                                    {
                                        "dataset": ds_name,
                                        "category": cat,
                                        "k_shot": k_shot,
                                        "seed": sd,
                                        "method": M_LS128_DEB,
                                        **met_g,
                                        "I-AUROC_nocrop": i_nc_g,
                                        "Fit (s)": fit_s128,
                                        "Backbone (ms/img)": bb_lsad,
                                        "Scoring (ms/img)": sc_ms_g,
                                        "Total Inf (ms/img)": bb_lsad + sc_ms_g,
                                        "Memory FP32 (MB)": m32_128,
                                        "Memory FP16 (MB)": m16_128,
                                    },
                                )
                                done.add((ds_name, cat, k_shot, sd, M_LS128_DEB))

                            if need_128_full:
                                mdl128.diffuser = diffuser
                                _sync_cuda(device)
                                td0 = time.perf_counter()
                                maps_d, sc_dc, sc_dnc = [], [], []
                                for i in range(n_te):
                                    xi = {l: tl[l][i] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
                                    am, s_c, s_nc = mdl128.post_process_image(
                                        patch_maps[i], image_res=args.image_res, X_test_layers_raw=xi, crop_border_2=True
                                    )
                                    maps_d.append(am)
                                    sc_dc.append(s_c)
                                    sc_dnc.append(s_nc)
                                _sync_cuda(device)
                                sc_ms_d = core_ms + ((time.perf_counter() - td0) * 1000.0) / max(n_te, 1)
                                met_d = evaluator.evaluate(maps_d, sc_dc)
                                i_nc_d = float(roc_auc_score(evaluator.img_labels, sc_dnc))
                                append_row(
                                    raw_csv,
                                    {
                                        "dataset": ds_name,
                                        "category": cat,
                                        "k_shot": k_shot,
                                        "seed": sd,
                                        "method": M_LS128_FULL,
                                        **met_d,
                                        "I-AUROC_nocrop": i_nc_d,
                                        "Fit (s)": fit_s128,
                                        "Backbone (ms/img)": bb_lsad,
                                        "Scoring (ms/img)": sc_ms_d,
                                        "Total Inf (ms/img)": bb_lsad + sc_ms_d,
                                        "Memory FP32 (MB)": m32_128,
                                        "Memory FP16 (MB)": m16_128,
                                    },
                                )
                                done.add((ds_name, cat, k_shot, sd, M_LS128_FULL))

                print(f"  --> [k={k_shot}] {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")
                write_report(raw_csv, report_path, args.seeds)

        print(f"\n[Exp 1 {k_shot}-shot Done] Finished in {(time.perf_counter() - t_shot) / 60.0:.2f} min.")
        write_report(raw_csv, report_path, args.seeds)

    print(f"\n[Exp 1 ALL Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
