#!/usr/bin/env python3
"""
Task 3: Cross-Backbone 5-Seed Generalization (1-shot across all 27 categories).

Uses ONLY verified locally available offline backbones (never stalls on unavailable downloads):
  1. DINOv3-L/16 @ 512px  (layers=[13..19]) — reused directly from Task 1 CSV!
  2. DINOv2-L/14 @ 518px  (layers=[13..19]) — local `checkpoints/dinov2_vitl14_pretrain.pth`
  3. DINOv2-G/14 @ 518px  (layers=[-12..-18]) — local HF cache `facebook/dinov2-with-registers-giant`
  (Plus optional DINOv3-B/16 if `--dinov3_vitb_weights` exists locally.)

Each backbone caches `F_test` in memory per category across all 5 seeds (single Backbone pass!).

Outputs:
  - results/paper_backbones_5seed_raw.csv
  - results/paper_backbones_5seed_report.md
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch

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
)
from scripts.run_paper_main_5seed import (
    extract_train_kshot,
    load_or_extract_test_features,
    run_ours_lrm_ad,
    run_subspace_ad,
)
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.data.datasets import get_dataset_handler

DEFAULT_DINOV2_VITL14_WEIGHTS = (
    "checkpoints/dinov2_vitl14_pretrain.pth"
)
DEFAULT_DINOV2_GIANT_CACHE = (
    os.path.join(os.getenv("HF_HUB_CACHE", os.path.join(os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")), "models--facebook--dinov2-with-registers-giant")
)

BB_COLS = [
    "backbone",
    "dataset",
    "category",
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


def load_completed(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["backbone"]), str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["method"]))
        for _, r in df.iterrows()
    }


def append_row(raw_csv: Path, row: Dict[str, Any]) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not raw_csv.exists() or raw_csv.stat().st_size == 0
    with open(raw_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=BB_COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in BB_COLS})
        f.flush()


def preload_dinov3l_from_task1(
    task1_csv: Path, raw_csv: Path, completed: set, seeds: List[int]
) -> int:
    if not task1_csv.exists():
        return 0
    df1 = pd.read_csv(task1_csv)
    df1 = df1[(df1["k_shot"] == 1) & (df1["seed"].isin(seeds))]
    bb_tag = "DINOv3-L/16 @ 512px"
    imported = 0
    for _, r in df1.iterrows():
        key = (bb_tag, str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["method"]))
        if key in completed:
            continue
        append_row(
            raw_csv,
            {
                "backbone": bb_tag,
                "dataset": r["dataset"],
                "category": r["category"],
                "seed": int(r["seed"]),
                "method": r["method"],
                "I-AUROC": float(r["I-AUROC"]),
                "I-AUPR": float(r["I-AUPR"]),
                "P-AUROC": float(r["P-AUROC"]),
                "PRO": float(r["PRO"]),
                "Composite": float(r["Composite"]),
                "Fit (ms)": float(r["Fit (ms)"]),
                "Backbone (ms/img)": float(r["Backbone (ms/img)"]),
                "Scoring (ms/img)": float(r["Scoring (ms/img)"]),
                "Inf Total (ms/img)": float(r["Inf Total (ms/img)"]),
                "Memory (MB)": float(r["Memory (MB)"]),
            },
        )
        completed.add(key)
        imported += 1
    return imported


def write_backbones_report(
    raw_csv: Path, report_path: Path, args: argparse.Namespace
) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]
    lines: List[str] = []
    lines.append("# 任务 3：跨骨干网络泛化对比报告（27 类，1-shot × 5-Seed）")
    lines.append("")
    lines.append(
        f"*(Seeds: `{args.seeds}`, `Ours = Euclid-M{args.num_clusters}, s={args.debias_rank}, "
        f"tau=0.95, r_max=192, shrinkage='oas', diff=(w=5, tau=0.1, eta=0.5, T=3)`)*"
    )
    lines.append("")

    def _seed_ms(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        sm = sub.groupby("seed")[col].mean()
        return float(sm.mean()), (float(sm.std(ddof=1)) if len(sm) > 1 else 0.0)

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
            "| Backbone | Method | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | Composite (%) | Backbone (ms) | Scoring (ms) | Inf Total (ms) | Mem (MB) |"
        )
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for bb in scope_df["backbone"].unique():
            sub_bb = scope_df[scope_df["backbone"] == bb]
            for m in ["SubspaceAD", "Ours (LRM-AD)"]:
                s = sub_bb[sub_bb["method"] == m]
                if s.empty:
                    continue
                m_cells = []
                for col in metrics:
                    mu, sd = _seed_ms(s, col)
                    m_cells.append(f"{mu * 100:.2f} ± {sd * 100:.2f}")
                bb_m = float(s["Backbone (ms/img)"].mean())
                sc_m = float(s["Scoring (ms/img)"].mean())
                inf_m = float(s["Inf Total (ms/img)"].mean())
                mem_m = float(s["Memory (MB)"].mean())
                lbl = f"**{m}**" if m == "Ours (LRM-AD)" else m
                lines.append(
                    f"| `{bb}` | {lbl} | {m_cells[0]} | {m_cells[1]} | {m_cells[2]} | "
                    f"{m_cells[3]} | **{m_cells[4]}** | {bb_m:.2f} | {sc_m:.2f} | {inf_m:.2f} | {mem_m:.3f} |"
                )
            s0 = sub_bb[sub_bb["method"] == "SubspaceAD"]
            s1 = sub_bb[sub_bb["method"] == "Ours (LRM-AD)"]
            if not s0.empty and not s1.empty:
                d_cells = []
                for col in metrics:
                    mu0, _ = _seed_ms(s0, col)
                    mu1, _ = _seed_ms(s1, col)
                    d_cells.append(f"**{(mu1 - mu0) * 100:+.2f}**")
                lines.append(
                    f"| `{bb}` | *Δ (Ours − SubspaceAD)* | {d_cells[0]} | {d_cells[1]} | {d_cells[2]} | "
                    f"{d_cells[3]} | {d_cells[4]} | - | - | - | - |"
                )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 3: Offline Cross-Backbone 5-Seed Benchmark.")
    parser.add_argument("--debias_rank", type=int, default=32)
    parser.add_argument("--num_clusters", type=int, default=12)
    parser.add_argument("--pca_tau", type=float, default=0.95)
    parser.add_argument("--r_max", type=int, default=192)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--dinov3_vitb_weights", type=str, default=None)
    parser.add_argument("--dinov2_vitl_weights", type=str, default=DEFAULT_DINOV2_VITL14_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--task1_csv", type=str, default="results/paper_main_5seed_raw.csv")
    parser.add_argument("--raw_csv", type=str, default="results/paper_backbones_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/paper_backbones_5seed_report.md")
    args = parser.parse_args()

    # Enforce offline HuggingFace mode so cached models never stall on network probes
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Task 3] Using device: {device}")
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    completed = load_completed(raw_csv)

    n_imp = preload_dinov3l_from_task1(REPO_ROOT / args.task1_csv, raw_csv, completed, args.seeds)
    if n_imp > 0:
        print(f"[Task 3] Reused {n_imp} DINOv3-L/16 1-shot rows directly from Task 1 CSV.")

    backbone_queue: List[Dict[str, Any]] = []
    if args.dinov3_vitb_weights and os.path.exists(args.dinov3_vitb_weights):
        backbone_queue.append(
            {
                "tag": "DINOv3-B/16 @ 512px",
                "ckpt": "dinov3_vitb16",
                "backend": "torch_hub",
                "weights_path": args.dinov3_vitb_weights,
                "hub_repo_dir": args.dinov3_repo,
                "res": 512,
                "layers": [5, 6, 7, 8],
                "batch_size": args.extract_batch_size,
            }
        )
    if args.dinov2_vitl_weights and os.path.exists(args.dinov2_vitl_weights):
        backbone_queue.append(
            {
                "tag": "DINOv2-L/14 @ 518px",
                "ckpt": "vit_large_patch14_dinov2.lvd142m",
                "backend": "timm",
                "weights_path": args.dinov2_vitl_weights,
                "hub_repo_dir": None,
                "res": 518,
                "layers": [13, 14, 15, 16, 17, 18, 19],
                "batch_size": args.extract_batch_size,
            }
        )
    if os.path.exists(DEFAULT_DINOV2_GIANT_CACHE):
        backbone_queue.append(
            {
                "tag": "DINOv2-G/14 (reg) @ 518px",
                "ckpt": "facebook/dinov2-with-registers-giant",
                "backend": "hf",
                "weights_path": None,
                "hub_repo_dir": None,
                "res": 518,
                "layers": [-12, -13, -14, -15, -16, -17, -18],
                "batch_size": max(1, min(4, args.extract_batch_size)),
            }
        )

    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    t_all = time.perf_counter()

    for spec in backbone_queue:
        bb_tag = spec["tag"]
        print(f"\n==================== Task 3 Backbone: {bb_tag} ====================")
        extractor = FeatureExtractor(
            spec["ckpt"],
            backend=spec["backend"],
            weights_path=spec["weights_path"],
            hub_repo_dir=spec["hub_repo_dir"],
            device=device,
        )
        debiaser = OrthogonalPositionDebiaser(
            position_rank=args.debias_rank,
            cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_cross_backbone",
            probe_seed=0,
            batch_size=4,
        ).fit(extractor, resolution=spec["res"], layers=spec["layers"], agg_method="mean")

        for ds_name in ("mvtec_ad", "visa"):
            ds_root = ds_paths[ds_name]
            cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
            for idx_c, cat in enumerate(cats, 1):
                needed_seeds = [
                    sd
                    for sd in args.seeds
                    if (
                        (bb_tag, ds_name, cat, sd, "SubspaceAD") not in completed
                        or (bb_tag, ds_name, cat, sd, "Ours (LRM-AD)") not in completed
                    )
                ]
                if not needed_seeds:
                    continue

                t_cat = time.perf_counter()
                handler = get_dataset_handler(ds_name, ds_root, cat)
                all_train_paths = handler.get_train_paths()
                # Cache F_test in memory for this category across all 5 seeds
                te_data = load_or_extract_test_features(
                    extractor,
                    ds_name,
                    ds_root,
                    cat,
                    spec["res"],
                    spec["layers"],
                    spec["batch_size"],
                    device,
                    cache_dir=None,
                )
                evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
                bb_ms = te_data["backbone_ms"]

                for sd in needed_seeds:
                    tr_np, _ = extract_train_kshot(
                        extractor,
                        all_train_paths,
                        cat,
                        1,
                        sd,
                        spec["res"],
                        spec["layers"],
                        args.aug_count,
                        spec["batch_size"],
                    )
                    if (bb_tag, ds_name, cat, sd, "SubspaceAD") not in completed:
                        m0, sc0, fit0, sc_ms0, mem0 = run_subspace_ad(
                            tr_np, te_data["test_raw_np"], spec["res"]
                        )
                        met0 = evaluator.evaluate(m0, sc0)
                        append_row(
                            raw_csv,
                            {
                                "backbone": bb_tag,
                                "dataset": ds_name,
                                "category": cat,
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
                        completed.add((bb_tag, ds_name, cat, sd, "SubspaceAD"))

                    if (bb_tag, ds_name, cat, sd, "Ours (LRM-AD)") not in completed:
                        m1, sc1, fit1, sc_ms1, mem1 = run_ours_lrm_ad(
                            tr_np,
                            te_data["test_raw_t"],
                            debiaser,
                            diffuser,
                            args.num_clusters,
                            args.pca_tau,
                            args.r_max,
                            sd,
                            spec["res"],
                            device,
                        )
                        met1 = evaluator.evaluate(m1, sc1)
                        append_row(
                            raw_csv,
                            {
                                "backbone": bb_tag,
                                "dataset": ds_name,
                                "category": cat,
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
                        completed.add((bb_tag, ds_name, cat, sd, "Ours (LRM-AD)"))

                print(f"  [{bb_tag}] [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} done in {time.perf_counter()-t_cat:.1f}s")
                write_backbones_report(raw_csv, report_path, args)

        del extractor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n[Task 3 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_backbones_report(raw_csv, report_path, args)


if __name__ == "__main__":
    main()
