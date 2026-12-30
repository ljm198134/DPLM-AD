#!/usr/bin/env python3
"""
Task 2: 5-Seed Progressive & 2x2 Synergy Ablation across all 27 categories (1-shot).

Reuses Task 1's disk test-feature cache `F_test` (zero redundant test Backbone passes!)
and imports already-completed 1-shot 5-seed rows for A0 (SubspaceAD) and A4 (Ours)
from `results/paper_main_5seed_raw.csv` when present.

Evaluates 6 configurations:
  A0: SubspaceAD (s=0, M=1, ev=0.99, gaussian)
  A1: + Orthogonal Debiasing (s=32, M=1, tau=0.95, r_max=192, oas, gaussian)
  A2: + Local Manifold w/o Debiasing (s=0, M=12, tau=0.95, r_max=192, oas, gaussian)
  A3: + Debiasing + Local Manifold Synergy (s=32, M=12, tau=0.95, r_max=192, oas, gaussian)
  A4: + Edge-Preserving Graph Diffusion (Full Ours: s=32, M=12, manifold_diffusion)
  A5: Lightweight Reference Ours-M8 (s=16, M=8, manifold_diffusion)

Outputs:
  - results/paper_ablation_5seed_raw.csv
  - results/paper_ablation_5seed_report.md
"""

import argparse
import csv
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
    DEFAULT_TEST_CACHE_DIR,
    extract_train_kshot,
    load_or_extract_test_features,
    run_ours_lrm_ad,
    run_subspace_ad,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.data.datasets import get_dataset_handler

ABL_COLS = [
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
    "Scoring (ms/img)",
    "Memory (MB)",
]


def load_completed(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {(str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["method"])) for _, r in df.iterrows()}


def append_row(raw_csv: Path, row: Dict[str, Any]) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not raw_csv.exists() or raw_csv.stat().st_size == 0
    with open(raw_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ABL_COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in ABL_COLS})
        f.flush()


def preload_from_task1(
    task1_csv: Path, raw_csv: Path, completed: set, seeds: List[int]
) -> int:
    if not task1_csv.exists():
        return 0
    df1 = pd.read_csv(task1_csv)
    df1 = df1[(df1["k_shot"] == 1) & (df1["seed"].isin(seeds))]
    mapping = {
        "SubspaceAD": "A0: SubspaceAD (s=0, M=1, Gauss)",
        "Ours (LRM-AD)": "A4: + Graph Diffusion (Full Ours: s=32, M=12)",
    }
    imported = 0
    for _, r in df1.iterrows():
        m_src = str(r["method"])
        if m_src not in mapping:
            continue
        m_dst = mapping[m_src]
        key = (str(r["dataset"]), str(r["category"]), int(r["seed"]), m_dst)
        if key in completed:
            continue
        append_row(
            raw_csv,
            {
                "dataset": r["dataset"],
                "category": r["category"],
                "seed": int(r["seed"]),
                "method": m_dst,
                "I-AUROC": float(r["I-AUROC"]),
                "I-AUPR": float(r["I-AUPR"]),
                "P-AUROC": float(r["P-AUROC"]),
                "PRO": float(r["PRO"]),
                "Composite": float(r["Composite"]),
                "Fit (ms)": float(r["Fit (ms)"]),
                "Scoring (ms/img)": float(r["Scoring (ms/img)"]),
                "Memory (MB)": float(r["Memory (MB)"]),
            },
        )
        completed.add(key)
        imported += 1
    return imported


def write_ablation_report(
    raw_csv: Path, report_path: Path, method_order: List[str], args: argparse.Namespace
) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]
    lines: List[str] = []
    lines.append("# 任务 2：27 类 1-shot × 5-Seed 完整模块递进与 `2×2` 协同消融报告")
    lines.append("")
    lines.append(
        f"*(Backbone: `{args.backbone}` @ `{args.image_res}px`, Seeds: `{args.seeds}`, "
        f"`tau=0.95`, `r_max=192`, `shrinkage='oas'`, `metric='cone_euclidean'`)*"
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
            "| Variant | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | Composite (%) | Δ Comp vs A0 | Fit (ms) | Scoring (ms) | Mem (MB) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        sub_a0 = scope_df[scope_df["method"] == method_order[0]]
        a0_comp = _seed_ms(sub_a0, "Composite")[0] if not sub_a0.empty else 0.0

        for m in method_order:
            sub = scope_df[scope_df["method"] == m]
            if sub.empty:
                continue
            cells = []
            for col in metrics:
                mu, sd = _seed_ms(sub, col)
                cells.append(f"{mu * 100:.2f} ± {sd * 100:.2f}")
            c_mu = _seed_ms(sub, "Composite")[0]
            delta_s = f"{(c_mu - a0_comp) * 100:+.2f}" if m != method_order[0] else "+0.00"
            fit_m = float(sub["Fit (ms)"].mean())
            sc_m = float(sub["Scoring (ms/img)"].mean())
            mem_m = float(sub["Memory (MB)"].mean())
            lines.append(
                f"| **{m}** | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | "
                f"**{cells[4]}** | **{delta_s}** | {fit_m:.1f} | {sc_m:.2f} | {mem_m:.3f} |"
            )
        lines.append("")

    # Explicit 2x2 Synergy Matrix on All-27
    lines.append("## 四、`2×2` 去偏 × 局部流形协同效应矩阵（固定 Gaussian 后处理，All-27 1-shot 5-Seed 均值）")
    lines.append("")
    lines.append("| | `M = 1` (Global Subspace) | `M = 12` (Local Manifold) | Local Manifold 净增益 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    a0_s = df[df["method"] == method_order[0]]
    a1_s = df[df["method"] == method_order[1]]
    a2_s = df[df["method"] == method_order[2]]
    a3_s = df[df["method"] == method_order[3]]
    if not any(x.empty for x in (a0_s, a1_s, a2_s, a3_s)):
        i0, c0 = _seed_ms(a0_s, "I-AUROC")[0] * 100, _seed_ms(a0_s, "Composite")[0] * 100
        i1, c1 = _seed_ms(a1_s, "I-AUROC")[0] * 100, _seed_ms(a1_s, "Composite")[0] * 100
        i2, c2 = _seed_ms(a2_s, "I-AUROC")[0] * 100, _seed_ms(a2_s, "Composite")[0] * 100
        i3, c3 = _seed_ms(a3_s, "I-AUROC")[0] * 100, _seed_ms(a3_s, "Composite")[0] * 100
        lines.append(
            f"| **`s = 0` (No Debias)** | I={i0:.2f} / Comp={c0:.2f} | I={i2:.2f} / Comp={c2:.2f} | **I={i2-i0:+.2f} / Comp={c2-c0:+.2f}** |"
        )
        lines.append(
            f"| **`s = 32` (Debias `B_perp`)** | I={i1:.2f} / Comp={c1:.2f} | **I={i3:.2f} / Comp={c3:.2f}** | **I={i3-i1:+.2f} / Comp={c3-c1:+.2f}** |"
        )
        lines.append(
            f"| **Debias 净增益** | I={i1-i0:+.2f} / Comp={c1-c0:+.2f} | **I={i3-i2:+.2f} / Comp={c3-c2:+.2f}** | **协同项 = I:{(i3-i1)-(i2-i0):+.2f} / Comp:{(c3-c1)-(c2-c0):+.2f}** |"
        )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 2: 27-cat 1-shot 5-seed 2x2 Synergy Ablation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--test_cache_dir", type=str, default=str(DEFAULT_TEST_CACHE_DIR))
    parser.add_argument("--task1_csv", type=str, default="results/paper_main_5seed_raw.csv")
    parser.add_argument("--raw_csv", type=str, default="results/paper_ablation_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/paper_ablation_5seed_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Task 2] Using device: {device}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    test_cache_dir = Path(args.test_cache_dir)

    variants = [
        ("A0: SubspaceAD (s=0, M=1, Gauss)", "exp0", 0, 1, "gaussian"),
        ("A1: + Orthogonal Debias (s=32, M=1, Gauss)", "lrm", 32, 1, "gaussian"),
        ("A2: + Local Manifold w/o Debias (s=0, M=12, Gauss)", "lrm", 0, 12, "gaussian"),
        ("A3: + Debias + Local Synergy (s=32, M=12, Gauss)", "lrm", 32, 12, "gaussian"),
        ("A4: + Graph Diffusion (Full Ours: s=32, M=12)", "lrm", 32, 12, "manifold_diffusion"),
        ("A5: Lightweight Ours-M8 (s=16, M=8, Diff)", "lrm", 16, 8, "manifold_diffusion"),
    ]
    method_order = [v[0] for v in variants]

    completed = load_completed(raw_csv)
    n_imp = preload_from_task1(REPO_ROOT / args.task1_csv, raw_csv, completed, args.seeds)
    if n_imp > 0:
        print(f"[Task 2] Reused {n_imp} 1-shot rows (A0 & A4) directly from Task 1 CSV.")

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider"
    debiasers: Dict[int, OrthogonalPositionDebiaser] = {}
    for s_val in (0, 16, 32):
        debiasers[s_val] = OrthogonalPositionDebiaser(
            position_rank=s_val, cache_dir=cache_dir, probe_seed=0, batch_size=4
        ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")

    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    t_all = time.perf_counter()

    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
        print(f"\n==================== Task 2 2x2 Ablation: {ds_name} ({len(cats)} cats) ====================")

        for idx_c, cat in enumerate(cats, 1):
            needed_seeds = [
                sd for sd in args.seeds if any((ds_name, cat, sd, v[0]) not in completed for v in variants)
            ]
            if not needed_seeds:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: completed, skipping.")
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
            print(
                f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} "
                f"(F_test={'CACHE' if te_data['from_cache'] else 'EXTRACTED'}, seeds={needed_seeds})"
            )

            for sd in needed_seeds:
                tr_np, _ = extract_train_kshot(
                    extractor,
                    all_train_paths,
                    cat,
                    1,
                    sd,
                    args.image_res,
                    layers,
                    args.aug_count,
                    args.extract_batch_size,
                )
                for m_name, kind, s_val, m_val, smooth in variants:
                    if (ds_name, cat, sd, m_name) in completed:
                        continue
                    if kind == "exp0":
                        maps, scores, fit_ms, sc_ms, mem_mb = run_subspace_ad(
                            tr_np, te_data["test_raw_np"], args.image_res
                        )
                    else:
                        maps, scores, fit_ms, sc_ms, mem_mb = run_ours_lrm_ad(
                            tr_np,
                            te_data["test_raw_t"],
                            debiasers[s_val],
                            diffuser,
                            m_val,
                            0.95,
                            192,
                            sd,
                            args.image_res,
                            device,
                            metric="cone_euclidean",
                            post_smooth=smooth,
                        )
                    met = evaluator.evaluate(maps, scores)
                    append_row(
                        raw_csv,
                        {
                            "dataset": ds_name,
                            "category": cat,
                            "seed": sd,
                            "method": m_name,
                            **met,
                            "Fit (ms)": fit_ms,
                            "Scoring (ms/img)": sc_ms,
                            "Memory (MB)": mem_mb,
                        },
                    )
                    completed.add((ds_name, cat, sd, m_name))

            print(f"  --> {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")
            write_ablation_report(raw_csv, report_path, method_order, args)

    print(f"\n[Task 2 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_ablation_report(raw_csv, report_path, method_order, args)


if __name__ == "__main__":
    main()
