#!/usr/bin/env python3
"""
Phase 1: Fast 27-category (MVTec-AD 15 + VisA 12) 1-shot (seed=0) sweep on Euclid-M*
to lock the unique optimal (s*, M*) before launching the 5-seed x 1/2/4-shot main benchmark.

Runs:
  1. Euclid-M8  (s=24)
  2. Euclid-M8  (s=32)
  3. Euclid-M1  (s=32)   [exact M=1 anchor for M in {1, 4, 8, 12} curve at s=32]
  4. Euclid-M4  (s=32)
  5. Euclid-M12 (s=32)

Merges with existing results in:
  - results/geom_and_debias_27_raw.csv  (Euclid-M8 s=0, 16, 48; Euclid-M1 s=48)
  - results/full27_1shot_seed0_raw.csv  (Exp0 SubspaceAD)

Outputs:
  - results/euclid_m8_s_check_raw.csv
  - results/euclid_m8_s_check.md
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import EdgePreservingGraphDiffusion
from lrm_ad.manifold import normalize_sphere, spherical_kmeans_pp
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    RAW_COLS,
    FastExactEvaluator,
    LocalEuclideanManifold,
    _sync_cuda,
    append_row,
    diffuse_and_upsample,
    extract_category_features,
    load_completed,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers


def write_report(
    raw_csv: Path,
    ref_geom_csv: Path,
    ref_full27_csv: Path,
    report_path: Path,
) -> None:
    df_new = pd.read_csv(raw_csv)
    frames = [df_new]

    if ref_full27_csv.exists():
        df_r0 = pd.read_csv(ref_full27_csv)
        df_r0 = df_r0[df_r0["method"] == "Exp0"].copy()
        df_r0["method"] = "Exp0 (SubspaceAD)"
        frames.append(df_r0[RAW_COLS])

    if ref_geom_csv.exists():
        df_rg = pd.read_csv(ref_geom_csv)
        keep_m = [
            "Euclid-M8 (s=0)",
            "Euclid-M8 (s=16)",
            "Euclid-M8 (s=48)",
            "Euclid-M1 (s=48)",
        ]
        df_rg = df_rg[df_rg["method"].isin(keep_m)].copy()
        frames.append(df_rg[RAW_COLS])

    df_all = pd.concat(frames, ignore_index=True)

    s_curve_methods = [
        "Exp0 (SubspaceAD)",
        "Euclid-M8 (s=0)",
        "Euclid-M8 (s=16)",
        "Euclid-M8 (s=24)",
        "Euclid-M8 (s=32)",
        "Euclid-M8 (s=48)",
    ]
    m_curve_methods = [
        "Exp0 (SubspaceAD)",
        "Euclid-M1 (s=32)",
        "Euclid-M4 (s=32)",
        "Euclid-M8 (s=32)",
        "Euclid-M12 (s=32)",
    ]

    lines: List[str] = []
    lines.append("# Phase 1：`Euclid-M*` 去偏秩 (`s`) 与簇数 (`M`) 全域 27 类稳健性定板报告")
    lines.append("")
    lines.append(
        "*(DINOv3-L/16 @ 512px, `layers=[13..19]`, 1-shot, `seed=0`, `tau=0.95`, `r_max=192`, "
        "`shrinkage='oas'`, `beta=0.0`, `alpha=0.0`, `post_smooth=manifold_diffusion (w=5, tau=0.1, eta=0.5, T=3)`)*"
    )
    lines.append("")

    def _agg_table(sub_df: pd.DataFrame, title: str, methods: List[str]) -> str:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Method | I-AUROC | I-AUPR | P-AUROC | PRO | Composite | Scoring (ms/img) | Memory (MB) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        rows_fmt = []
        best_c, best_m = -1.0, ""
        for m in methods:
            dm = sub_df[sub_df["method"] == m]
            if dm.empty:
                continue
            v = {
                c: float(dm[c].mean())
                for c in [
                    "I-AUROC",
                    "I-AUPR",
                    "P-AUROC",
                    "PRO",
                    "Composite",
                    "Scoring (ms/img)",
                    "Memory (MB)",
                ]
            }
            if m != "Exp0 (SubspaceAD)" and v["Composite"] > best_c:
                best_c = v["Composite"]
                best_m = m
            rows_fmt.append((m, v))
        for m, v in rows_fmt:
            star = " ★" if m == best_m else ""
            lines.append(
                f"| **{m}**{star} | {v['I-AUROC']:.4f} | {v['I-AUPR']:.4f} | "
                f"{v['P-AUROC']:.4f} | {v['PRO']:.4f} | **{v['Composite']:.4f}** | "
                f"{v['Scoring (ms/img)']:.2f} | {v['Memory (MB)']:.3f} |"
            )
        lines.append("")
        return best_m

    lines.append("## 一、去偏秩扫描曲线：`Euclid-M8` × `s ∈ {0, 16, 24, 32, 48}`")
    lines.append("")
    best_s_all = _agg_table(df_all, "All 27 Categories", s_curve_methods)
    _agg_table(df_all[df_all["dataset"] == "mvtec_ad"], "MVTec-AD (15 类)", s_curve_methods)
    _agg_table(df_all[df_all["dataset"] == "visa"], "VisA (12 类)", s_curve_methods)

    lines.append("## 二、局部流形簇数消融曲线：`s = 32` × `M ∈ {1, 4, 8, 12}`")
    lines.append("")
    best_m_all = _agg_table(df_all, "All 27 Categories", m_curve_methods)
    _agg_table(df_all[df_all["dataset"] == "mvtec_ad"], "MVTec-AD (15 类)", m_curve_methods)
    _agg_table(df_all[df_all["dataset"] == "visa"], "VisA (12 类)", m_curve_methods)

    # Stress-test categories breakdown
    lines.append("## 三、代表性敏感类别对比（`I-AUROC / Comp`）")
    lines.append("")
    focus_cats = [
        ("mvtec_ad", "screw"),
        ("visa", "pcb3"),
        ("mvtec_ad", "transistor"),
        ("mvtec_ad", "cable"),
        ("mvtec_ad", "hazelnut"),
        ("mvtec_ad", "toothbrush"),
        ("visa", "macaroni2"),
        ("visa", "pcb2"),
    ]
    focus_methods = [
        "Exp0 (SubspaceAD)",
        "Euclid-M8 (s=16)",
        "Euclid-M8 (s=24)",
        "Euclid-M8 (s=32)",
        "Euclid-M8 (s=48)",
        "Euclid-M4 (s=32)",
        "Euclid-M12 (s=32)",
    ]
    lines.append("| Category | " + " | ".join(focus_methods) + " |")
    lines.append("| :--- | " + " | ".join([":---:"] * len(focus_methods)) + " |")
    for ds_n, cat_n in focus_cats:
        cells = []
        for m in focus_methods:
            s = df_all[
                (df_all["dataset"] == ds_n)
                & (df_all["category"] == cat_n)
                & (df_all["method"] == m)
            ]
            if s.empty:
                cells.append("-")
            else:
                r0 = s.iloc[0]
                cells.append(f"{r0['I-AUROC']:.4f} / {r0['Composite']:.4f}")
        lines.append(f"| `{ds_n}/{cat_n}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Overall winner across ALL evaluated Euclid configurations
    cand_df = df_all[df_all["method"] != "Exp0 (SubspaceAD)"]
    ranking = (
        cand_df.groupby("method")[["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite", "Scoring (ms/img)", "Memory (MB)"]]
        .mean()
        .sort_values("Composite", ascending=False)
    )
    top_m = ranking.index[0]
    top_r = ranking.iloc[0]
    exp0_r = df_all[df_all["method"] == "Exp0 (SubspaceAD)"][["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]].mean()

    # Win rate vs Exp0 for top_m
    wins = 0
    for ds_n in ("mvtec_ad", "visa"):
        for c in sorted(df_all[df_all["dataset"] == ds_n]["category"].unique()):
            v0 = float(df_all[(df_all["dataset"] == ds_n) & (df_all["category"] == c) & (df_all["method"] == "Exp0 (SubspaceAD)")]["I-AUROC"].iloc[0])
            vt = float(df_all[(df_all["dataset"] == ds_n) & (df_all["category"] == c) & (df_all["method"] == top_m)]["I-AUROC"].iloc[0])
            if vt >= v0 - 1e-6:
                wins += 1

    lines.append("## 四、Phase 1 裁决结论")
    lines.append("")
    lines.append(f"- **27 类 Composite 总冠军**：**`{top_m}`**")
    lines.append(
        f"  - All-27：`I-AUROC = {top_r['I-AUROC']:.4f}` ({top_r['I-AUROC']-exp0_r['I-AUROC']:+.4f} vs Exp0), "
        f"`I-AUPR = {top_r['I-AUPR']:.4f}` ({top_r['I-AUPR']-exp0_r['I-AUPR']:+.4f}), "
        f"`P-AUROC = {top_r['P-AUROC']:.4f}` ({top_r['P-AUROC']-exp0_r['P-AUROC']:+.4f}), "
        f"`PRO = {top_r['PRO']:.4f}` ({top_r['PRO']-exp0_r['PRO']:+.4f}), "
        f"**`Composite = {top_r['Composite']:.4f}`** ({top_r['Composite']-exp0_r['Composite']:+.4f})。"
    )
    lines.append(
        f"  - 效率与存储：纯评分 `{top_r['Scoring (ms/img)']:.2f} ms/img`，单类内存 `{top_r['Memory (MB)']:.3f} MB`，在 **{wins} / 27** 个类别上 I-AUROC 持平或超越 `Exp0`。"
    )
    lines.append(f"- `s` 扫描最优：`{best_s_all}`；`M` 扫描最优：`{best_m_all}`。")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Report] Saved Markdown report to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Euclid-M* s & M sweep on all 27 cats.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--raw_csv", type=str, default="results/euclid_m8_s_check_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/euclid_m8_s_check.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )

    cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider"
    debiasers: Dict[int, OrthogonalPositionDebiaser] = {}
    for s_val in (24, 32):
        deb = OrthogonalPositionDebiaser(
            position_rank=s_val,
            cache_dir=cache_dir,
            probe_seed=args.seed,
            batch_size=4,
        ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")
        debiasers[s_val] = deb

    diffuser = EdgePreservingGraphDiffusion(
        w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0
    )

    ds_paths = {
        "mvtec_ad": str(REPO_ROOT / args.mvtec_root),
        "visa": str(REPO_ROOT / args.visa_root),
    }

    # (method_name, s_val, n_clusters)
    configs = [
        ("Euclid-M8 (s=24)", 24, 8),
        ("Euclid-M1 (s=32)", 32, 1),
        ("Euclid-M4 (s=32)", 32, 4),
        ("Euclid-M8 (s=32)", 32, 8),
        ("Euclid-M12 (s=32)", 32, 12),
    ]

    completed = load_completed(raw_csv)
    t_all = time.perf_counter()

    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted(
            [p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"]
        )
        print(f"\n==================== Dataset: {ds_name} ({len(cats)} cats) ====================")

        for idx_c, cat in enumerate(cats, 1):
            pending = [cfg for cfg in configs if (ds_name, cat, cfg[0]) not in completed]
            if not pending:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: already completed, skipping.")
                continue

            t_cat = time.perf_counter()
            data = extract_category_features(
                extractor,
                ds_name,
                ds_root,
                cat,
                args.image_res,
                layers,
                args.aug_count,
                args.seed,
                args.extract_batch_size,
            )
            tr_t = data["train_raw_t"]
            te_t = data["test_raw_t"]
            n_test = te_t.shape[0]
            evaluator = FastExactEvaluator(data["img_labels"], data["gt_masks"], device)
            print(f"\n  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} (N_test={n_test}, ref={data['ref_name']})")

            # Cache debiased tensors per s_val
            deb_cache: Dict[int, Any] = {}
            for m_name, s_val, n_cl in pending:
                if s_val not in deb_cache:
                    tr_deb, _ = debiasers[s_val].transform(tr_t.to(device=device, dtype=torch.float32))
                    te_deb, _ = debiasers[s_val].transform(te_t.to(device=device, dtype=torch.float32))
                    tr_s = normalize_sphere(tr_deb)
                    deb_cache[s_val] = (tr_deb, te_deb, tr_s)
                tr_deb, te_deb, tr_s = deb_cache[s_val]

                centroids, _ = spherical_kmeans_pp(
                    tr_s,
                    n_clusters=n_cl,
                    max_iter=100,
                    tol=1e-5,
                    min_cluster_size=5,
                    seed=args.seed,
                    already_normalized=True,
                )
                model = LocalEuclideanManifold(
                    centroids, tau=0.95, r_max=192, device=device
                ).fit(tr_deb)

                _ = model.score(te_deb[0])
                _sync_cuda(device)
                t0 = time.perf_counter()
                s0_all = model.score(te_deb)
                _sync_cuda(device)
                sc_ms = ((time.perf_counter() - t0) * 1000.0) / n_test

                maps, img_scores, post_ms = diffuse_and_upsample(
                    s0_all, te_t, args.image_res, diffuser, device
                )
                met = evaluator.evaluate(maps, img_scores)
                row = {
                    "dataset": ds_name,
                    "category": cat,
                    "method": m_name,
                    "I-AUROC": met["I-AUROC"],
                    "I-AUPR": met["I-AUPR"],
                    "P-AUROC": met["P-AUROC"],
                    "PRO": met["PRO"],
                    "Composite": met["Composite"],
                    "Scoring (ms/img)": sc_ms + post_ms,
                    "Memory (MB)": model.memory_footprint_mb(),
                }
                append_row(raw_csv, row)
                completed.add((ds_name, cat, m_name))
                print(
                    f"    {m_name:22s} | I={met['I-AUROC']:.4f} | P={met['P-AUROC']:.4f} "
                    f"| PRO={met['PRO']:.4f} | Comp={met['Composite']:.4f} | {sc_ms+post_ms:.2f}ms"
                )

            print(f"  --> {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")

    print(f"\n[Done] Phase 1 finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_report(
        raw_csv=raw_csv,
        ref_geom_csv=REPO_ROOT / "results" / "geom_and_debias_27_raw.csv",
        ref_full27_csv=REPO_ROOT / "results" / "full27_1shot_seed0_raw.csv",
        report_path=report_path,
    )


if __name__ == "__main__":
    main()
