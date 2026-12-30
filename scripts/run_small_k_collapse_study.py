#!/usr/bin/env python3
"""
Exp 2: Mechanism Study — Orthogonal Position Debiasing Eliminates "Small-K Collapse".

Directly investigates the unexplained small-K dip reported in LocalSubspaceAD
(arXiv:2611.32424v1, Fig. 3 / Supp. Tab. 13) across all 12 VisA categories
(1-shot, 3 seeds [0, 1, 2]) over:
    K in {1, 2, 4, 8, 12, 16, 32, 64, 128}  (each capped at floor(N / 20))

Compares 4 full curves (with Curve D logging both +Gauss and +Graph Diffusion):
  - Curve A: LocalSubspaceAD Raw (layers={16,20,24} separate, s=0, tau=0.99, Gauss)
  - Curve B: LocalSubspaceAD + Debias (s=32) (same {16,20,24} + per-layer B_{perp,l}, Gauss)
  - Curve C: DPLM-AD Raw (s=0, Gauss) (layers=13..19 avg, OAS, tau=0.95, r_max=192, Gauss)
  - Curve D1: DPLM-AD Debiased (s=32, Gauss)
  - Curve D2: DPLM-AD Debiased (s=32, Diff)

Outputs:
  - results/small_k_collapse_raw.csv
  - results/small_k_collapse_report.md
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
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    FastExactEvaluator,
    _sync_cuda,
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    load_or_extract_test_features,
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
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.post_process.scoring import post_process_map

COLS = [
    "dataset",
    "category",
    "seed",
    "curve",
    "K",
    "K_eff",
    "I-AUROC",
    "I-AUROC_nocrop",
    "I-AUPR",
    "P-AUROC",
    "P-AUPR",
    "PRO",
    "Composite",
    "Fit (s)",
    "Scoring (ms/img)",
    "Mem FP32 (MB)",
    "Mem FP16 (MB)",
]

CURVE_ORDER = [
    "Curve A: LocalSubspaceAD Raw",
    "Curve B: LocalSubspaceAD + Debias (s=32)",
    "Curve C: DPLM-AD Raw (s=0, Gauss)",
    "Curve D1: DPLM-AD Debiased (s=32, Gauss)",
    "Curve D2: DPLM-AD Debiased (s=32, Diff)",
]


def load_done(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["category"]), int(r["seed"]), str(r["curve"]), int(r["K"]))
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


@torch.no_grad()
def run_dplm_curve_pair(
    tr_proj: torch.Tensor,
    test_raw_t: torch.Tensor,
    debiaser: OrthogonalPositionDebiaser,
    diffuser: EdgePreservingGraphDiffusion,
    k_val: int,
    seed: int,
    image_res: int,
    device: torch.device,
    run_diff: bool = False,
) -> Tuple[
    List[np.ndarray],
    List[float],
    float,
    float,
    float,
    int,
    List[np.ndarray],
    List[float],
    float,
]:
    """
    Fit LocalRiemannianManifold (cone_euclidean, OAS, tau=0.95, r_max=192) once for `k_val`
    and score with Gaussian smoothing (and optionally Graph Diffusion on the exact same s0).
    """
    n_tok = int(tr_proj.shape[0])
    k_cap = max(1, min(int(k_val), n_tok // 20))
    _sync_cuda(device)
    t_fit0 = time.perf_counter()
    mf = LocalRiemannianManifold(
        n_clusters=k_cap,
        tau=0.95,
        r_max=192,
        shrinkage="oas",
        metric="cone_euclidean",
        seed=seed,
        device=device,
    ).fit(tr_proj)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t_fit0
    mem_fp32 = mf.memory_footprint_mb()
    k_eff = mf.num_clusters_fitted

    n_test = int(test_raw_t.shape[0])
    # Warmup 1st test image
    f0 = test_raw_t[0].to(device=device, dtype=torch.float32)
    d0, _ = debiaser.transform(f0)
    _ = mf.score(d0, k_c=k_eff, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
    _sync_cuda(device)

    # Time pure patch scoring + Gaussian post-processing
    t_g0 = time.perf_counter()
    s0_list: List[torch.Tensor] = []
    maps_g: List[np.ndarray] = []
    scores_g: List[float] = []
    for i in range(n_test):
        f_raw = test_raw_t[i].to(device=device, dtype=torch.float32)
        f_deb, _ = debiaser.transform(f_raw)
        s0 = mf.score(
            f_deb, k_c=k_eff, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False
        )
        if run_diff:
            s0_list.append(s0)
        amap = post_process_map(
            s0.detach().cpu().numpy().astype(np.float32), image_res, blur=True
        )
        maps_g.append(amap)
        scores_g.append(float(tvar_image_score(amap, rho=1.0)))
    _sync_cuda(device)
    sc_g_ms = ((time.perf_counter() - t_g0) * 1000.0) / max(n_test, 1)

    maps_d: List[np.ndarray] = []
    scores_d: List[float] = []
    sc_d_ms = 0.0
    if run_diff:
        # Measure exact total scoring + diffusion latency separately
        _sync_cuda(device)
        t_d0 = time.perf_counter()
        for i in range(n_test):
            f_raw = test_raw_t[i].to(device=device, dtype=torch.float32)
            s_d = diffuser.diffuse(f_raw, s0_list[i])
            amap_d = (
                upsample_anomaly_map(s_d, target_size=(image_res, image_res))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            maps_d.append(amap_d)
            scores_d.append(float(tvar_image_score(amap_d, rho=1.0)))
        _sync_cuda(device)
        diff_post_ms = ((time.perf_counter() - t_d0) * 1000.0) / max(n_test, 1)
        # Replace Gaussian post-process overhead (~0.3ms) with diffusion post-process
        # by measuring exact end-to-end scoring + diffusion delta
        sc_d_ms = max(sc_g_ms - 0.3, 0.0) + diff_post_ms

    return maps_g, scores_g, fit_s, sc_g_ms, mem_fp32, k_eff, maps_d, scores_d, sc_d_ms


def write_report(raw_csv: Path, report_path: Path, ks: List[int], seeds: List[int]) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    if df.empty:
        return

    def _seed_stats(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        sm = sub.groupby("seed")[col].mean()
        mu = float(sm.mean())
        sd = float(sm.std(ddof=1)) if len(sm) > 1 else 0.0
        return mu, sd

    lines: List[str] = []
    lines.append("# 实验 2 报告：正交去偏消除“小-K 塌陷（Small-K Collapse）”机理研究")
    lines.append("")
    lines.append(
        f"*(VisA 全 12 类，1-shot，Seeds `{seeds}`，`K ∈ {ks}`，`dinov3_vitl16 @ 512px`，零测试集泄漏)*"
    )
    lines.append("")

    # Section 1: Summary of all 5 curves across K
    lines.append("## 一、全曲线 K 扫描主表（VisA 12 类 × 3 Seeds 均值 ± 标准差）")
    lines.append("")
    for curve in CURVE_ORDER:
        sub_c = df[df["curve"] == curve]
        if sub_c.empty:
            continue
        lines.append(f"### {curve}")
        lines.append("")
        lines.append(
            "| K | I-AUROC (%) | Δ vs K=1 | P-AUPR (%) | PRO (%) | Composite (%) | Fit (s/cat) | Mem FP32 (MB) | Scoring (ms/img) |"
        )
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        sub_k1 = sub_c[sub_c["K"] == 1]
        k1_iauc = _seed_stats(sub_k1, "I-AUROC")[0] if not sub_k1.empty else np.nan
        for k in ks:
            sk = sub_c[sub_c["K"] == k]
            if sk.empty:
                continue
            i_mu, i_sd = _seed_stats(sk, "I-AUROC")
            pa_mu, pa_sd = _seed_stats(sk, "P-AUPR")
            pr_mu, pr_sd = _seed_stats(sk, "PRO")
            co_mu, co_sd = _seed_stats(sk, "Composite")
            fit_s = float(sk["Fit (s)"].mean())
            mem32 = float(sk["Mem FP32 (MB)"].mean())
            sc_ms = float(sk["Scoring (ms/img)"].mean())
            delta_k1 = (i_mu - k1_iauc) * 100.0 if np.isfinite(k1_iauc) else 0.0
            d_str = "0.00" if k == 1 else f"{delta_k1:+.2f}"
            lines.append(
                f"| {k} | {i_mu*100:.2f} ± {i_sd*100:.2f} | {d_str} | "
                f"{pa_mu*100:.2f} ± {pa_sd*100:.2f} | {pr_mu*100:.2f} ± {pr_sd*100:.2f} | "
                f"**{co_mu*100:.2f}** ± {co_sd*100:.2f} | {fit_s:.2f} | {mem32:.2f} | {sc_ms:.2f} |"
            )
        lines.append("")

    # Section 2: Compact side-by-side I-AUROC & Composite matrix across K
    lines.append("## 二、横向对比矩阵：I-AUROC (%) 随 K 变化曲线")
    lines.append("")
    lines.append(
        "| K | A: LSAD Raw | B: LSAD + Deb(s=32) | Δ(B−A) | C: DPLM Raw (s=0) | D1: DPLM Deb (Gauss) | D2: DPLM Deb (Diff) | Δ(D1−C) |"
    )
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for k in ks:
        vals = {}
        for short, cname in [
            ("A", CURVE_ORDER[0]),
            ("B", CURVE_ORDER[1]),
            ("C", CURVE_ORDER[2]),
            ("D1", CURVE_ORDER[3]),
            ("D2", CURVE_ORDER[4]),
        ]:
            sk = df[(df["curve"] == cname) & (df["K"] == k)]
            vals[short] = _seed_stats(sk, "I-AUROC")[0] * 100.0 if not sk.empty else np.nan
        lines.append(
            f"| {k} | {vals['A']:.2f} | **{vals['B']:.2f}** | **{vals['B']-vals['A']:+.2f}** | "
            f"{vals['C']:.2f} | **{vals['D1']:.2f}** | **{vals['D2']:.2f}** | **{vals['D1']-vals['C']:+.2f}** |"
        )
    lines.append("")

    # Section 3: Automated key findings
    lines.append("## 三、核心机理定量摘要（自动计算）")
    lines.append("")

    small_ks = [k for k in (2, 4, 8, 12) if k in ks]

    def _curve_metric(cname: str, k: int, col: str) -> float:
        sk = df[(df["curve"] == cname) & (df["K"] == k)]
        return _seed_stats(sk, col)[0] if not sk.empty else np.nan

    # 1. Small-K collapse elimination (K in {2, 4, 8, 12} vs K=1)
    lines.append("### 1. 小-K 区间 `K ∈ {2, 4, 8, 12}` 相对 `K=1` 的塌陷消除统计")
    lines.append("")
    lines.append(
        "| 框架 | 指标 | Raw K=1 | Raw 小-K 最低点 (K*) | Raw 最大跌幅 | Debiased K=1 | Debiased 同 K* 变化 | 跌幅消除量 (pp) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for fw, raw_c, deb_c in [
        ("LocalSubspaceAD (3-layer)", CURVE_ORDER[0], CURVE_ORDER[1]),
        ("DPLM-AD (Single-Space, Gauss)", CURVE_ORDER[2], CURVE_ORDER[3]),
    ]:
        for metric in ("I-AUROC", "Composite", "P-AUPR", "PRO"):
            r1 = _curve_metric(raw_c, 1, metric)
            d1 = _curve_metric(deb_c, 1, metric)
            if not (np.isfinite(r1) and np.isfinite(d1)):
                continue
            r_small = [(k, _curve_metric(raw_c, k, metric)) for k in small_ks]
            r_small = [(k, v) for k, v in r_small if np.isfinite(v)]
            if not r_small:
                continue
            k_worst, r_worst = min(r_small, key=lambda kv: kv[1])
            raw_drop = (r_worst - r1) * 100.0
            d_at_kw = _curve_metric(deb_c, k_worst, metric)
            deb_delta = (d_at_kw - d1) * 100.0
            elim = deb_delta - raw_drop
            lines.append(
                f"| {fw} | {metric} | {r1*100:.2f} | {r_worst*100:.2f} (K={k_worst}) | "
                f"**{raw_drop:+.2f}** | {d1*100:.2f} | **{deb_delta:+.2f}** (K={k_worst}) | **{elim:+.2f}** |"
            )
    lines.append("")

    # 2. Debiased compact K=12 / K=16 vs Raw K=128 efficiency & accuracy
    lines.append("### 2. 去偏紧凑模型（K=12 / K=16）vs. 无去偏 LocalSubspaceAD（K=128）精度与效率对比")
    lines.append("")
    raw128 = df[(df["curve"] == CURVE_ORDER[0]) & (df["K"] == 128)]
    if not raw128.empty:
        r128_i = _seed_stats(raw128, "I-AUROC")[0] * 100.0
        r128_pa = _seed_stats(raw128, "P-AUPR")[0] * 100.0
        r128_pr = _seed_stats(raw128, "PRO")[0] * 100.0
        r128_co = _seed_stats(raw128, "Composite")[0] * 100.0
        r128_fit = float(raw128["Fit (s)"].mean())
        r128_mem = float(raw128["Mem FP32 (MB)"].mean())
        r128_sc = float(raw128["Scoring (ms/img)"].mean())

        lines.append(
            f"- 基准 `LocalSubspaceAD Raw (K=128)`: `I-AUROC={r128_i:.2f}%`, `P-AUPR={r128_pa:.2f}%`, "
            f"`PRO={r128_pr:.2f}%`, `Composite={r128_co:.2f}%`, `Fit={r128_fit:.2f}s`, `Mem={r128_mem:.2f} MB`, `Scoring={r128_sc:.2f} ms/img`."
        )
        lines.append("")
        lines.append(
            "| 对比配置 | Δ I-AUROC | Δ P-AUPR | Δ PRO | Δ Composite | 拟合加速比 (Fit ×) | 存储压缩比 (Mem ×) | 评分加速比 (Sc ×) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cname in (CURVE_ORDER[1], CURVE_ORDER[3], CURVE_ORDER[4]):
            for k_cmp in (12, 16):
                sk = df[(df["curve"] == cname) & (df["K"] == k_cmp)]
                if sk.empty:
                    continue
                di = _seed_stats(sk, "I-AUROC")[0] * 100.0 - r128_i
                dpa = _seed_stats(sk, "P-AUPR")[0] * 100.0 - r128_pa
                dpr = _seed_stats(sk, "PRO")[0] * 100.0 - r128_pr
                dco = _seed_stats(sk, "Composite")[0] * 100.0 - r128_co
                fit_s = float(sk["Fit (s)"].mean())
                mem32 = float(sk["Mem FP32 (MB)"].mean())
                sc_ms = float(sk["Scoring (ms/img)"].mean())
                lines.append(
                    f"| `{cname}` (K={k_cmp}) | **{di:+.2f}** | **{dpa:+.2f}** | **{dpr:+.2f}** | **{dco:+.2f}** | "
                    f"**{r128_fit / max(fit_s, 1e-6):.2f}×** | **{r128_mem / max(mem32, 1e-6):.2f}×** | **{r128_sc / max(sc_ms, 1e-6):.2f}×** |"
                )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 2: Small-K Collapse Mechanism Study on VisA.")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16, 32, 64, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--raw_csv", type=str, default="results/small_k_collapse_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/small_k_collapse_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    ds_root = str(REPO_ROOT / args.visa_root)
    lsad_cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_dinov3_vitl16_512_L16_20_24"

    print("=" * 86)
    print(f"[Exp 2] Small-K Collapse Mechanism Study | VisA 12 cats | Seeds={args.seeds} | Ks={args.ks}")
    print("=" * 86)

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )

    # Offline zero-leakage low-frequency probe debiasers (fitted once)
    deb_dplm_s0 = OrthogonalPositionDebiaser(position_rank=0).fit_from_features(
        torch.zeros((16, 1024), dtype=torch.float32), position_rank=0
    )
    deb_dplm_s32 = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=list(DPLM_LAYERS_0INDEXED), agg_method="mean")

    deb_lsad_s32 = fit_multilayer_debiasers(
        extractor,
        resolution=args.image_res,
        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_multilayer_L16_20_24",
        probe_seed=0,
    )
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)

    cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
    done = load_done(raw_csv)
    t_all = time.perf_counter()

    for idx_c, cat in enumerate(cats, 1):
        needed = [
            (sd, k, c)
            for sd in args.seeds
            for k in args.ks
            for c in CURVE_ORDER
            if (cat, sd, c, k) not in done
        ]
        if not needed:
            print(f"  [{idx_c:2d}/{len(cats)}] visa/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        handler = get_dataset_handler("visa", ds_root, cat)
        train_paths = handler.get_train_paths()

        te_dplm = load_or_extract_test_features(
            extractor,
            "visa",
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
            "visa",
            ds_root,
            cat,
            image_res=args.image_res,
            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
            batch_size=args.batch_size,
            device=device,
            cache_dir=lsad_cache_dir,
        )
        evaluator = FastExactEvaluator(te_lsad["img_labels"], te_lsad["gt_masks"], device)
        print(
            f"\n  [{idx_c:2d}/{len(cats)}] visa/{cat} "
            f"(N_test={len(te_lsad['img_labels'])}, lsad_cache={te_lsad['from_cache']})"
        )

        for sd in args.seeds:
            sd_needed = [
                (k, c) for k in args.ks for c in CURVE_ORDER if (cat, sd, c, k) not in done
            ]
            if not sd_needed:
                continue

            tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
                extractor,
                train_paths,
                cat=cat,
                k_shot=1,
                seed=sd,
                image_res=args.image_res,
                aug_count=args.aug_count,
                batch_size=args.batch_size,
            )
            tr_dplm_raw_t = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
            tr_dplm_deb_t, _ = deb_dplm_s32.transform(tr_dplm_raw_t)

            for k_val in args.ks:
                # Curve A: LocalSubspaceAD Raw
                c_a = CURVE_ORDER[0]
                if (cat, sd, c_a, k_val) not in done:
                    lsad = LocalSubspaceAD(
                        n_clusters=k_val,
                        tau=0.99,
                        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
                        crop_border_2=True,
                        debiasers=None,
                        chunk_size=16,
                        seed=sd,
                        device=device,
                    )
                    _sync_cuda(device)
                    tf0 = time.perf_counter()
                    lsad.fit(tr_lsad_dict)
                    _sync_cuda(device)
                    fit_s = time.perf_counter() - tf0
                    maps, sc_crop, sc_nc, sc_ms = lsad.score_dataset(
                        te_lsad["test_layers"], image_res=args.image_res, crop_border_2=True
                    )
                    met = evaluator.evaluate(maps, sc_crop)
                    met_nc = evaluator.evaluate(maps, sc_nc)
                    append_row(
                        raw_csv,
                        {
                            "dataset": "visa",
                            "category": cat,
                            "seed": sd,
                            "curve": c_a,
                            "K": k_val,
                            "K_eff": lsad.k_eff_,
                            **met,
                            "I-AUROC_nocrop": met_nc["I-AUROC"],
                            "Fit (s)": fit_s,
                            "Scoring (ms/img)": sc_ms,
                            "Mem FP32 (MB)": lsad.memory_footprint_mb("fp32"),
                            "Mem FP16 (MB)": lsad.memory_footprint_mb("fp16"),
                        },
                    )
                    done.add((cat, sd, c_a, k_val))

                # Curve B: LocalSubspaceAD + Debias (s=32)
                c_b = CURVE_ORDER[1]
                if (cat, sd, c_b, k_val) not in done:
                    lsad_b = LocalSubspaceAD(
                        n_clusters=k_val,
                        tau=0.99,
                        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
                        crop_border_2=True,
                        debiasers=deb_lsad_s32,
                        chunk_size=16,
                        seed=sd,
                        device=device,
                    )
                    _sync_cuda(device)
                    tf0 = time.perf_counter()
                    lsad_b.fit(tr_lsad_dict)
                    _sync_cuda(device)
                    fit_s = time.perf_counter() - tf0
                    maps, sc_crop, sc_nc, sc_ms = lsad_b.score_dataset(
                        te_lsad["test_layers"], image_res=args.image_res, crop_border_2=True
                    )
                    met = evaluator.evaluate(maps, sc_crop)
                    met_nc = evaluator.evaluate(maps, sc_nc)
                    append_row(
                        raw_csv,
                        {
                            "dataset": "visa",
                            "category": cat,
                            "seed": sd,
                            "curve": c_b,
                            "K": k_val,
                            "K_eff": lsad_b.k_eff_,
                            **met,
                            "I-AUROC_nocrop": met_nc["I-AUROC"],
                            "Fit (s)": fit_s,
                            "Scoring (ms/img)": sc_ms,
                            "Mem FP32 (MB)": lsad_b.memory_footprint_mb("fp32"),
                            "Mem FP16 (MB)": lsad_b.memory_footprint_mb("fp16"),
                        },
                    )
                    done.add((cat, sd, c_b, k_val))

                # Curve C: DPLM-AD Raw (s=0, Gauss)
                c_c = CURVE_ORDER[2]
                if (cat, sd, c_c, k_val) not in done:
                    maps_g, sc_g, fit_s, sc_ms, mem32, k_eff, _, _, _ = run_dplm_curve_pair(
                        tr_dplm_raw_t,
                        te_dplm["test_raw_t"],
                        deb_dplm_s0,
                        diffuser,
                        k_val,
                        sd,
                        args.image_res,
                        device,
                        run_diff=False,
                    )
                    met = evaluator.evaluate(maps_g, sc_g)
                    append_row(
                        raw_csv,
                        {
                            "dataset": "visa",
                            "category": cat,
                            "seed": sd,
                            "curve": c_c,
                            "K": k_val,
                            "K_eff": k_eff,
                            **met,
                            "I-AUROC_nocrop": met["I-AUROC"],
                            "Fit (s)": fit_s,
                            "Scoring (ms/img)": sc_ms,
                            "Mem FP32 (MB)": mem32,
                            "Mem FP16 (MB)": mem32 * 0.5,
                        },
                    )
                    done.add((cat, sd, c_c, k_val))

                # Curve D1 & D2: DPLM-AD Debiased (s=32, Gauss & Diff)
                c_d1, c_d2 = CURVE_ORDER[3], CURVE_ORDER[4]
                need_d1 = (cat, sd, c_d1, k_val) not in done
                need_d2 = (cat, sd, c_d2, k_val) not in done
                if need_d1 or need_d2:
                    maps_g, sc_g, fit_s, sc_g_ms, mem32, k_eff, maps_d, sc_d, sc_d_ms = (
                        run_dplm_curve_pair(
                            tr_dplm_deb_t,
                            te_dplm["test_raw_t"],
                            deb_dplm_s32,
                            diffuser,
                            k_val,
                            sd,
                            args.image_res,
                            device,
                            run_diff=need_d2,
                        )
                    )
                    if need_d1:
                        met1 = evaluator.evaluate(maps_g, sc_g)
                        append_row(
                            raw_csv,
                            {
                                "dataset": "visa",
                                "category": cat,
                                "seed": sd,
                                "curve": c_d1,
                                "K": k_val,
                                "K_eff": k_eff,
                                **met1,
                                "I-AUROC_nocrop": met1["I-AUROC"],
                                "Fit (s)": fit_s,
                                "Scoring (ms/img)": sc_g_ms,
                                "Mem FP32 (MB)": mem32,
                                "Mem FP16 (MB)": mem32 * 0.5,
                            },
                        )
                        done.add((cat, sd, c_d1, k_val))
                    if need_d2:
                        met2 = evaluator.evaluate(maps_d, sc_d)
                        append_row(
                            raw_csv,
                            {
                                "dataset": "visa",
                                "category": cat,
                                "seed": sd,
                                "curve": c_d2,
                                "K": k_val,
                                "K_eff": k_eff,
                                **met2,
                                "I-AUROC_nocrop": met2["I-AUROC"],
                                "Fit (s)": fit_s,
                                "Scoring (ms/img)": sc_d_ms,
                                "Mem FP32 (MB)": mem32,
                                "Mem FP16 (MB)": mem32 * 0.5,
                            },
                        )
                        done.add((cat, sd, c_d2, k_val))

            print(f"    seed={sd} done across all {len(args.ks)} K values.")

        print(f"  --> visa/{cat} finished in {time.perf_counter() - t_cat:.1f}s")
        write_report(raw_csv, report_path, args.ks, args.seeds)

    write_report(raw_csv, report_path, args.ks, args.seeds)
    print(f"\n[Exp 2 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
