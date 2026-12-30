#!/usr/bin/env python3
"""
P0 Mechanistic Controls on VisA (All 12 Categories, 1-Shot, 3 Seeds [0, 1, 2], K in {4, 8, 12, 128}):
  1. Random Orthogonal Projection Control (`Rand-Proj, s=32`) on BOTH LocalSubspaceAD
     (3-layer {16,20,24}) and DPLM-AD (single-space {13..19} OAS + Gauss) — falsifies
     generic dimensionality-reduction regularization as the driver of Small-K recovery.
  2. 2x2 Causal Factorization of Clustering Space x Local PCA/Scoring Space:
       - (Raw-Clust, Raw-PCA)   [from small_k_collapse_raw.csv; verified < 1e-4 equivalence]
       - (Deb-Clust, Raw-PCA)   [debiased clustering -> raw-space local PCA & scoring]
       - (Raw-Clust, Deb-PCA)   [raw-space clustering -> debiased-space local PCA & scoring]
       - (Deb-Clust, Deb-PCA)   [from small_k_collapse_raw.csv]
     Run identically on BOTH LocalSubspaceAD and DPLM-AD to quantify how much Small-K
     recovery originates from fixing clustering vs. fixing subspace/residual scoring vs. synergy.

Outputs:
  - results/p0_decoupling_randproj_raw.csv
  - results/p0_decoupling_randproj_report.md
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import tvar_image_score
from lrm_ad.manifold import (
    estimate_oas_shrinkage,
    normalize_sphere,
    spherical_kmeans_pp,
)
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
    euclidean_kmeans_gpu,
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
    "framework",
    "condition",
    "K",
    "K_eff",
    "I-AUROC",
    "I-AUROC_nocrop",
    "I-AUPR",
    "P-AUROC",
    "P-AUPR",
    "PRO",
    "Composite",
]

FW_LSAD = "LocalSubspaceAD (3-layer)"
FW_DPLM = "DPLM-AD (Single-Space OAS, Gauss)"

COND_RAND = "Rand-Proj (s=32)"
COND_DEB_RAW = "Deb-Clust + Raw-PCA"
COND_RAW_DEB = "Raw-Clust + Deb-PCA"
NEW_CONDS = [COND_RAND, COND_DEB_RAW, COND_RAW_DEB]


def make_random_orthogonal_debiaser(dim: int, s: int, seed: int) -> OrthogonalPositionDebiaser:
    """Create a strictly orthonormal random complement projector B_perp in R^{D x (D-s)}."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    mat = torch.randn((dim, dim), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(mat, mode="complete")
    deb = OrthogonalPositionDebiaser(position_rank=s)
    deb.feature_dim = dim
    deb.debiased_dim = dim - s
    deb.B = q[:, :s].contiguous()
    deb.B_perp = q[:, s:].contiguous()
    deb.probe_mean = torch.zeros(dim, dtype=torch.float64)
    deb.singular_values = None
    deb.metadata = {"type": "random_orthogonal", "seed": seed, "D": dim, "d": dim - s, "s": s}
    return deb


def load_done(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["category"]), int(r["seed"]), str(r["framework"]), str(r["condition"]), int(r["K"]))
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
def fit_and_score_dplm_decoupled(
    x_pca_train: torch.Tensor,
    labels: torch.Tensor,
    x_test_pca: torch.Tensor,
    image_res: int,
    device: torch.device,
    tau: float = 0.95,
    r_max: int = 192,
    chunk_size: int = 16,
) -> Tuple[List[np.ndarray], List[float], int]:
    """
    Exact match to `LocalRiemannianManifold(metric='cone_euclidean', shrinkage='oas', tau=0.95, r_max=192)`
    using externally supplied cluster assignments `labels` (decoupled from PCA/scoring space)
    and fast chunked batched GEMM scoring over all M clusters.
    """
    x_dev = x_pca_train.to(device=device, dtype=torch.float32)
    x_s_train = normalize_sphere(x_dev)
    n_samples, d = x_dev.shape
    labels = labels.to(device=device, dtype=torch.long)
    m_eff = int(labels.max().item()) + 1

    r_max_eff = max(1, min(int(r_max), d - 1))
    eye_d_64 = torch.eye(d, dtype=torch.float64, device=device)

    centroids = torch.empty((m_eff, d), dtype=torch.float32, device=device)
    means = torch.empty((m_eff, d), dtype=torch.float32, device=device)
    bases: List[torch.Tensor] = []
    ranks: List[int] = []

    for m in range(m_eff):
        mask_m = labels == m
        x_m = x_dev[mask_m].to(dtype=torch.float64)
        n_m = int(x_m.shape[0])
        assert n_m >= 2, f"Cluster {m} has {n_m} samples"
        c_m = x_s_train[mask_m].mean(dim=0)
        centroids[m] = c_m / c_m.norm().clamp_min(1e-12)
        v_bar_64 = x_m.mean(dim=0)
        means[m] = v_bar_64.to(dtype=torch.float32)
        x_c = x_m - v_bar_64.unsqueeze(0)
        sigma_hat = (x_c.T @ x_c) / float(max(n_m - 1, 1))
        sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)

        gamma_eff = estimate_oas_shrinkage(sigma_hat, n_samples=n_m, intrinsic_dim=d)
        iso_scale = float(torch.trace(sigma_hat).item()) / float(d)
        if iso_scale <= 1e-12:
            iso_scale = 1e-6
            gamma_eff = max(gamma_eff, 1e-2)
        sigma_tilde = (1.0 - gamma_eff) * sigma_hat + (gamma_eff * iso_scale) * eye_d_64
        sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.T)

        evals, evecs = torch.linalg.eigh(sigma_tilde)
        evals_tan = evals.flip(0).clamp_min(1e-12)
        evecs_tan = evecs.flip(1)

        cluster_r_max = min(r_max_eff, max(1, n_m - 2))
        cum_ev = torch.cumsum(evals_tan, dim=0) / evals_tan.sum().clamp_min(1e-12)
        r_m = int(torch.searchsorted(cum_ev, torch.tensor(tau, dtype=torch.float64, device=device)).item()) + 1
        r_m = max(1, min(r_m, cluster_r_max))

        bases.append(evecs_tan[:, :r_m].contiguous().to(dtype=torch.float32))
        ranks.append(r_m)

    # Pack into chunks for exact & blazing-fast batched scoring (matching LocalRiemannianManifold)
    chunks: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for st in range(0, m_eff, chunk_size):
        ed = min(st + chunk_size, m_eff)
        c_len = ed - st
        mu_c = means[st:ed]
        max_r = max(ranks[st:ed])
        b_c = torch.zeros((c_len, d, max_r), dtype=torch.float32, device=device)
        for off in range(c_len):
            rk = ranks[st + off]
            b_c[off, :, :rk] = bases[st + off]
        chunks.append((st, ed, mu_c, b_c))

    n_test, h_p, w_p, _ = x_test_pca.shape
    p_tot = h_p * w_p
    maps: List[np.ndarray] = []
    scores: List[float] = []
    for i in range(n_test):
        xi = x_test_pca[i].to(device=device, dtype=torch.float32).reshape(p_tot, d)
        xi_s = normalize_sphere(xi)
        cos_sim = xi_s @ centroids.T  # [P, M]
        nearest_idx = cos_sim.argmax(dim=-1)  # [P]
        min_res = torch.full((p_tot,), float("inf"), dtype=torch.float32, device=device)
        for st, ed, mu_c, b_c in chunks:
            diff = xi.unsqueeze(0) - mu_c.unsqueeze(1)  # [C, P, d]
            proj = torch.bmm(diff, b_c)                  # [C, P, R]
            v_res = diff - torch.bmm(proj, b_c.transpose(1, 2))  # [C, P, d]
            res_c = (v_res * v_res).sum(dim=-1)          # [C, P]
            c_ids = torch.arange(st, ed, device=device).unsqueeze(1)  # [C, 1]
            hemi_c = (cos_sim[:, st:ed].T > 0.0) | (nearest_idx.unsqueeze(0) == c_ids)
            res_c = torch.where(hemi_c, res_c, torch.full_like(res_c, float("inf")))
            min_res = torch.minimum(min_res, res_c.min(dim=0).values)
        pm = min_res.reshape(h_p, w_p).detach().cpu().numpy().astype(np.float32)
        amap = post_process_map(pm, image_res, blur=True)
        maps.append(amap)
        scores.append(float(tvar_image_score(amap, rho=1.0)))

    return maps, scores, m_eff


def write_report(raw_csv: Path, base_csv: Path, report_path: Path, ks: List[int]) -> None:
    if not raw_csv.exists() or not base_csv.exists():
        return
    df_new = pd.read_csv(raw_csv)
    df_base = pd.read_csv(base_csv)
    if df_new.empty:
        return

    # Map existing Raw+Raw and Deb+Deb rows from small_k_collapse_raw.csv
    base_map = {
        (FW_LSAD, "Raw-Clust + Raw-PCA"): "Curve A: LocalSubspaceAD Raw",
        (FW_LSAD, "Deb-Clust + Deb-PCA"): "Curve B: LocalSubspaceAD + Debias (s=32)",
        (FW_DPLM, "Raw-Clust + Raw-PCA"): "Curve C: DPLM-AD Raw (s=0, Gauss)",
        (FW_DPLM, "Deb-Clust + Deb-PCA"): "Curve D1: DPLM-AD Debiased (s=32, Gauss)",
    }

    cond_order = [
        "Raw-Clust + Raw-PCA",
        COND_RAND,
        COND_DEB_RAW,
        COND_RAW_DEB,
        "Deb-Clust + Deb-PCA",
    ]

    def _get_sub(fw: str, cond: str, k: int) -> pd.DataFrame:
        if (fw, cond) in base_map:
            return df_base[(df_base["curve"] == base_map[(fw, cond)]) & (df_base["K"] == k)]
        return df_new[(df_new["framework"] == fw) & (df_new["condition"] == cond) & (df_new["K"] == k)]

    def _smean_std(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        if sub.empty:
            return np.nan, np.nan
        sm = sub.groupby("seed")[col].mean()
        return float(sm.mean()) * 100.0, (float(sm.std(ddof=1)) * 100.0 if len(sm) > 1 else 0.0)

    lines: List[str] = []
    lines.append("# P0 机理补强报告：随机正交投影对照 & 聚类×子空间 2×2 因果解耦")
    lines.append("")
    lines.append(
        f"*(VisA 全 12 类，1-shot，Seeds `[0, 1, 2]`，`K ∈ {ks}`，`dinov3_vitl16 @ 512px`，`Raw+Raw` 与 `Deb+Deb` 严格对齐 `small_k_collapse_raw.csv`)*"
    )
    lines.append("")

    for fw in (FW_LSAD, FW_DPLM):
        lines.append(f"## {fw}")
        lines.append("")
        lines.append(
            "| K | Condition | I-AUROC (%) | P-AUPR (%) | PRO (%) | Composite (%) | Δ I-AUROC vs Raw |"
        )
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
        for k in ks:
            raw_i, _ = _smean_std(_get_sub(fw, "Raw-Clust + Raw-PCA", k), "I-AUROC")
            for cond in cond_order:
                sub = _get_sub(fw, cond, k)
                if sub.empty:
                    continue
                im, isd = _smean_std(sub, "I-AUROC")
                pm, psd = _smean_std(sub, "P-AUPR")
                rm, rsd = _smean_std(sub, "PRO")
                cm, csd = _smean_std(sub, "Composite")
                di = im - raw_i if np.isfinite(raw_i) else 0.0
                d_str = "0.00" if cond == "Raw-Clust + Raw-PCA" else f"**{di:+.2f}**"
                lbl = f"**{cond}**" if cond == "Deb-Clust + Deb-PCA" else cond
                lines.append(
                    f"| {k} | {lbl} | {im:.2f} ± {isd:.2f} | {pm:.2f} ± {psd:.2f} | "
                    f"{rm:.2f} ± {rsd:.2f} | **{cm:.2f}** ± {csd:.2f} | {d_str} |"
                )
        lines.append("")

        # Compact 2x2 factorial attribution summary per K
        lines.append(f"### {fw}：2×2 因子分解定量归因（I-AUROC / P-AUPR / PRO / Composite 增量，pp）")
        lines.append("")
        lines.append(
            "| K | 指标 | 总恢复 (Deb+Deb − Raw+Raw) | Rand-Proj 伪效应 | 仅修聚类 (Deb-Clust + Raw-PCA) | 仅修子空间/评分 (Raw-Clust + Deb-PCA) | 协同项 (Interaction) |"
        )
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k in ks:
            for col in ("I-AUROC", "P-AUPR", "PRO", "Composite"):
                v00, _ = _smean_std(_get_sub(fw, "Raw-Clust + Raw-PCA", k), col)
                v10, _ = _smean_std(_get_sub(fw, COND_DEB_RAW, k), col)
                v01, _ = _smean_std(_get_sub(fw, COND_RAW_DEB, k), col)
                v11, _ = _smean_std(_get_sub(fw, "Deb-Clust + Deb-PCA", k), col)
                vrnd, _ = _smean_std(_get_sub(fw, COND_RAND, k), col)
                if not all(np.isfinite(x) for x in (v00, v10, v01, v11, vrnd)):
                    continue
                tot = v11 - v00
                e_rnd = vrnd - v00
                e_cl = v10 - v00
                e_pca = v01 - v00
                inter = tot - e_cl - e_pca
                lines.append(
                    f"| {k} | {col} | **{tot:+.2f}** | {e_rnd:+.2f} | {e_cl:+.2f} | {e_pca:+.2f} | {inter:+.2f} |"
                )
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="P0: Random Orthogonal Projection & 2x2 Clustering/PCA Decoupling.")
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 8, 12, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--base_csv", type=str, default="results/small_k_collapse_raw.csv")
    parser.add_argument("--raw_csv", type=str, default="results/p0_decoupling_randproj_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/p0_decoupling_randproj_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_csv = REPO_ROOT / args.raw_csv
    base_csv = REPO_ROOT / args.base_csv
    report_path = REPO_ROOT / args.report_path
    ds_root = str(REPO_ROOT / args.visa_root)
    lsad_cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_dinov3_vitl16_512_L16_20_24"

    print("=" * 88)
    print(f"[P0 Study] Rand-Proj Control & 2x2 Clustering/PCA Decoupling | VisA 12 cats | Ks={args.ks}")
    print("=" * 88)

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )

    # True positional debiasers (offline low-frequency probes, zero leakage)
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

    # Fixed random orthogonal complement controls (s=32, exact QR orthonormal)
    rand_dplm_s32 = make_random_orthogonal_debiaser(dim=1024, s=32, seed=2026)
    rand_lsad_s32 = {
        int(l): make_random_orthogonal_debiaser(dim=1024, s=32, seed=3000 + int(l))
        for l in LOCAL_SUBSPACE_LAYERS_0INDEXED
    }

    cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
    done = load_done(raw_csv)
    df_base = pd.read_csv(base_csv)
    self_checked = False
    t_all = time.perf_counter()

    for idx_c, cat in enumerate(cats, 1):
        needed = [
            (sd, fw, c, k)
            for sd in args.seeds
            for fw in (FW_LSAD, FW_DPLM)
            for c in NEW_CONDS
            for k in args.ks
            if (cat, sd, fw, c, k) not in done
        ]
        if not needed:
            print(f"  [{idx_c:2d}/{len(cats)}] visa/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        handler = get_dataset_handler("visa", ds_root, cat)
        train_paths = handler.get_train_paths()

        te_dplm = load_or_extract_test_features(
            extractor, "visa", ds_root, cat, args.image_res, list(DPLM_LAYERS_0INDEXED),
            args.batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR,
        )
        te_lsad = load_or_extract_test_multilayer(
            extractor, "visa", ds_root, cat, image_res=args.image_res,
            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED, batch_size=args.batch_size,
            device=device, cache_dir=lsad_cache_dir,
        )
        evaluator = FastExactEvaluator(te_lsad["img_labels"], te_lsad["gt_masks"], device)

        # Pre-project test features for DPLM-AD once per category (saves huge time across seeds & Ks)
        te_dplm_raw = te_dplm["test_raw_t"]  # [N_test, 32, 32, 1024]
        te_dplm_deb, _ = deb_dplm_s32.transform(te_dplm_raw.to(device))
        te_dplm_deb = te_dplm_deb.cpu()
        te_dplm_rnd, _ = rand_dplm_s32.transform(te_dplm_raw.to(device))
        te_dplm_rnd = te_dplm_rnd.cpu()

        print(f"\n  [{idx_c:2d}/{len(cats)}] visa/{cat} (N_test={len(te_lsad['img_labels'])})")

        for sd in args.seeds:
            sd_needed = [
                (fw, c, k)
                for fw in (FW_LSAD, FW_DPLM)
                for c in NEW_CONDS
                for k in args.ks
                if (cat, sd, fw, c, k) not in done
            ]
            if not sd_needed:
                continue

            tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
                extractor, train_paths, cat=cat, k_shot=1, seed=sd,
                image_res=args.image_res, aug_count=args.aug_count, batch_size=args.batch_size,
            )

            # Prepare DPLM-AD train tensors on GPU
            tr_dplm_raw = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
            tr_dplm_deb, _ = deb_dplm_s32.transform(tr_dplm_raw)
            tr_dplm_rnd, _ = rand_dplm_s32.transform(tr_dplm_raw)

            # Prepare LocalSubspaceAD ref-layer tensors for clustering
            ref_raw = tr_lsad_dict[LOCAL_SUBSPACE_REF_LAYER_0INDEXED].to(device=device, dtype=torch.float32)
            ref_deb, _ = deb_lsad_s32[LOCAL_SUBSPACE_REF_LAYER_0INDEXED].transform(ref_raw)

            # One-time exact equivalence self-check against small_k_collapse_raw.csv (BOTH frameworks!)
            if not self_checked:
                k_chk = args.ks[0]
                n_tok = int(tr_dplm_raw.shape[0])
                k_chk_cap = max(1, min(int(k_chk), n_tok // 20))
                _, lbl_d_raw = spherical_kmeans_pp(
                    normalize_sphere(tr_dplm_raw), n_clusters=k_chk_cap,
                    min_cluster_size=5, seed=sd, already_normalized=True,
                )
                m_chk, sc_chk, _ = fit_and_score_dplm_decoupled(
                    tr_dplm_raw, lbl_d_raw, te_dplm_raw, args.image_res, device
                )
                met_chk = evaluator.evaluate(m_chk, sc_chk)
                ref_row = df_base[
                    (df_base["category"] == cat) & (df_base["seed"] == sd)
                    & (df_base["curve"] == "Curve C: DPLM-AD Raw (s=0, Gauss)") & (df_base["K"] == k_chk)
                ].iloc[0]
                diff_i = abs(met_chk["I-AUROC"] - float(ref_row["I-AUROC"]))
                diff_p = abs(met_chk["P-AUPR"] - float(ref_row["P-AUPR"]))
                print(f"    [Self-Check DPLM Raw+Raw K={k_chk}] |dI-AUROC|={diff_i:.2e}, |dP-AUPR|={diff_p:.2e}")
                assert diff_i < 1e-4 and diff_p < 1e-4, f"DPLM mismatch vs base CSV: {diff_i}, {diff_p}"

                _, lbl_l_raw = euclidean_kmeans_gpu(ref_raw, n_clusters=k_chk_cap, min_cluster_size=2, seed=sd)
                mdl_chk = LocalSubspaceAD(
                    n_clusters=k_chk, tau=0.99, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                    ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED, crop_border_2=True,
                    debiasers=None, chunk_size=16, seed=sd, device=device,
                ).fit(tr_lsad_dict, external_labels=lbl_l_raw)
                m_lchk, sc_lchk, _, _ = mdl_chk.score_dataset(te_lsad["test_layers"], args.image_res, True, warmup=False)
                met_lchk = evaluator.evaluate(m_lchk, sc_lchk)
                ref_lrow = df_base[
                    (df_base["category"] == cat) & (df_base["seed"] == sd)
                    & (df_base["curve"] == "Curve A: LocalSubspaceAD Raw") & (df_base["K"] == k_chk)
                ].iloc[0]
                ldiff_i = abs(met_lchk["I-AUROC"] - float(ref_lrow["I-AUROC"]))
                ldiff_p = abs(met_lchk["P-AUPR"] - float(ref_lrow["P-AUPR"]))
                print(f"    [Self-Check LSAD Raw+Raw K={k_chk}] |dI-AUROC|={ldiff_i:.2e}, |dP-AUPR|={ldiff_p:.2e}")
                assert ldiff_i < 1e-4 and ldiff_p < 1e-4, f"LSAD mismatch vs base CSV: {ldiff_i}, {ldiff_p}"
                self_checked = True

            for k_val in args.ks:
                n_tok = int(ref_raw.shape[0])
                k_cap = max(1, min(int(k_val), n_tok // 20))

                # --- Framework 1: LocalSubspaceAD (3-layer) ---
                need_ls_rnd = (cat, sd, FW_LSAD, COND_RAND, k_val) not in done
                need_ls_dr = (cat, sd, FW_LSAD, COND_DEB_RAW, k_val) not in done
                need_ls_rd = (cat, sd, FW_LSAD, COND_RAW_DEB, k_val) not in done

                if need_ls_rnd:
                    mdl = LocalSubspaceAD(
                        n_clusters=k_val, tau=0.99, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED, crop_border_2=True,
                        debiasers=rand_lsad_s32, chunk_size=16, seed=sd, device=device,
                    ).fit(tr_lsad_dict)
                    maps, sc_c, sc_nc, _ = mdl.score_dataset(te_lsad["test_layers"], args.image_res, True, warmup=False)
                    met = evaluator.evaluate(maps, sc_c)
                    i_nc = float(roc_auc_score(evaluator.img_labels, sc_nc))
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_LSAD,
                        "condition": COND_RAND, "K": k_val, "K_eff": mdl.k_eff_,
                        **met, "I-AUROC_nocrop": i_nc,
                    })
                    done.add((cat, sd, FW_LSAD, COND_RAND, k_val))

                if need_ls_dr:
                    _, lbl_ls_deb = euclidean_kmeans_gpu(ref_deb, n_clusters=k_cap, min_cluster_size=2, seed=sd)
                    mdl = LocalSubspaceAD(
                        n_clusters=k_val, tau=0.99, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED, crop_border_2=True,
                        debiasers=None, chunk_size=16, seed=sd, device=device,
                    ).fit(tr_lsad_dict, external_labels=lbl_ls_deb)
                    maps, sc_c, sc_nc, _ = mdl.score_dataset(te_lsad["test_layers"], args.image_res, True, warmup=False)
                    met = evaluator.evaluate(maps, sc_c)
                    i_nc = float(roc_auc_score(evaluator.img_labels, sc_nc))
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_LSAD,
                        "condition": COND_DEB_RAW, "K": k_val, "K_eff": mdl.k_eff_,
                        **met, "I-AUROC_nocrop": i_nc,
                    })
                    done.add((cat, sd, FW_LSAD, COND_DEB_RAW, k_val))

                if need_ls_rd:
                    _, lbl_ls_raw = euclidean_kmeans_gpu(ref_raw, n_clusters=k_cap, min_cluster_size=2, seed=sd)
                    mdl = LocalSubspaceAD(
                        n_clusters=k_val, tau=0.99, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED, crop_border_2=True,
                        debiasers=deb_lsad_s32, chunk_size=16, seed=sd, device=device,
                    ).fit(tr_lsad_dict, external_labels=lbl_ls_raw)
                    maps, sc_c, sc_nc, _ = mdl.score_dataset(te_lsad["test_layers"], args.image_res, True, warmup=False)
                    met = evaluator.evaluate(maps, sc_c)
                    i_nc = float(roc_auc_score(evaluator.img_labels, sc_nc))
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_LSAD,
                        "condition": COND_RAW_DEB, "K": k_val, "K_eff": mdl.k_eff_,
                        **met, "I-AUROC_nocrop": i_nc,
                    })
                    done.add((cat, sd, FW_LSAD, COND_RAW_DEB, k_val))

                # --- Framework 2: DPLM-AD (Single-Space OAS, Gauss) ---
                need_dp_rnd = (cat, sd, FW_DPLM, COND_RAND, k_val) not in done
                need_dp_dr = (cat, sd, FW_DPLM, COND_DEB_RAW, k_val) not in done
                need_dp_rd = (cat, sd, FW_DPLM, COND_RAW_DEB, k_val) not in done

                if need_dp_rnd:
                    _, lbl_dp_rnd = spherical_kmeans_pp(
                        normalize_sphere(tr_dplm_rnd), n_clusters=k_cap, min_cluster_size=5,
                        seed=sd, already_normalized=True,
                    )
                    maps, sc, k_eff = fit_and_score_dplm_decoupled(
                        tr_dplm_rnd, lbl_dp_rnd, te_dplm_rnd, args.image_res, device
                    )
                    met = evaluator.evaluate(maps, sc)
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_DPLM,
                        "condition": COND_RAND, "K": k_val, "K_eff": k_eff,
                        **met, "I-AUROC_nocrop": met["I-AUROC"],
                    })
                    done.add((cat, sd, FW_DPLM, COND_RAND, k_val))

                if need_dp_dr:
                    _, lbl_dp_deb = spherical_kmeans_pp(
                        normalize_sphere(tr_dplm_deb), n_clusters=k_cap, min_cluster_size=5,
                        seed=sd, already_normalized=True,
                    )
                    maps, sc, k_eff = fit_and_score_dplm_decoupled(
                        tr_dplm_raw, lbl_dp_deb, te_dplm_raw, args.image_res, device
                    )
                    met = evaluator.evaluate(maps, sc)
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_DPLM,
                        "condition": COND_DEB_RAW, "K": k_val, "K_eff": k_eff,
                        **met, "I-AUROC_nocrop": met["I-AUROC"],
                    })
                    done.add((cat, sd, FW_DPLM, COND_DEB_RAW, k_val))

                if need_dp_rd:
                    _, lbl_dp_raw = spherical_kmeans_pp(
                        normalize_sphere(tr_dplm_raw), n_clusters=k_cap, min_cluster_size=5,
                        seed=sd, already_normalized=True,
                    )
                    maps, sc, k_eff = fit_and_score_dplm_decoupled(
                        tr_dplm_deb, lbl_dp_raw, te_dplm_deb, args.image_res, device
                    )
                    met = evaluator.evaluate(maps, sc)
                    append_row(raw_csv, {
                        "dataset": "visa", "category": cat, "seed": sd, "framework": FW_DPLM,
                        "condition": COND_RAW_DEB, "K": k_val, "K_eff": k_eff,
                        **met, "I-AUROC_nocrop": met["I-AUROC"],
                    })
                    done.add((cat, sd, FW_DPLM, COND_RAW_DEB, k_val))

            print(f"    seed={sd} done across Ks={args.ks}.")

        print(f"  --> visa/{cat} finished in {time.perf_counter() - t_cat:.1f}s")
        write_report(raw_csv, base_csv, report_path, args.ks)

    write_report(raw_csv, base_csv, report_path, args.ks)
    print(f"\n[P0 Study Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
