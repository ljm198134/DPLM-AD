#!/usr/bin/env python3
"""
Fixed-Rank Disentanglement Control on VisA (All 12 Categories, 1-Shot, 3 Seeds [0, 1, 2]):
Disentangles Pröll & Hegenbart (LocalSubspaceAD Sec. 4.3) rank heterogeneity (unequal r_k
across clusters) and between-condition rank-budget shifts from positional-bias hijacking
on dense DINOv3-L/16 features across BOTH frameworks:
  1. LocalSubspaceAD (3 separate layers {16,20,24}, Layer-20 Euclidean k-means, sample PCA,
     pooled sigma_l^2, 3x3 Gaussian, official border-2 crop for I-AUROC + full-FOV pixel metrics)
  2. DPLM-AD (Single-space {13..19} averaged, spherical k-means++, OAS shrinkage, unnormalized
     local Euclidean subspaces, Gaussian sigma=4)

For every (category, seed, K in {1, 2, 4, 8, 12, 128}, framework) we run:
  - Adaptive (Default): Raw (s=0) vs. Debiased (s=32)  [also logs per-cluster rank mean/std/min/max]
  - Equal-Rank (Matched-Raw-Med): every cluster in BOTH Raw and Debiased is locked to the exact
    same integer rank r_0 = min(round(median(r_k^raw)), min_k(n_k^raw - 2), min_k(n_k^deb - 2), d_deb - 1)
    (strictly rank_std == 0 AND rank_mean_raw == rank_mean_deb == r_0).
  - Fixed-Rank (r=128): every cluster across K and across Raw/Debiased is locked to constant
    r_0 = min(128, min_k(n_k^raw - 2), min_k(n_k^deb - 2), d_deb - 1) (strictly r_k == 128 for all
    K in {1, 2, 4, 8, 12}).

Eigendecompositions are computed ONCE per (cat, seed, K, framework, space) and sliced across
all rank regimes for exact consistency and fast GPU execution.

Outputs:
  - results/fixed_rank_control_raw.csv
  - results/fixed_rank_control_report.md
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats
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
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    load_or_extract_test_features,
)
from src.local_subspace_ad import (
    DPLM_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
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
    "rank_mode",
    "space",
    "K",
    "K_eff",
    "rank_mean",
    "rank_std",
    "rank_min",
    "rank_max",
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

MODE_ADAPT = "Adaptive"
MODE_MATCHED = "Equal-Rank (Matched-Raw-Med)"
MODE_FIXED128 = "Fixed-Rank (r=128)"

SPACE_RAW = "Raw (s=0)"
SPACE_DEB = "Debiased (s=32)"


def load_done(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["category"]), int(r["seed"]), str(r["framework"]), str(r["rank_mode"]), str(r["space"]), int(r["K"]))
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
def fit_lsad_spectra(
    proj_layers: Dict[int, torch.Tensor],
    labels: torch.Tensor,
    layers: Sequence[int],
    tau: float = 0.99,
    eps: float = 1e-12,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    """Compute per-layer per-cluster means, full eigenvectors, eigenvalues, and adaptive ranks once."""
    k_eff = int(labels.max().item()) + 1
    cluster_indices = [torch.nonzero(labels == k, as_tuple=False).squeeze(-1) for k in range(k_eff)]
    counts = [int(idx.numel()) for idx in cluster_indices]

    out: Dict[str, Any] = {
        "k_eff": k_eff,
        "counts": counts,
        "min_n": min(counts),
        "means": {},
        "evecs": {},
        "lam_eff": {},
        "r_max_k": {},
        "adapt_ranks": {},
        "dims": {},
    }

    for l_idx in layers:
        x_all = proj_layers[l_idx]
        d_l = int(x_all.shape[1])
        out["dims"][l_idx] = d_l
        means_l = torch.empty((k_eff, d_l), dtype=torch.float32, device=device)
        evecs_l: List[torch.Tensor] = []
        lam_l: List[torch.Tensor] = []
        rmax_l: List[int] = []
        adapt_r_l: List[int] = []

        for k in range(k_eff):
            x_k = x_all[cluster_indices[k]]
            n_k = int(x_k.shape[0])
            mu_k = x_k.mean(dim=0)
            means_l[k] = mu_k
            x_c = x_k - mu_k.unsqueeze(0)
            r_max_k = min(n_k - 1, d_l)

            if n_k < d_l:
                _, s_vals, vh = torch.linalg.svd(x_c, full_matrices=False)
                lam = (s_vals.to(torch.float64).pow(2)) / float(n_k - 1)
                v_mat = vh.T
            else:
                cov = (x_c.T @ x_c).to(torch.float64) / float(n_k - 1)
                cov = 0.5 * (cov + cov.T)
                evals, evecs = torch.linalg.eigh(cov)
                lam = evals.flip(0).clamp_min(0.0)
                v_mat = evecs.flip(1).to(torch.float32)

            lam_eff = lam[:r_max_k].clamp_min(0.0)
            total_var = float(lam_eff.sum().item())
            if total_var <= eps or r_max_k <= 0:
                r_k = 0
            else:
                cum_ratio = torch.cumsum(lam_eff, dim=0) / total_var
                hits = torch.nonzero(cum_ratio >= tau, as_tuple=False)
                r_k = int(hits[0].item()) + 1 if hits.numel() > 0 else r_max_k
                r_k = max(1, min(r_k, r_max_k))

            evecs_l.append(v_mat[:, :r_max_k].contiguous().to(dtype=torch.float32))
            lam_l.append(lam_eff)
            rmax_l.append(r_max_k)
            adapt_r_l.append(r_k)

        out["means"][l_idx] = means_l
        out["evecs"][l_idx] = evecs_l
        out["lam_eff"][l_idx] = lam_l
        out["r_max_k"][l_idx] = rmax_l
        out["adapt_ranks"][l_idx] = adapt_r_l

    return out


@torch.no_grad()
def score_lsad_with_ranks(
    spectra: Dict[str, Any],
    ranks_per_layer: Dict[int, List[int]],
    test_proj_layers: Dict[int, torch.Tensor],
    layers: Sequence[int],
    image_res: int,
    device: torch.device,
    chunk_size: int = 16,
    eps: float = 1e-12,
) -> Tuple[List[np.ndarray], List[float], List[float]]:
    """Score LocalSubspaceAD using exact Eq. (5) pooled sigma_l^2 & Eq. (7)-(8) for any rank vector."""
    k_eff = spectra["k_eff"]
    counts = spectra["counts"]

    sigma2: Dict[int, float] = {}
    chunks: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    for l_idx in layers:
        d_l = spectra["dims"][l_idx]
        means_l = spectra["means"][l_idx]
        evecs_l = spectra["evecs"][l_idx]
        lam_l = spectra["lam_eff"][l_idx]
        rmax_l = spectra["r_max_k"][l_idx]
        r_vec = ranks_per_layer[l_idx]

        num_sig = 0.0
        den_sig = 0.0
        bases_l: List[torch.Tensor] = []
        for k in range(k_eff):
            rk = int(r_vec[k])
            rmk = rmax_l[k]
            bases_l.append(evecs_l[k][:, :rk].contiguous() if rk > 0 else torch.empty((d_l, 0), dtype=torch.float32, device=device))
            tail_sum = float(lam_l[k][rk:].sum().item()) if rk < rmk else 0.0
            num_sig += float(counts[k]) * tail_sum
            den_sig += float(counts[k]) * float(max(rmk - rk, 1))
        sigma2[l_idx] = (num_sig / max(den_sig, 1.0)) + eps

        chunks_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for st in range(0, k_eff, chunk_size):
            ed = min(st + chunk_size, k_eff)
            c_len = ed - st
            mu_c = means_l[st:ed]
            max_r = max(r_vec[st:ed]) if c_len > 0 else 0
            b_c = torch.zeros((c_len, d_l, max(max_r, 1)), dtype=torch.float32, device=device)
            for off in range(c_len):
                rk = int(r_vec[st + off])
                if rk > 0:
                    b_c[off, :, :rk] = bases_l[st + off]
            chunks_l.append((mu_c, b_c))
        chunks[l_idx] = chunks_l

    ref_l = layers[0]
    n_test, h_p, w_p, _ = test_proj_layers[ref_l].shape
    p_tot = h_p * w_p

    maps: List[np.ndarray] = []
    scores_crop: List[float] = []
    scores_nocrop: List[float] = []

    for i in range(n_test):
        tot_res = torch.zeros((p_tot, k_eff), dtype=torch.float32, device=device)
        for l_idx in layers:
            x_l = test_proj_layers[l_idx][i].to(device=device, dtype=torch.float32).reshape(p_tot, -1)
            inv_s2 = 1.0 / sigma2[l_idx]
            col_off = 0
            for mu_c, b_c in chunks[l_idx]:
                c_len = mu_c.shape[0]
                diff = x_l.unsqueeze(0) - mu_c.unsqueeze(1)
                norm_sq = (diff * diff).sum(dim=-1)
                proj = torch.bmm(diff, b_c)
                proj_sq = (proj * proj).sum(dim=-1)
                d_lk = (norm_sq - proj_sq).clamp_min(0.0).T
                tot_res[:, col_off : col_off + c_len].add_(d_lk, alpha=inv_s2)
                col_off += c_len

        pm_t = tot_res.min(dim=-1).values.reshape(h_p, w_p)
        pm_np = pm_t.detach().cpu().numpy().astype(np.float32)
        amap = post_process_map(pm_np, image_res, blur=True)
        maps.append(amap)
        scores_nocrop.append(float(tvar_image_score(amap, rho=1.0)))
        if h_p > 4 and w_p > 4:
            pm_crop = pm_np[2:-2, 2:-2]
            amap_crop = post_process_map(pm_crop, image_res, blur=True)
            scores_crop.append(float(tvar_image_score(amap_crop, rho=1.0)))
        else:
            scores_crop.append(scores_nocrop[-1])

    return maps, scores_crop, scores_nocrop


@torch.no_grad()
def fit_dplm_spectra(
    x_pca_train: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    tau: float = 0.95,
    r_max: int = 192,
) -> Dict[str, Any]:
    """Compute OAS-shrunk per-cluster means, centroids, full eigenvectors, and adaptive ranks once."""
    x_dev = x_pca_train.to(device=device, dtype=torch.float32)
    x_s_train = normalize_sphere(x_dev)
    _, d = x_dev.shape
    labels = labels.to(device=device, dtype=torch.long)
    m_eff = int(labels.max().item()) + 1

    r_max_eff = max(1, min(int(r_max), d - 1))
    eye_d_64 = torch.eye(d, dtype=torch.float64, device=device)

    centroids = torch.empty((m_eff, d), dtype=torch.float32, device=device)
    means = torch.empty((m_eff, d), dtype=torch.float32, device=device)
    evecs_list: List[torch.Tensor] = []
    adapt_ranks: List[int] = []
    counts: List[int] = []

    for m in range(m_eff):
        mask_m = labels == m
        x_m = x_dev[mask_m].to(dtype=torch.float64)
        n_m = int(x_m.shape[0])
        counts.append(n_m)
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

        # Keep up to r_max_eff eigenvectors (enough for both adaptive and fixed<=192)
        keep_r = min(max(r_max_eff, 256), d - 1)
        evecs_list.append(evecs_tan[:, :keep_r].contiguous().to(dtype=torch.float32))
        adapt_ranks.append(r_m)

    return {
        "m_eff": m_eff,
        "d": d,
        "counts": counts,
        "min_n": min(counts),
        "centroids": centroids,
        "means": means,
        "evecs": evecs_list,
        "adapt_ranks": adapt_ranks,
    }


@torch.no_grad()
def score_dplm_with_ranks(
    spectra: Dict[str, Any],
    ranks: List[int],
    x_test_pca: torch.Tensor,
    image_res: int,
    device: torch.device,
    chunk_size: int = 16,
) -> Tuple[List[np.ndarray], List[float]]:
    m_eff = spectra["m_eff"]
    d = spectra["d"]
    centroids = spectra["centroids"]
    means = spectra["means"]
    evecs_list = spectra["evecs"]

    chunks: List[Tuple[int, int, torch.Tensor, torch.Tensor]] = []
    for st in range(0, m_eff, chunk_size):
        ed = min(st + chunk_size, m_eff)
        c_len = ed - st
        mu_c = means[st:ed]
        max_r = max(ranks[st:ed])
        b_c = torch.zeros((c_len, d, max_r), dtype=torch.float32, device=device)
        for off in range(c_len):
            rk = int(ranks[st + off])
            b_c[off, :, :rk] = evecs_list[st + off][:, :rk]
        chunks.append((st, ed, mu_c, b_c))

    n_test, h_p, w_p, _ = x_test_pca.shape
    p_tot = h_p * w_p
    maps: List[np.ndarray] = []
    scores: List[float] = []
    for i in range(n_test):
        xi = x_test_pca[i].to(device=device, dtype=torch.float32).reshape(p_tot, d)
        xi_s = normalize_sphere(xi)
        cos_sim = xi_s @ centroids.T
        nearest_idx = cos_sim.argmax(dim=-1)
        min_res = torch.full((p_tot,), float("inf"), dtype=torch.float32, device=device)
        for st, ed, mu_c, b_c in chunks:
            diff = xi.unsqueeze(0) - mu_c.unsqueeze(1)
            proj = torch.bmm(diff, b_c)
            v_res = diff - torch.bmm(proj, b_c.transpose(1, 2))
            res_c = (v_res * v_res).sum(dim=-1)
            c_ids = torch.arange(st, ed, device=device).unsqueeze(1)
            hemi_c = (cos_sim[:, st:ed].T > 0.0) | (nearest_idx.unsqueeze(0) == c_ids)
            res_c = torch.where(hemi_c, res_c, torch.full_like(res_c, float("inf")))
            min_res = torch.minimum(min_res, res_c.min(dim=0).values)
        pm = min_res.reshape(h_p, w_p).detach().cpu().numpy().astype(np.float32)
        amap = post_process_map(pm, image_res, blur=True)
        maps.append(amap)
        scores.append(float(tvar_image_score(amap, rho=1.0)))

    return maps, scores


def rank_stats(r_list: List[int]) -> Dict[str, float]:
    arr = np.asarray(r_list, dtype=np.float64)
    return {
        "rank_mean": float(arr.mean()),
        "rank_std": float(arr.std(ddof=0)),
        "rank_min": float(arr.min()),
        "rank_max": float(arr.max()),
    }


def write_report(raw_csv: Path, report_path: Path, ks: List[int]) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    if df.empty:
        return

    lines: List[str] = [
        "# Fixed-Rank vs. Positional-Bias Disentanglement Control (VisA 12 Categories, 1-Shot, 3 Seeds)",
        "",
        "Disentangles Pröll & Hegenbart (LocalSubspaceAD Sec. 4.3) rank heterogeneity (`std(r_k) > 0`) and between-condition rank-budget shifts (`mean(r_k^deb) != mean(r_k^raw)`) from positional-bias hijacking on `DINOv3-L/16@512`.",
        "",
    ]

    for fw in (FW_LSAD, FW_DPLM):
        lines.append(f"## {fw}")
        lines.append("")
        lines.append(
            "| Rank Mode | K | Space | Rank (mean ± std) | I-AUROC (%) | Δ vs K=1 | P-AUPR (%) | PRO (%) | Comp. (%) | Deb − Raw (I / P-AP / PRO; p_c I) |"
        )
        lines.append("|---|---:|---|---|---:|---:|---:|---:|---:|---|")
        sub_fw = df[df["framework"] == fw]

        for mode in (MODE_ADAPT, MODE_MATCHED, MODE_FIXED128):
            sub_m = sub_fw[sub_fw["rank_mode"] == mode]
            if sub_m.empty:
                continue
            # K=1 baseline per space
            k1_i = {}
            for sp in (SPACE_RAW, SPACE_DEB):
                g1 = sub_m[(sub_m["K"] == 1) & (sub_m["space"] == sp)]
                if not g1.empty:
                    k1_i[sp] = float(g1.groupby("seed")["I-AUROC"].mean().mean()) * 100.0

            for k_val in ks:
                sub_k = sub_m[sub_m["K"] == k_val]
                if sub_k.empty:
                    continue
                # Paired category-level p-value for Deb - Raw on I-AUROC
                g_raw = sub_k[sub_k["space"] == SPACE_RAW]
                g_deb = sub_k[sub_k["space"] == SPACE_DEB]
                delta_str = "--"
                if not g_raw.empty and not g_deb.empty:
                    c_raw = g_raw.groupby("category")[["I-AUROC", "P-AUPR", "PRO"]].mean()
                    c_deb = g_deb.groupby("category")[["I-AUROC", "P-AUPR", "PRO"]].mean()
                    common = c_raw.index.intersection(c_deb.index)
                    if len(common) >= 2:
                        di = (c_deb.loc[common, "I-AUROC"] - c_raw.loc[common, "I-AUROC"]) * 100.0
                        dp = (c_deb.loc[common, "P-AUPR"] - c_raw.loc[common, "P-AUPR"]) * 100.0
                        dr = (c_deb.loc[common, "PRO"] - c_raw.loc[common, "PRO"]) * 100.0
                        _, p_c = stats.ttest_rel(c_deb.loc[common, "I-AUROC"], c_raw.loc[common, "I-AUROC"])
                        delta_str = f"{di.mean():+.2f} / {dp.mean():+.2f} / {dr.mean():+.2f} (p={p_c:.2e})"

                for sp in (SPACE_RAW, SPACE_DEB):
                    g = sub_k[sub_k["space"] == sp]
                    if g.empty:
                        continue
                    ps = g.groupby("seed")[["I-AUROC", "P-AUPR", "PRO", "Composite"]].mean() * 100.0
                    rm = g["rank_mean"].mean()
                    rs = g["rank_std"].mean()
                    i_mn, i_sd = ps["I-AUROC"].mean(), ps["I-AUROC"].std(ddof=1) if len(ps) > 1 else 0.0
                    pa_mn, pa_sd = ps["P-AUPR"].mean(), ps["P-AUPR"].std(ddof=1) if len(ps) > 1 else 0.0
                    pr_mn, pr_sd = ps["PRO"].mean(), ps["PRO"].std(ddof=1) if len(ps) > 1 else 0.0
                    c_mn, c_sd = ps["Composite"].mean(), ps["Composite"].std(ddof=1) if len(ps) > 1 else 0.0
                    d_k1 = f"{i_mn - k1_i[sp]:+.2f}" if sp in k1_i else "--"
                    d_col = delta_str if sp == SPACE_DEB else ""
                    lines.append(
                        f"| {mode} | {k_val} | {sp} | {rm:.1f} ± {rs:.1f} | {i_mn:.2f}±{i_sd:.2f} | {d_k1} | {pa_mn:.2f}±{pa_sd:.2f} | {pr_mn:.2f}±{pr_sd:.2f} | {c_mn:.2f}±{c_sd:.2f} | {d_col} |"
                    )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visa_root", type=str, default=str(REPO_ROOT / "datasets/VisA_pytorch/1cls"))
    parser.add_argument("--dinov3_repo", type=str, default=str(DEFAULT_DINOV3_REPO))
    parser.add_argument("--dinov3_weights", type=str, default=str(DEFAULT_DINOV3_WEIGHTS))
    parser.add_argument("--test_cache_dplm", type=str, default=str(DEFAULT_TEST_CACHE_DIR))
    parser.add_argument("--test_cache_lsad", type=str, default=str(REPO_ROOT / ".cache/lrm_ad/paper_test_cache_dinov3_vitl16_512_L16_20_24"))
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 12, 128])
    parser.add_argument("--out_csv", type=str, default=str(REPO_ROOT / "results/fixed_rank_control_raw.csv"))
    parser.add_argument("--out_report", type=str, default=str(REPO_ROOT / "results/fixed_rank_control_report.md"))
    parser.add_argument("--base_csv", type=str, default=str(REPO_ROOT / "results/small_k_collapse_raw.csv"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_csv = Path(args.out_csv)
    report_path = Path(args.out_report)
    df_base = pd.read_csv(args.base_csv)
    done = load_done(raw_csv)

    t_all = time.perf_counter()
    print(f"[Fixed-Rank Control] Device={device}, Ks={args.ks}, Seeds={args.seeds}, Already done={len(done)}")

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )

    # Fit offline probe debiasers once (identical to small_k_collapse & p0 scripts)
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

    cats = sorted([p.name for p in Path(args.visa_root).iterdir() if p.is_dir() and p.name != "split_csv"])
    self_checked = False

    for idx_c, cat in enumerate(cats, 1):
        t_cat = time.perf_counter()
        handler = get_dataset_handler("visa", args.visa_root, cat)
        train_paths = handler.get_train_paths()

        te_lsad = load_or_extract_test_multilayer(
            extractor=extractor,
            ds_name="visa",
            ds_root=args.visa_root,
            cat=cat,
            image_res=args.image_res,
            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
            batch_size=args.batch_size,
            device=device,
            cache_dir=Path(args.test_cache_lsad),
        )
        te_dplm = load_or_extract_test_features(
            extractor, "visa", args.visa_root, cat, args.image_res,
            list(DPLM_LAYERS_0INDEXED), args.batch_size, device,
            cache_dir=Path(args.test_cache_dplm),
        )
        evaluator = FastExactEvaluator(te_lsad["img_labels"], te_lsad["gt_masks"], device)

        # Pre-project test features once per category
        te_lsad_raw = te_lsad["test_layers"]
        te_lsad_deb: Dict[int, torch.Tensor] = {}
        for l_idx in LOCAL_SUBSPACE_LAYERS_0INDEXED:
            x_l = te_lsad_raw[l_idx]
            n_t, h_p, w_p, d_l = x_l.shape
            x_proj, _ = deb_lsad_s32[l_idx].transform(x_l.reshape(-1, d_l).to(device))
            te_lsad_deb[l_idx] = x_proj.reshape(n_t, h_p, w_p, -1).cpu()

        te_dplm_raw = te_dplm["test_raw_t"]
        te_dplm_deb, _ = deb_dplm_s32.transform(te_dplm_raw.to(device))
        te_dplm_deb = te_dplm_deb.cpu()

        print(f"\n[{idx_c:2d}/{len(cats)}] visa/{cat} (N_test={len(te_lsad['img_labels'])})")

        for sd in args.seeds:
            needed = [
                (fw, m, sp, k)
                for fw in (FW_LSAD, FW_DPLM)
                for m in (MODE_ADAPT, MODE_MATCHED, MODE_FIXED128)
                for sp in (SPACE_RAW, SPACE_DEB)
                for k in args.ks
                if (cat, sd, fw, m, sp, k) not in done
            ]
            if not needed:
                continue

            tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
                extractor, train_paths, cat=cat, k_shot=1, seed=sd,
                image_res=args.image_res, aug_count=args.aug_count, batch_size=args.batch_size,
            )

            tr_dplm_raw = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
            tr_dplm_deb, _ = deb_dplm_s32.transform(tr_dplm_raw)

            tr_lsad_raw_dev = {l: tr_lsad_dict[l].to(device=device, dtype=torch.float32) for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
            tr_lsad_deb_dev = {l: deb_lsad_s32[l].transform(tr_lsad_raw_dev[l])[0] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}

            ref_raw = tr_lsad_raw_dev[LOCAL_SUBSPACE_REF_LAYER_0INDEXED]
            ref_deb = tr_lsad_deb_dev[LOCAL_SUBSPACE_REF_LAYER_0INDEXED]
            n_tok = int(ref_raw.shape[0])

            for k_val in args.ks:
                k_cap = max(1, min(int(k_val), n_tok // 20))

                # ============================================================
                # Framework 1: LocalSubspaceAD (3-layer)
                # ============================================================
                need_ls = any(
                    (cat, sd, FW_LSAD, m, sp, k_val) not in done
                    for m in (MODE_ADAPT, MODE_MATCHED, MODE_FIXED128)
                    for sp in (SPACE_RAW, SPACE_DEB)
                )
                if need_ls:
                    if k_cap == 1:
                        lbl_l_raw = torch.zeros(n_tok, dtype=torch.long, device=device)
                        lbl_l_deb = torch.zeros(n_tok, dtype=torch.long, device=device)
                    else:
                        _, lbl_l_raw = euclidean_kmeans_gpu(ref_raw, n_clusters=k_cap, min_cluster_size=2, seed=sd)
                        _, lbl_l_deb = euclidean_kmeans_gpu(ref_deb, n_clusters=k_cap, min_cluster_size=2, seed=sd)

                    spec_l_raw = fit_lsad_spectra(tr_lsad_raw_dev, lbl_l_raw, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)
                    spec_l_deb = fit_lsad_spectra(tr_lsad_deb_dev, lbl_l_deb, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)

                    safe_max_r_l = min(spec_l_raw["min_n"] - 1, spec_l_deb["min_n"] - 1, 991)
                    matched_r_l = {
                        l: max(1, min(int(round(float(np.median(spec_l_raw["adapt_ranks"][l])))), safe_max_r_l))
                        for l in LOCAL_SUBSPACE_LAYERS_0INDEXED
                    }
                    fixed128_r_l = {
                        l: max(1, min(128, safe_max_r_l))
                        for l in LOCAL_SUBSPACE_LAYERS_0INDEXED
                    }

                    ls_rank_plans = [
                        (MODE_ADAPT, SPACE_RAW, spec_l_raw, spec_l_raw["adapt_ranks"], te_lsad_raw),
                        (MODE_ADAPT, SPACE_DEB, spec_l_deb, spec_l_deb["adapt_ranks"], te_lsad_deb),
                        (MODE_MATCHED, SPACE_RAW, spec_l_raw, {l: [matched_r_l[l]] * spec_l_raw["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}, te_lsad_raw),
                        (MODE_MATCHED, SPACE_DEB, spec_l_deb, {l: [matched_r_l[l]] * spec_l_deb["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}, te_lsad_deb),
                        (MODE_FIXED128, SPACE_RAW, spec_l_raw, {l: [fixed128_r_l[l]] * spec_l_raw["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}, te_lsad_raw),
                        (MODE_FIXED128, SPACE_DEB, spec_l_deb, {l: [fixed128_r_l[l]] * spec_l_deb["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}, te_lsad_deb),
                    ]
                    for mode, sp, spec_obj, r_dict, te_dict in ls_rank_plans:
                        if (cat, sd, FW_LSAD, mode, sp, k_val) in done:
                            continue
                        maps, sc_c, sc_nc = score_lsad_with_ranks(
                            spec_obj, r_dict, te_dict, LOCAL_SUBSPACE_LAYERS_0INDEXED, args.image_res, device
                        )
                        met = evaluator.evaluate(maps, sc_c)
                        i_nc = float(roc_auc_score(evaluator.img_labels, sc_nc))
                        # Aggregate rank stats across all 3 layers & K clusters
                        all_r = [r for l in LOCAL_SUBSPACE_LAYERS_0INDEXED for r in r_dict[l]]
                        # Compute per-layer within-layer std (mean across 3 layers) so rank_std reflects within-layer heterogeneity!
                        within_layer_std = float(np.mean([np.std(r_dict[l], ddof=0) for l in LOCAL_SUBSPACE_LAYERS_0INDEXED]))
                        rs_info = rank_stats(all_r)
                        rs_info["rank_std"] = within_layer_std

                        if (not self_checked) and mode == MODE_ADAPT and sp == SPACE_RAW and k_val == 4:
                            ref_r = df_base[
                                (df_base["category"] == cat) & (df_base["seed"] == sd)
                                & (df_base["curve"] == "Curve A: LocalSubspaceAD Raw") & (df_base["K"] == 4)
                            ].iloc[0]
                            di = abs(met["I-AUROC"] - float(ref_r["I-AUROC"]))
                            dp = abs(met["P-AUPR"] - float(ref_r["P-AUPR"]))
                            print(f"  [Self-Check LSAD Adaptive Raw K=4] |dI|={di:.2e}, |dP-AP|={dp:.2e}")
                            assert di < 1e-4 and dp < 1e-4, f"LSAD mismatch: {di}, {dp}"

                        append_row(raw_csv, {
                            "dataset": "visa", "category": cat, "seed": sd,
                            "framework": FW_LSAD, "rank_mode": mode, "space": sp,
                            "K": k_val, "K_eff": spec_obj["k_eff"],
                            **rs_info, **met, "I-AUROC_nocrop": i_nc,
                        })
                        done.add((cat, sd, FW_LSAD, mode, sp, k_val))

                # ============================================================
                # Framework 2: DPLM-AD (Single-Space OAS, Gauss)
                # ============================================================
                need_dp = any(
                    (cat, sd, FW_DPLM, m, sp, k_val) not in done
                    for m in (MODE_ADAPT, MODE_MATCHED, MODE_FIXED128)
                    for sp in (SPACE_RAW, SPACE_DEB)
                )
                if need_dp:
                    if k_cap == 1:
                        lbl_d_raw = torch.zeros(n_tok, dtype=torch.long, device=device)
                        lbl_d_deb = torch.zeros(n_tok, dtype=torch.long, device=device)
                    else:
                        _, lbl_d_raw = spherical_kmeans_pp(
                            normalize_sphere(tr_dplm_raw), n_clusters=k_cap, min_cluster_size=5,
                            seed=sd, already_normalized=True,
                        )
                        _, lbl_d_deb = spherical_kmeans_pp(
                            normalize_sphere(tr_dplm_deb), n_clusters=k_cap, min_cluster_size=5,
                            seed=sd, already_normalized=True,
                        )

                    spec_d_raw = fit_dplm_spectra(tr_dplm_raw, lbl_d_raw, device, tau=0.95, r_max=192)
                    spec_d_deb = fit_dplm_spectra(tr_dplm_deb, lbl_d_deb, device, tau=0.95, r_max=192)

                    safe_max_r_d = min(spec_d_raw["min_n"] - 2, spec_d_deb["min_n"] - 2, 192)
                    matched_r_d = max(1, min(int(round(float(np.median(spec_d_raw["adapt_ranks"])))), safe_max_r_d))
                    fixed128_r_d = max(1, min(128, safe_max_r_d))

                    dp_rank_plans = [
                        (MODE_ADAPT, SPACE_RAW, spec_d_raw, spec_d_raw["adapt_ranks"], te_dplm_raw),
                        (MODE_ADAPT, SPACE_DEB, spec_d_deb, spec_d_deb["adapt_ranks"], te_dplm_deb),
                        (MODE_MATCHED, SPACE_RAW, spec_d_raw, [matched_r_d] * spec_d_raw["m_eff"], te_dplm_raw),
                        (MODE_MATCHED, SPACE_DEB, spec_d_deb, [matched_r_d] * spec_d_deb["m_eff"], te_dplm_deb),
                        (MODE_FIXED128, SPACE_RAW, spec_d_raw, [fixed128_r_d] * spec_d_raw["m_eff"], te_dplm_raw),
                        (MODE_FIXED128, SPACE_DEB, spec_d_deb, [fixed128_r_d] * spec_d_deb["m_eff"], te_dplm_deb),
                    ]
                    for mode, sp, spec_obj, r_vec, te_t in dp_rank_plans:
                        if (cat, sd, FW_DPLM, mode, sp, k_val) in done:
                            continue
                        maps, sc = score_dplm_with_ranks(spec_obj, r_vec, te_t, args.image_res, device)
                        met = evaluator.evaluate(maps, sc)
                        rs_info = rank_stats(r_vec)

                        if (not self_checked) and mode == MODE_ADAPT and sp == SPACE_RAW and k_val == 4:
                            ref_r = df_base[
                                (df_base["category"] == cat) & (df_base["seed"] == sd)
                                & (df_base["curve"] == "Curve C: DPLM-AD Raw (s=0, Gauss)") & (df_base["K"] == 4)
                            ].iloc[0]
                            di = abs(met["I-AUROC"] - float(ref_r["I-AUROC"]))
                            dp = abs(met["P-AUPR"] - float(ref_r["P-AUPR"]))
                            print(f"  [Self-Check DPLM Adaptive Raw K=4] |dI|={di:.2e}, |dP-AP|={dp:.2e}")
                            assert di < 1e-4 and dp < 1e-4, f"DPLM mismatch: {di}, {dp}"
                            self_checked = True

                        append_row(raw_csv, {
                            "dataset": "visa", "category": cat, "seed": sd,
                            "framework": FW_DPLM, "rank_mode": mode, "space": sp,
                            "K": k_val, "K_eff": spec_obj["m_eff"],
                            **rs_info, **met, "I-AUROC_nocrop": met["I-AUROC"],
                        })
                        done.add((cat, sd, FW_DPLM, mode, sp, k_val))

            print(f"  seed={sd} done.")

        print(f"  --> visa/{cat} finished in {time.perf_counter() - t_cat:.1f}s")
        write_report(raw_csv, report_path, args.ks)

    write_report(raw_csv, report_path, args.ks)
    print(f"\n[Fixed-Rank Control Done] Total time: {(time.perf_counter() - t_all)/60.0:.2f} min")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
