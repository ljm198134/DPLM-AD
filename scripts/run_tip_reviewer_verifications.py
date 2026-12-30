#!/usr/bin/env python3
"""
IEEE TIP Pre-Submission Reviewer Verification Suite (`scripts/run_tip_reviewer_verifications.py`)

Reuses cached `dinov3_vitl16@512` (`layers=[13..19]`) test features and runs all
five targeted verification experiments requested by the simulated IEEE TIP review:

  Exp A (Reviewer 1 #3 & Reviewer 2 #5):
    Strictly paired Raw-Feature vs. Debiased-Feature Graph Diffusion & Valid-Mask
    (globally symmetric W_{pq}=W_{qp}) boundary ablation on identical initial residual
    maps `s0` (All 27 MVTec+VisA categories, 1-shot x 5 seeds). Also logs per-image
    PRO differences on seed=0 to locate defect-boundary examples.

  Exp B (Reviewer 1 #2):
    Equal-budget probe comparison: 12 Low-Frequency probes vs. 12 White-Noise probes
    vs. 1 White-Noise probe (all s=32, matched OAS + Gaussian & Raw-Graph Diffusion):
      (B1) 5-data-seed matched 2x2 synergy (M=1 vs M=12) with equal 12-probe budget;
      (B2) 5-probe-seed basis stability at fixed data_seed=0 (LowFreq-12, Noise-12, Noise-1);
      (B3) Real-image positional energy, centered variance share, mean-vector alignment
           ||B^T mu_real||^2 / ||mu_real||^2, and linear R^2_pos across all 27 categories.

  Exp C (Reviewer 2 #4):
    Empirical verification of Proposition 2 assumptions on real cached features
    (All 27 categories, 1-shot, seed=0): intra-cluster positional variance ratio,
    relative positional residual energy, ambient subspace alignment ||B^T C_m||_F^2 / s
    (global M=1 vs raw local M=12), and empirical Euclidean/spherical objective checks.

  Exp D (Reviewer 3 #9 - LOCO):
    MVTec-LOCO split evaluation separating `structural_anomalies` and `logical_anomalies`
    against the same normal (`good`) test images (5 categories x 1/2/4-shot x 5 seeds,
    strictly paired SubspaceAD vs. DPLM-AD).

  Exp E (Reviewer 3 #8 - Phase Diagram):
    Leave-One-Dataset-Out (LODO) validation of the (D_cent, kappa_med) selection rule
    on `results/tip_mod3_phase_diagram_36cats.csv`.

Outputs:
  - results/tip_rev_expA_diffusion_raw.csv
  - results/tip_rev_expA_boundary_examples.csv
  - results/tip_rev_expB_probes_5seed_raw.csv
  - results/tip_rev_expB_probe_variance_seed0.csv
  - results/tip_rev_expB_real_energy.csv
  - results/tip_rev_expC_prop2_assumptions.csv
  - results/tip_rev_expD_loco_split_5seed_raw.csv
  - results/tip_rev_verifications_report.md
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
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser, generate_probe_images
from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    edge_preserving_diffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from lrm_ad.manifold import LocalRiemannianManifold, normalize_sphere
from scripts.run_extra_benchmarks_5seed import (
    StandardExtraDatasetAdapter,
    load_or_extract_extra_test,
)
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    FastExactEvaluator,
    _sync_cuda,
    set_global_seed,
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
from src.subspacead.post_process.scoring import post_process_map
from main import compute_aupro

EXTRA_CACHE_DIR = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_extra_dinov3_vitl16_512"


# ==============================================================================
# Helper: Globally Symmetric Valid-Neighbor-Mask Graph Diffusion (Reviewer 2 #5)
# ==============================================================================
@torch.no_grad()
def edge_preserving_diffusion_valid_mask(
    F_guide: torch.Tensor,
    s0: torch.Tensor,
    w_g: int = 5,
    tau_g: float = 0.1,
    num_steps: int = 3,
    eta: float = 0.5,
) -> torch.Tensor:
    """
    Strictly symmetric graph diffusion (`W_{pq} = W_{qp}` globally, including all
    image borders and corners) using an explicit valid-neighbor mask rather than
    replicate border padding.

    Supports `[h, w, D]` + `[h, w]` or batched `[B, h, w, D]` + `[B, h, w]`.
    """
    single = s0.ndim == 2
    f_b = F_guide.unsqueeze(0) if single else F_guide
    s0_b = s0.unsqueeze(0) if single else s0
    f_b = f_b.to(dtype=torch.float32)
    s0_b = s0_b.to(dtype=torch.float32)

    b, h, w, d = f_b.shape
    if num_steps == 0 or eta == 0.0:
        return s0_b.squeeze(0) if single else s0_b

    pad = w_g // 2
    k_win = w_g * w_g

    f_nchw = f_b.permute(0, 3, 1, 2).contiguous()
    f_bar = f_nchw / (f_nchw.norm(dim=1, keepdim=True) + 1e-8)

    # Zero-pad features and explicit valid-pixel indicator mask
    f_padded = F.pad(f_bar, (pad, pad, pad, pad), mode="constant", value=0.0)
    f_nbr = F.unfold(f_padded, kernel_size=w_g, stride=1).view(b, d, k_win, h * w)
    f_center = f_bar.view(b, d, 1, h * w)

    valid_1 = torch.ones((1, 1, h, w), dtype=torch.float32, device=f_b.device)
    valid_pad = F.pad(valid_1, (pad, pad, pad, pad), mode="constant", value=0.0)
    valid_nbr = F.unfold(valid_pad, kernel_size=w_g, stride=1)  # [1, K, h * w]

    cos_sim = (f_center * f_nbr).sum(dim=1).clamp(-1.0, 1.0)  # [B, K, h * w]
    w_local = torch.exp((cos_sim - 1.0) / float(tau_g)) * valid_nbr
    p_local = w_local / (w_local.sum(dim=1, keepdim=True) + 1e-8)

    s0_flat = s0_b.reshape(b, h * w)
    s_curr = s0_b.unsqueeze(1)
    one_minus_eta = 1.0 - float(eta)
    eta_f = float(eta)

    for _ in range(int(num_steps)):
        s_pad = F.pad(s_curr, (pad, pad, pad, pad), mode="constant", value=0.0)
        s_unf = F.unfold(s_pad, kernel_size=w_g, stride=1)  # [B, K, h * w]
        s_diff = (p_local * s_unf).sum(dim=1)
        s_next = one_minus_eta * s0_flat + eta_f * s_diff
        s_curr = s_next.view(b, 1, h, w)

    out = s_curr.squeeze(1)
    return out.squeeze(0) if single else out


# ==============================================================================
# Helper: Probe Basis Construction & Grassmann Overlap
# ==============================================================================
def grassmann_stats(ba: torch.Tensor, bb: torch.Tensor) -> Dict[str, float]:
    sv = torch.linalg.svdvals(ba.to(dtype=torch.float64).T @ bb.to(dtype=torch.float64)).clamp(0.0, 1.0).cpu().numpy()
    return {
        "mean_cos": float(np.mean(sv)),
        "rms_cos": float(np.sqrt(np.mean(sv ** 2))),
        "top8_mean_cos": float(np.mean(sv[:8])),
        "min_cos": float(np.min(sv)),
        "mean_angle_deg": float(np.degrees(np.arccos(sv)).mean()),
    }


@torch.no_grad()
def build_probe_basis(
    extractor: FeatureExtractor,
    probe_type: str,
    n_probes: int,
    probe_seed: int,
    s_rank: int,
    image_res: int,
    layers: List[int],
    batch_size: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Extract centered SVD positional basis B [D, s] and complement B_perp [D, D-s]
    in float64 for:
      - 'lowfreq_12': our 12 low-frequency probes (9 analytic + 3 smoothed low-amp)
      - 'whitenoise_12': 12 independent RGB white-noise images
      - 'whitenoise_1': 1 RGB white-noise image (INSID3-style)
      - 'analytic_9': purely deterministic 9 analytic fields (zero randomness)
    """
    if probe_type == "lowfreq_12":
        pils = generate_probe_images(image_res, seed=probe_seed, normalize=False, return_pil=True)
    elif probe_type == "analytic_9":
        pils = generate_probe_images(image_res, seed=0, normalize=False, return_pil=True)[:9]
    elif probe_type in ("whitenoise_12", "whitenoise_1"):
        rng = np.random.default_rng(probe_seed)
        pils = []
        for _ in range(n_probes):
            arr = np.clip(0.5 + 0.25 * rng.standard_normal((image_res, image_res, 3)), 0.0, 1.0)
            pils.append(Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB"))
    else:
        raise ValueError(f"Unknown probe_type: {probe_type}")

    chunks = []
    for st in range(0, len(pils), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            pils[st : st + batch_size],
            image_res,
            layers,
            "mean",
            [],
            False,
            False,
            return_saliency=False,
        )
        chunks.append(toks_b.reshape(-1, toks_b.shape[-1]))
    f_all = torch.from_numpy(np.concatenate(chunks, axis=0)).to(dtype=torch.float64)
    f_c = f_all - f_all.mean(dim=0, keepdim=True)
    _, sv, vh = torch.linalg.svd(f_c, full_matrices=False)
    v = vh.T
    b_pos = v[:, :s_rank].contiguous()
    b_perp = v[:, s_rank:].contiguous()
    energy_pct = float((sv[:s_rank] ** 2).sum() / (sv ** 2).sum()) * 100.0
    return b_pos, b_perp, energy_pct


@torch.no_grad()
def score_all_test_s0(
    mf: LocalRiemannianManifold,
    te_proj: torch.Tensor,
    n_clusters: int,
) -> torch.Tensor:
    """Compute initial patch residual maps `[N_test, h, w]` on GPU."""
    n_test = te_proj.shape[0]
    s0_list = []
    for i in range(n_test):
        s0_i = mf.score(
            te_proj[i],
            k_c=n_clusters,
            alpha=0.0,
            beta=0.0,
            sigma_power=0.0,
            dof_norm=False,
        )
        s0_list.append(s0_i)
    return torch.stack(s0_list, dim=0)  # [N_test, h, w]


@torch.no_grad()
def eval_postproc_variant(
    s0_all: torch.Tensor,
    f_guide: Optional[torch.Tensor],
    mode: str,
    image_res: int,
    evaluator: FastExactEvaluator,
    w_g: int = 5,
    tau_g: float = 0.1,
    num_steps: int = 3,
    eta: float = 0.5,
) -> Tuple[Dict[str, float], List[np.ndarray], List[float]]:
    """Apply specified post-processing to `s0_all [N, h, w]` and evaluate."""
    n_test = s0_all.shape[0]
    maps: List[np.ndarray] = []
    scores: List[float] = []

    if mode == "gaussian":
        s0_np = s0_all.detach().cpu().numpy().astype(np.float32)
        for i in range(n_test):
            amap = post_process_map(s0_np[i], image_res, blur=True)
            maps.append(amap)
            scores.append(float(tvar_image_score(amap, rho=1.0)))
    elif mode in ("raw_replicate", "deb_replicate"):
        assert f_guide is not None
        # Chunked batched diffusion on GPU for speed and low peak VRAM
        bs = 32
        for st in range(0, n_test, bs):
            ed = min(n_test, st + bs)
            sd = edge_preserving_diffusion(
                f_guide[st:ed], s0_all[st:ed], w_g=w_g, tau_g=tau_g, num_steps=num_steps, eta=eta
            )
            up = upsample_anomaly_map(sd, target_size=(image_res, image_res))
            sc = tvar_image_score(up, rho=1.0)
            up_np = up.detach().cpu().numpy().astype(np.float32)
            sc_np = sc.detach().cpu().numpy().tolist()
            for j in range(ed - st):
                maps.append(up_np[j])
                scores.append(float(sc_np[j]))
    elif mode in ("raw_valid_mask", "deb_valid_mask"):
        assert f_guide is not None
        bs = 32
        for st in range(0, n_test, bs):
            ed = min(n_test, st + bs)
            sd = edge_preserving_diffusion_valid_mask(
                f_guide[st:ed], s0_all[st:ed], w_g=w_g, tau_g=tau_g, num_steps=num_steps, eta=eta
            )
            up = upsample_anomaly_map(sd, target_size=(image_res, image_res))
            sc = tvar_image_score(up, rho=1.0)
            up_np = up.detach().cpu().numpy().astype(np.float32)
            sc_np = sc.detach().cpu().numpy().tolist()
            for j in range(ed - st):
                maps.append(up_np[j])
                scores.append(float(sc_np[j]))
    else:
        raise ValueError(f"Unknown postproc mode: {mode}")

    met = evaluator.evaluate(maps, scores)
    return met, maps, scores


def save_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# ==============================================================================
# Exp C Helper: Proposition 2 Empirical Assumption Diagnostics
# ==============================================================================
@torch.no_grad()
def compute_prop2_diagnostics(
    tr_raw: torch.Tensor,
    b_pos: torch.Tensor,
    b_perp: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Dict[str, float]:
    """
    Quantify Proposition 2 assumptions directly on real cached normal features `tr_raw [N, D]`:
      1. Mean vector alignment with B: ||B^T mu_real||^2 / ||mu_real||^2
      2. Raw M=12 vs. Debiased M=12 vs. Spatial-Grid 3x4 (M=12) partitions:
         - Within-cluster positional variance ratio: SS_pos_within / SS_pos_total
         - Intra-cluster positional energy share: SS_pos_within / SS_total_within
         - Euclidean dominance: J_pos(P_sem) - J_pos(P_raw) vs J_sem(P_raw) - J_sem(P_sem)
         - Spherical dominance: O_sph(P_raw) vs O_sph(P_sem), and B(P_raw)-B(P_sem) vs A(P_sem)
      3. Ambient OAS PCA basis alignment with col(B):
         ||B^T C||_F^2 / s for Global (M=1) vs. Raw Local (M=12) (mean across m).
    """
    x64 = tr_raw.to(device=device, dtype=torch.float64)
    n_tot, D = x64.shape
    bp = b_pos.to(device=device, dtype=torch.float64)       # [D, s]
    bpe = b_perp.to(device=device, dtype=torch.float64)     # [D, d]
    s_rank = bp.shape[1]

    # Exact orthogonal decomposition
    x_pos_coeff = x64 @ bp                 # [N, s]
    x_sem_coeff = x64 @ bpe                # [N, d]

    # 1. Real mean orthogonality check
    mu_real = x64.mean(dim=0)
    mu_pos_energy_frac = float(((mu_real @ bp) ** 2).sum().item() / max(float((mu_real ** 2).sum().item()), 1e-12))

    # Centered global variances
    x_pos_c = x_pos_coeff - x_pos_coeff.mean(dim=0, keepdim=True)
    x_sem_c = x_sem_coeff - x_sem_coeff.mean(dim=0, keepdim=True)
    ss_pos_tot = float((x_pos_c ** 2).sum().item())
    ss_sem_tot = float((x_sem_c ** 2).sum().item())
    ss_all_tot = ss_pos_tot + ss_sem_tot

    # Fit ambient global M=1, ambient raw local M=12, and debiased local M=12
    mf_raw_m1 = LocalRiemannianManifold(
        n_clusters=1, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=seed, device=device
    ).fit(tr_raw)
    mf_raw_m12 = LocalRiemannianManifold(
        n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=seed, device=device
    ).fit(tr_raw)
    tr_deb = (tr_raw @ bpe.to(dtype=torch.float32)).contiguous()
    mf_deb_m12 = LocalRiemannianManifold(
        n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=seed, device=device
    ).fit(tr_deb)

    # Spatial 3x4 grid partition (assuming each image has 32x32=1024 patches)
    n_imgs = n_tot // 1024
    if n_imgs * 1024 == n_tot:
        gy = np.repeat(np.arange(32), 32)
        gx = np.tile(np.arange(32), 32)
        # 3 rows (0..10, 11..20, 21..31) x 4 cols (0..7, 8..15, 16..23, 24..31)
        ry = np.minimum(gy * 3 // 32, 2)
        cx = np.minimum(gx * 4 // 32, 3)
        grid_1img = (ry * 4 + cx).astype(np.int64)
        lab_grid = torch.from_numpy(np.tile(grid_1img, n_imgs)).to(device=device)
    else:
        lab_grid = mf_raw_m12.labels_

    # Unit-normalized vectors for spherical objective decomposition
    x_bar = x64 / x64.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    xb_pos = x_bar @ bp   # [N, s]
    xb_sem = x_bar @ bpe  # [N, d]

    def _part_stats(labels: torch.Tensor) -> Dict[str, float]:
        ss_p = 0.0
        ss_s = 0.0
        o_sph = 0.0
        a_sem = 0.0
        b_pos_sum = 0.0
        u_labs = torch.unique(labels)
        for m in u_labs:
            mask = labels == m
            if not bool(mask.any().item()):
                continue
            xp_m = x_pos_coeff[mask]
            xs_m = x_sem_coeff[mask]
            ss_p += float(((xp_m - xp_m.mean(dim=0, keepdim=True)) ** 2).sum().item())
            ss_s += float(((xs_m - xs_m.mean(dim=0, keepdim=True)) ** 2).sum().item())

            sp_v = xb_pos[mask].sum(dim=0)
            ss_v = xb_sem[mask].sum(dim=0)
            np_norm = float(sp_v.norm().item())
            ns_norm = float(ss_v.norm().item())
            b_pos_sum += np_norm
            a_sem += ns_norm
            o_sph += float(np.sqrt(np_norm * np_norm + ns_norm * ns_norm))
        return {
            "j_pos": ss_p,
            "j_sem": ss_s,
            "pos_within_ratio": ss_p / max(ss_pos_tot, 1e-12),
            "pos_energy_share_in_within": ss_p / max(ss_p + ss_s, 1e-12),
            "o_sph": o_sph,
            "a_sem": a_sem,
            "b_pos": b_pos_sum,
        }

    st_raw = _part_stats(mf_raw_m12.labels_)
    st_sem = _part_stats(mf_deb_m12.labels_)
    st_grd = _part_stats(lab_grid)

    # Subspace alignment ||B^T C_m||_F^2 / s (fraction of positional subspace absorbed into C_m)
    c_glob = mf_raw_m1.clusters_[0].C.to(device=device, dtype=torch.float64)
    align_m1 = float(((bp.T @ c_glob) ** 2).sum().item() / float(s_rank))
    align_m12_list = []
    for cl in mf_raw_m12.clusters_:
        cm = cl.C.to(device=device, dtype=torch.float64)
        align_m12_list.append(float(((bp.T @ cm) ** 2).sum().item() / float(s_rank)))
    align_m12_mean = float(np.mean(align_m12_list))
    align_m12_max = float(np.max(align_m12_list))

    # Top-8 dominant positional directions alignment
    bp8 = bp[:, :8]
    align8_m1 = float(((bp8.T @ c_glob) ** 2).sum().item() / 8.0)
    align8_m12 = float(np.mean([((bp8.T @ cl.C.to(device=device, dtype=torch.float64)) ** 2).sum().item() / 8.0 for cl in mf_raw_m12.clusters_]))

    return {
        "mu_pos_energy_frac": mu_pos_energy_frac,
        "global_pos_var_frac": ss_pos_tot / max(ss_all_tot, 1e-12),
        "raw_m12_pos_within_ratio": st_raw["pos_within_ratio"],
        "deb_m12_pos_within_ratio": st_sem["pos_within_ratio"],
        "grid_m12_pos_within_ratio": st_grd["pos_within_ratio"],
        "raw_m12_pos_share_within": st_raw["pos_energy_share_in_within"],
        "deb_m12_pos_share_within": st_sem["pos_energy_share_in_within"],
        "euc_pos_gain_raw_vs_sem": (st_sem["j_pos"] - st_raw["j_pos"]) / max(ss_all_tot, 1e-12),
        "euc_sem_loss_raw_vs_sem": (st_raw["j_sem"] - st_sem["j_sem"]) / max(ss_all_tot, 1e-12),
        "euc_raw_beats_sem": float((st_sem["j_pos"] - st_raw["j_pos"]) > (st_raw["j_sem"] - st_sem["j_sem"])),
        "sph_o_raw": st_raw["o_sph"] / n_tot,
        "sph_o_sem": st_sem["o_sph"] / n_tot,
        "sph_raw_beats_sem": float(st_raw["o_sph"] > st_sem["o_sph"]),
        "sph_suff_cond_Bdiff_gt_A": float((st_raw["b_pos"] - st_sem["b_pos"]) > st_sem["a_sem"]),
        "sph_Bdiff_norm": (st_raw["b_pos"] - st_sem["b_pos"]) / n_tot,
        "sph_Asem_norm": st_sem["a_sem"] / n_tot,
        "subspace_B32_absorb_M1": align_m1,
        "subspace_B32_absorb_M12_mean": align_m12_mean,
        "subspace_B32_absorb_M12_max": align_m12_max,
        "subspace_B8_absorb_M1": align8_m1,
        "subspace_B8_absorb_M12_mean": align8_m12,
    }


# ==============================================================================
# Exp B3 Helper: Real Normal Test Image Energy & Coordinate R^2_pos
# ==============================================================================
@torch.no_grad()
def compute_real_normal_energy_and_r2(
    te_raw_normal: torch.Tensor,  # [N_norm, 32, 32, D]
    b_pos: torch.Tensor,          # [D, s]
    b_perp: torch.Tensor,         # [D, d]
    device: torch.device,
) -> Dict[str, float]:
    """Measure projected energy, within-image spatial variance, mean alignment, and linear R^2_pos."""
    n_norm, h, w, D = te_raw_normal.shape
    bp = b_pos.to(device=device, dtype=torch.float64)
    bpe = b_perp.to(device=device, dtype=torch.float64)
    x = te_raw_normal.to(device=device, dtype=torch.float64)  # [N_norm, h, w, D]
    x_flat = x.reshape(-1, D)

    # 1. Uncentered energy fraction in col(B)
    e_pos = float(((x_flat @ bp) ** 2).sum().item())
    e_tot = float((x_flat ** 2).sum().item())
    uncentered_energy_frac = e_pos / max(e_tot, 1e-12)

    # 2. Global centered variance fraction in col(B)
    mu = x_flat.mean(dim=0, keepdim=True)
    xc = x_flat - mu
    v_pos = float(((xc @ bp) ** 2).sum().item())
    v_tot = float((xc ** 2).sum().item())
    centered_var_frac = v_pos / max(v_tot, 1e-12)

    # 3. Mean-vector energy fraction in col(B)
    mu_pos_frac = float(((mu @ bp) ** 2).sum().item() / max(float((mu ** 2).sum().item()), 1e-12))

    # 4. Pure spatial variance (average feature per spatial coordinate across normal images)
    x_mean_grid = x.mean(dim=0).reshape(h * w, D)  # [1024, D]
    x_mg_c = x_mean_grid - x_mean_grid.mean(dim=0, keepdim=True)
    sp_v_pos = float(((x_mg_c @ bp) ** 2).sum().item())
    sp_v_tot = float((x_mg_c ** 2).sum().item())
    spatial_mean_grid_var_frac = sp_v_pos / max(sp_v_tot, 1e-12)

    # 5. Linear coordinate predictability R^2_pos on real normal images (train/test split across images or patches)
    # Use up to 10 normal images; 5-fold / 50-50 split over spatial patches across all sampled normal images
    n_use = min(n_norm, 10)
    x_sub = x[:n_use].reshape(n_use * h * w, D)
    gy, gx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    coords = np.stack([gx.ravel(), gy.ravel()], axis=1)
    coords_all = np.tile(coords, (n_use, 1))  # [n_use*1024, 2]

    rng = np.random.default_rng(0)
    perm = rng.permutation(coords_all.shape[0])
    # Subsample up to 4096 patches for fast exact Ridge R^2
    m_sub = min(4096, len(perm))
    perm = perm[:m_sub]
    tr_idx, te_idx = perm[: m_sub // 2], perm[m_sub // 2 :]

    def _ridge_r2(feat_np: np.ndarray) -> float:
        reg = Ridge(alpha=10.0).fit(feat_np[tr_idx], coords_all[tr_idx])
        pred = reg.predict(feat_np[te_idx])
        ss_res = np.sum((coords_all[te_idx] - pred) ** 2)
        ss_tot = np.sum((coords_all[te_idx] - coords_all[te_idx].mean(axis=0, keepdims=True)) ** 2)
        return float(1.0 - ss_res / max(ss_tot, 1e-12))

    f_raw_np = x_sub.to(dtype=torch.float32).cpu().numpy()
    f_pos_np = (x_sub @ bp).to(dtype=torch.float32).cpu().numpy()
    f_deb_np = (x_sub @ bpe).to(dtype=torch.float32).cpu().numpy()

    return {
        "uncentered_B_energy_frac": uncentered_energy_frac,
        "centered_B_var_frac": centered_var_frac,
        "mu_B_energy_frac": mu_pos_frac,
        "spatial_grid_B_var_frac": spatial_mean_grid_var_frac,
        "r2_pos_raw": _ridge_r2(f_raw_np),
        "r2_pos_B_only": _ridge_r2(f_pos_np),
        "r2_pos_B_perp": _ridge_r2(f_deb_np),
    }


# ==============================================================================
# Exp D: MVTec-LOCO Structural vs. Logical Split Evaluation
# ==============================================================================
def eval_subset_metrics(
    maps: List[np.ndarray],
    img_scores: List[float],
    img_labels: List[int],
    gt_masks: List[np.ndarray],
    indices: List[int],
    device: torch.device,
) -> Dict[str, float]:
    sub_maps = [maps[i] for i in indices]
    sub_scores = [img_scores[i] for i in indices]
    sub_labels = [img_labels[i] for i in indices]
    sub_masks = [gt_masks[i] for i in indices]
    ev = FastExactEvaluator(sub_labels, sub_masks, device)
    return ev.evaluate(sub_maps, sub_scores)


@torch.no_grad()
def run_exp_d_loco_split(
    extractor: FeatureExtractor,
    deb_s32: OrthogonalPositionDebiaser,
    diffuser: EdgePreservingGraphDiffusion,
    loco_root: Path,
    shots: List[int],
    seeds: List[int],
    image_res: int,
    layers: List[int],
    aug_count: int,
    batch_size: int,
    device: torch.device,
    out_csv: Path,
) -> pd.DataFrame:
    print("\n" + "=" * 88)
    print(">>> EXP D: MVTec-LOCO Structural vs. Logical Split Evaluation (5 Cats x 1/2/4-Shot x 5 Seeds)")
    print("=" * 88)
    t0 = time.perf_counter()
    cats = sorted([d.name for d in loco_root.iterdir() if d.is_dir() and not d.name.startswith(".")])
    rows: List[Dict[str, Any]] = []

    for idx_c, cat in enumerate(cats, 1):
        adapter = StandardExtraDatasetAdapter("mvtec_loco", loco_root, cat)
        test_items = adapter.get_test_items()
        te_data = load_or_extract_extra_test(
            extractor, adapter, image_res, layers, batch_size, device, EXTRA_CACHE_DIR
        )
        # Strict alignment verification between adapter items and cached labels
        assert len(test_items) == len(te_data["img_labels"]), f"Count mismatch on {cat}"
        for it, lbl in zip(test_items, te_data["img_labels"]):
            assert it[1] == lbl, f"Label mismatch on {cat}: {it[0]}"

        good_idx, struct_idx, logic_idx = [], [], []
        for idx_i, (img_p, lbl, _) in enumerate(test_items):
            d_name = Path(img_p).parent.name.lower()
            if d_name == "good":
                good_idx.append(idx_i)
            elif "structural" in d_name:
                struct_idx.append(idx_i)
            elif "logical" in d_name:
                logic_idx.append(idx_i)
            else:
                raise ValueError(f"Unexpected LOCO test folder: {d_name}")

        idx_all = list(range(len(test_items)))
        idx_struct = good_idx + struct_idx
        idx_logic = good_idx + logic_idx
        print(
            f"  [{idx_c}/{len(cats)}] {cat}: good={len(good_idx)}, structural={len(struct_idx)}, logical={len(logic_idx)}"
        )

        all_train_paths = adapter.get_train_paths()
        for k_shot in shots:
            for sd in seeds:
                tr_np, _ = extract_train_kshot(
                    extractor, all_train_paths, cat, k_shot, sd, image_res, layers, aug_count, batch_size
                )
                m0, sc0, _, _, _ = run_subspace_ad(tr_np, te_data["test_raw_np"], image_res)
                m1, sc1, _, _, _ = run_ours_lrm_ad(
                    tr_np, te_data["test_raw_t"], deb_s32, diffuser, 12, 0.95, 192, sd, image_res, device
                )

                for meth_name, maps, scs in (("SubspaceAD", m0, sc0), ("DPLM-AD", m1, sc1)):
                    for sub_name, sub_idx in (("All", idx_all), ("Structural", idx_struct), ("Logical", idx_logic)):
                        met = eval_subset_metrics(
                            maps, scs, te_data["img_labels"], te_data["gt_masks"], sub_idx, device
                        )
                        rows.append(
                            {
                                "category": cat,
                                "k_shot": k_shot,
                                "seed": sd,
                                "method": meth_name,
                                "anomaly_subset": sub_name,
                                **met,
                            }
                        )

    df = pd.DataFrame(rows)
    save_df(df, out_csv)
    print(f"[Exp D Done] Finished in {(time.perf_counter() - t0):.1f}s -> {out_csv}")
    return df


# ==============================================================================
# Exp E: Leave-One-Dataset-Out (LODO) Phase Diagram Validation
# ==============================================================================
def run_exp_e_lodo(phase_csv: Path) -> Dict[str, Any]:
    df = pd.read_csv(phase_csv)
    datasets = sorted(df["dataset"].unique())
    lodo_rows = []
    oof_selected_gain = []
    oof_always_local = []
    oof_pred_pos = []
    oof_true_pos = []

    for hold_ds in datasets:
        tr = df[df["dataset"] != hold_ds]
        te = df[df["dataset"] == hold_ds]
        # Grid search D_crit on training datasets (keeping kappa_crit=0.25 or optimizing both)
        cands = np.linspace(0.20, 0.38, 37)
        best_d, best_gain = 0.28, -1e9
        for dc in cands:
            sel_tr = (tr["d_cent"] >= dc) & (tr["kappa_med"] >= 0.25)
            g = float(np.where(sel_tr, tr["delta_loc_Comp"], 0.0).mean())
            if g > best_gain:
                best_gain = g
                best_d = float(dc)

        sel_te = (te["d_cent"] >= best_d) & (te["kappa_med"] >= 0.25)
        g_rule = np.where(sel_te, te["delta_loc_Comp"].values, 0.0)
        g_loc = te["delta_loc_Comp"].values
        acc_rule = float((sel_te.values == (g_loc > 0)).mean())
        acc_loc = float((g_loc > 0).mean())

        lodo_rows.append(
            {
                "held_out_dataset": hold_ds,
                "n_cats": len(te),
                "train_opt_D_crit": best_d,
                "oof_rule_mean_comp_gain": float(g_rule.mean()),
                "oof_always_local_mean_comp_gain": float(g_loc.mean()),
                "oof_rule_sign_acc": acc_rule,
                "oof_always_local_sign_acc": acc_loc,
                "oof_n_switched_to_global": int((~sel_te).sum()),
            }
        )
        oof_selected_gain.extend(g_rule.tolist())
        oof_always_local.extend(g_loc.tolist())
        oof_pred_pos.extend(sel_te.values.tolist())
        oof_true_pos.extend((g_loc > 0).tolist())

    return {
        "per_fold": lodo_rows,
        "oof_rule_mean_comp_gain": float(np.mean(oof_selected_gain)),
        "oof_always_local_mean_comp_gain": float(np.mean(oof_always_local)),
        "oof_rule_sign_hits": int(np.sum(np.array(oof_pred_pos) == np.array(oof_true_pos))),
        "oof_always_local_sign_hits": int(np.sum(oof_true_pos)),
        "n_total": len(oof_true_pos),
    }


# ==============================================================================
# Statistical Summary Helpers
# ==============================================================================
def paired_stats_summary(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    tcrit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    _, p_t = stats.ttest_1samp(diff, 0.0) if (n > 1 and sd > 1e-12) else (0.0, 1.0)
    try:
        _, p_w = stats.wilcoxon(diff) if np.any(np.abs(diff) > 1e-12) else (0.0, 1.0)
    except Exception:
        p_w = 1.0
    return {
        "mean": mean,
        "std": sd,
        "ci_lo": mean - tcrit * se,
        "ci_hi": mean + tcrit * se,
        "p_t": float(p_t),
        "p_w": float(p_w),
        "wins": int((diff > 0).sum()),
        "n": n,
    }


# ==============================================================================
# Main Driver
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE TIP Reviewer Verification Experiments (Exps A-E).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--loco_root", type=str, default="datasets/mvtec-loco")
    args = parser.parse_args()

    t_global = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    print(f"[Reviewer Verifications] Device={device}, Backbone={args.backbone}@{args.image_res}, Layers={layers}")

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )

    # Canonical cached Ours-LowFreq (s=32, probe_seed=0)
    deb_s32 = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")
    b_pos_canon = deb_s32.B.to(dtype=torch.float64, device="cpu")
    b_perp_canon = deb_s32.B_perp.to(dtype=torch.float64, device="cpu")
    D = int(b_pos_canon.shape[0])

    # Build probe bases for Exp B:
    #   - LowFreq-12 for pseed in 0..4 (pseed=0 equals canonical deb_s32)
    #   - WhiteNoise-12 for pseed in 0..4 (equal 12-probe budget!)
    #   - WhiteNoise-1  for pseed in 0..4 (INSID3 1-probe baseline across 5 draws!)
    #   - Analytic-9    (zero randomness, 9 purely analytic probes)
    #   - Rand-Proj     (s=32 Haar random, for real-image energy baseline)
    print("\n>>> Building probe bases for Exp B (LowFreq-12, WhiteNoise-12, WhiteNoise-1 across 5 probe seeds)...")
    probe_bases: Dict[Tuple[str, int], Tuple[torch.Tensor, torch.Tensor, float]] = {}
    probe_bases[("LowFreq-12", 0)] = (
        b_pos_canon,
        b_perp_canon,
        float((deb_s32.singular_values[:32] ** 2).sum() / (deb_s32.singular_values ** 2).sum()) * 100.0,
    )
    for ps in range(5):
        if ps > 0:
            probe_bases[("LowFreq-12", ps)] = build_probe_basis(
                extractor, "lowfreq_12", 12, ps, 32, args.image_res, layers
            )
        probe_bases[("WhiteNoise-12", ps)] = build_probe_basis(
            extractor, "whitenoise_12", 12, ps, 32, args.image_res, layers
        )
        probe_bases[("WhiteNoise-1", ps)] = build_probe_basis(
            extractor, "whitenoise_1", 1, ps, 32, args.image_res, layers
        )
    probe_bases[("Analytic-9", 0)] = build_probe_basis(
        extractor, "analytic_9", 9, 0, 32, args.image_res, layers
    )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)
    q_rand, _ = torch.linalg.qr(torch.randn((D, D), generator=gen, dtype=torch.float64))
    b_pos_rand, b_perp_rand = q_rand[:, :32], q_rand[:, 32:]

    # Grassmann stability statistics
    grassmann_summary: Dict[str, Any] = {}
    for pname in ("LowFreq-12", "WhiteNoise-12", "WhiteNoise-1"):
        pw_mean, pw_top8 = [], []
        for i in range(5):
            for j in range(i + 1, 5):
                g = grassmann_stats(probe_bases[(pname, i)][0], probe_bases[(pname, j)][0])
                pw_mean.append(g["mean_cos"])
                pw_top8.append(g["top8_mean_cos"])
        grassmann_summary[f"{pname}_internal_mean_cos"] = float(np.mean(pw_mean))
        grassmann_summary[f"{pname}_internal_top8_cos"] = float(np.mean(pw_top8))
        grassmann_summary[f"{pname}_probe_s32_energy"] = float(np.mean([probe_bases[(pname, k)][2] for k in range(5)]))

    cross_lf_wn12 = [
        grassmann_stats(probe_bases[("LowFreq-12", 0)][0], probe_bases[("WhiteNoise-12", k)][0])
        for k in range(5)
    ]
    cross_lf_wn1 = [
        grassmann_stats(probe_bases[("LowFreq-12", 0)][0], probe_bases[("WhiteNoise-1", k)][0])
        for k in range(5)
    ]
    cross_lf_an9 = grassmann_stats(probe_bases[("LowFreq-12", 0)][0], probe_bases[("Analytic-9", 0)][0])
    grassmann_summary["LowFreq12_vs_WhiteNoise12_mean_cos"] = float(np.mean([x["mean_cos"] for x in cross_lf_wn12]))
    grassmann_summary["LowFreq12_vs_WhiteNoise12_top8_cos"] = float(np.mean([x["top8_mean_cos"] for x in cross_lf_wn12]))
    grassmann_summary["LowFreq12_vs_WhiteNoise1_mean_cos"] = float(np.mean([x["mean_cos"] for x in cross_lf_wn1]))
    grassmann_summary["LowFreq12_vs_WhiteNoise1_top8_cos"] = float(np.mean([x["top8_mean_cos"] for x in cross_lf_wn1]))
    grassmann_summary["LowFreq12_vs_Analytic9_mean_cos"] = cross_lf_an9["mean_cos"]
    grassmann_summary["LowFreq12_vs_Analytic9_top8_cos"] = cross_lf_an9["top8_mean_cos"]
    print("[Grassmann Stability Summary]")
    for k, v in grassmann_summary.items():
        print(f"  {k}: {v:.4f}")

    # ==========================================================================
    # Unified Loop over All 27 MVTec-AD + VisA Categories for Exps A, B, C
    # ==========================================================================
    print("\n" + "=" * 88)
    print(">>> EXPS A, B, C: Unified 27-Category Cached-Feature Verification Loop")
    print("=" * 88)

    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    expA_rows: List[Dict[str, Any]] = []
    expA_boundary_rows: List[Dict[str, Any]] = []
    expB_5seed_rows: List[Dict[str, Any]] = []
    expB_pvar_rows: List[Dict[str, Any]] = []
    expB_energy_rows: List[Dict[str, Any]] = []
    expC_rows: List[Dict[str, Any]] = []

    b_perp_canon_gpu = b_perp_canon.to(device=device, dtype=torch.float32)

    cat_list = []
    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
        for cat in cats:
            cat_list.append((ds_name, ds_root, cat))

    t_abc = time.perf_counter()
    for idx_c, (ds_name, ds_root, cat) in enumerate(cat_list, 1):
        t_cat = time.perf_counter()
        handler = get_dataset_handler(ds_name, ds_root, cat)
        te_data = load_or_extract_test_features(
            extractor, ds_name, ds_root, cat, args.image_res, layers, args.extract_batch_size, device,
            cache_dir=DEFAULT_TEST_CACHE_DIR,
        )
        evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
        te_raw = te_data["test_raw_t"].to(device=device, dtype=torch.float32)  # [N_test, 32, 32, 1024]
        te_deb_canon = te_raw @ b_perp_canon_gpu                               # [N_test, 32, 32, 992]

        # --- Exp B3: Real normal test image energy & R^2_pos (once per category) ---
        norm_idx = [i for i, lbl in enumerate(te_data["img_labels"]) if lbl == 0]
        te_norm = te_raw[norm_idx]
        for pname, (bp_i, bpe_i) in (
            ("LowFreq-12", (b_pos_canon, b_perp_canon)),
            ("WhiteNoise-12", (probe_bases[("WhiteNoise-12", 0)][0], probe_bases[("WhiteNoise-12", 0)][1])),
            ("WhiteNoise-1", (probe_bases[("WhiteNoise-1", 0)][0], probe_bases[("WhiteNoise-1", 0)][1])),
            ("Rand-Proj", (b_pos_rand, b_perp_rand)),
        ):
            er = compute_real_normal_energy_and_r2(te_norm, bp_i, bpe_i, device)
            expB_energy_rows.append({"dataset": ds_name, "category": cat, "probe": pname, **er})

        # --- Loop over 5 data seeds ---
        for sd in args.seeds:
            tr_np, _ = extract_train_kshot(
                extractor, handler.get_train_paths(), cat, 1, sd, args.image_res, layers, args.aug_count, args.extract_batch_size
            )
            tr_raw = torch.from_numpy(tr_np).to(device=device, dtype=torch.float32)
            tr_deb_canon = tr_raw @ b_perp_canon_gpu

            # --- Exp C: Proposition 2 empirical assumptions (seed=0) ---
            if sd == 0:
                p2 = compute_prop2_diagnostics(tr_raw, b_pos_canon, b_perp_canon, seed=0, device=device)
                expC_rows.append({"dataset": ds_name, "category": cat, **p2})

            # --- Exp A: Strictly Paired Diffusion Feature & Valid-Mask Ablation on IDENTICAL s0 ---
            mf_canon = LocalRiemannianManifold(
                n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=sd, device=device
            ).fit(tr_deb_canon)
            s0_all = score_all_test_s0(mf_canon, te_deb_canon, n_clusters=12)  # [N_test, 32, 32]

            maps_store: Dict[str, List[np.ndarray]] = {}
            for mode_name, f_g in (
                ("gaussian", None),
                ("raw_replicate", te_raw),
                ("deb_replicate", te_deb_canon),
                ("raw_valid_mask", te_raw),
                ("deb_valid_mask", te_deb_canon),
            ):
                met, maps_m, _ = eval_postproc_variant(s0_all, f_g, mode_name, args.image_res, evaluator)
                expA_rows.append(
                    {
                        "dataset": ds_name,
                        "category": cat,
                        "seed": sd,
                        "postproc": mode_name,
                        **met,
                    }
                )
                if sd == 0 and mode_name in ("raw_replicate", "deb_replicate", "gaussian"):
                    maps_store[mode_name] = maps_m

            # On seed=0, find the defect image with largest |PRO(raw) - PRO(deb)| for boundary case study
            if sd == 0:
                test_paths = handler.get_test_paths()
                gt_masks = te_data["gt_masks"]
                img_labels = te_data["img_labels"]
                best_pos_row = None
                best_pos_delta = -1e9
                for img_i in range(len(img_labels)):
                    if img_labels[img_i] != 1:
                        continue
                    gt_i = gt_masks[img_i]
                    if gt_i.mean() < 1e-4 or gt_i.mean() > 0.25:
                        continue
                    pro_raw = float(compute_aupro([maps_store["raw_replicate"][img_i]], [gt_i], fpr_limit=0.3, num_thresholds=100))
                    pro_deb = float(compute_aupro([maps_store["deb_replicate"][img_i]], [gt_i], fpr_limit=0.3, num_thresholds=100))
                    pro_gau = float(compute_aupro([maps_store["gaussian"][img_i]], [gt_i], fpr_limit=0.3, num_thresholds=100))
                    if np.isnan(pro_raw) or np.isnan(pro_deb):
                        continue
                    delta = pro_raw - pro_deb
                    if delta > best_pos_delta:
                        best_pos_delta = delta
                        best_pos_row = {
                            "dataset": ds_name,
                            "category": cat,
                            "test_idx": img_i,
                            "file": str(Path(test_paths[img_i]).relative_to(ds_root)),
                            "defect_area_frac": float(gt_i.mean()),
                            "pro_gaussian": pro_gau,
                            "pro_deb_graph": pro_deb,
                            "pro_raw_graph": pro_raw,
                            "delta_raw_minus_deb": delta,
                            "delta_raw_minus_gau": pro_raw - pro_gau,
                        }
                if best_pos_row is not None:
                    expA_boundary_rows.append(best_pos_row)

            # --- Exp B1: Equal-Budget 5-Data-Seed Probe Comparison (LowFreq-12 vs WhiteNoise-12 vs WhiteNoise-1 vs Analytic-9) ---
            # Pair data_seed `sd` with probe_seed `sd` (for randomized probes) so 5-seed CI captures BOTH data & probe draw variance,
            # AND also evaluate `LowFreq-12` (pseed=sd), `WhiteNoise-12` (pseed=sd), `WhiteNoise-1` (pseed=sd), and `Analytic-9` (pseed=0).
            # Evaluate M in {1, 12} with Gaussian (exact matched 2x2 synergy) AND M=12 with Raw-Graph Diffusion.
            for pname, ps_use in (
                ("LowFreq-12", sd),
                ("WhiteNoise-12", sd),
                ("WhiteNoise-1", sd),
                ("Analytic-9", 0),
            ):
                _, bpe_cpu, _ = probe_bases[(pname, ps_use)]
                bpe_gpu = bpe_cpu.to(device=device, dtype=torch.float32)
                tr_p = tr_raw @ bpe_gpu
                te_p = te_raw @ bpe_gpu
                for m_cl in (1, 12):
                    mf_b = LocalRiemannianManifold(
                        n_clusters=m_cl, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=sd, device=device
                    ).fit(tr_p)
                    s0_b = score_all_test_s0(mf_b, te_p, n_clusters=m_cl)
                    met_g, _, _ = eval_postproc_variant(s0_b, None, "gaussian", args.image_res, evaluator)
                    expB_5seed_rows.append(
                        {
                            "dataset": ds_name,
                            "category": cat,
                            "data_seed": sd,
                            "probe_seed": ps_use,
                            "probe": pname,
                            "num_clusters": m_cl,
                            "postproc": "gaussian",
                            **met_g,
                        }
                    )
                    if m_cl == 12:
                        met_d, _, _ = eval_postproc_variant(s0_b, te_raw, "raw_replicate", args.image_res, evaluator)
                        expB_5seed_rows.append(
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "data_seed": sd,
                                "probe_seed": ps_use,
                                "probe": pname,
                                "num_clusters": m_cl,
                                "postproc": "raw_diffusion",
                                **met_d,
                            }
                        )

            # --- Exp B2: Pure Probe-Basis Variance at Fixed data_seed=0 (5 probe seeds x 3 probe types, M=12 Gaussian & Raw-Diff) ---
            if sd == 0:
                for pname in ("LowFreq-12", "WhiteNoise-12", "WhiteNoise-1"):
                    for ps in range(5):
                        _, bpe_cpu, _ = probe_bases[(pname, ps)]
                        bpe_gpu = bpe_cpu.to(device=device, dtype=torch.float32)
                        tr_p = tr_raw @ bpe_gpu
                        te_p = te_raw @ bpe_gpu
                        mf_pv = LocalRiemannianManifold(
                            n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=0, device=device
                        ).fit(tr_p)
                        s0_pv = score_all_test_s0(mf_pv, te_p, n_clusters=12)
                        met_g, _, _ = eval_postproc_variant(s0_pv, None, "gaussian", args.image_res, evaluator)
                        met_d, _, _ = eval_postproc_variant(s0_pv, te_raw, "raw_replicate", args.image_res, evaluator)
                        expB_pvar_rows.append(
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "probe": pname,
                                "probe_seed": ps,
                                "postproc": "gaussian",
                                **met_g,
                            }
                        )
                        expB_pvar_rows.append(
                            {
                                "dataset": ds_name,
                                "category": cat,
                                "probe": pname,
                                "probe_seed": ps,
                                "postproc": "raw_diffusion",
                                **met_d,
                            }
                        )

        print(f"  [{idx_c:2d}/27] {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")

    print(f"[Exps A, B, C Done] Finished in {(time.perf_counter() - t_abc) / 60.0:.2f} min.")

    res_dir = REPO_ROOT / "results"
    df_A = pd.DataFrame(expA_rows)
    df_A_bnd = pd.DataFrame(expA_boundary_rows)
    df_B5 = pd.DataFrame(expB_5seed_rows)
    df_Bpvar = pd.DataFrame(expB_pvar_rows)
    df_Bener = pd.DataFrame(expB_energy_rows)
    df_C = pd.DataFrame(expC_rows)

    save_df(df_A, res_dir / "tip_rev_expA_diffusion_raw.csv")
    save_df(df_A_bnd, res_dir / "tip_rev_expA_boundary_examples.csv")
    save_df(df_B5, res_dir / "tip_rev_expB_probes_5seed_raw.csv")
    save_df(df_Bpvar, res_dir / "tip_rev_expB_probe_variance_seed0.csv")
    save_df(df_Bener, res_dir / "tip_rev_expB_real_energy.csv")
    save_df(df_C, res_dir / "tip_rev_expC_prop2_assumptions.csv")

    # ==========================================================================
    # Exp D: MVTec-LOCO Structural vs. Logical Split
    # ==========================================================================
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    df_D = run_exp_d_loco_split(
        extractor=extractor,
        deb_s32=deb_s32,
        diffuser=diffuser,
        loco_root=REPO_ROOT / args.loco_root,
        shots=[1, 2, 4],
        seeds=args.seeds,
        image_res=args.image_res,
        layers=layers,
        aug_count=args.aug_count,
        batch_size=args.extract_batch_size,
        device=device,
        out_csv=res_dir / "tip_rev_expD_loco_split_5seed_raw.csv",
    )

    # ==========================================================================
    # Exp E: Leave-One-Dataset-Out Phase Diagram Validation
    # ==========================================================================
    lodo_res = run_exp_e_lodo(res_dir / "tip_mod3_phase_diagram_36cats.csv")

    # ==========================================================================
    # Write Comprehensive Markdown Report
    # ==========================================================================
    lines: List[str] = []
    lines.append("# IEEE TIP 审稿人核心核查实验总报告（Exps A–E）")
    lines.append("")
    lines.append(f"*(运行环境：`dinov3_vitl16@512`, `layers=[13..19]`, 总耗时 `{(time.perf_counter()-t_global)/60.0:.2f}` 分钟)*")
    lines.append("")

    # --- Report Exp A ---
    lines.append("## Exp A：同残差图 `Raw-Graph` vs. `Debiased-Graph` 与严格对称 `Valid-Mask` 边界消融（27 类 × 5 Seeds）")
    lines.append("")
    lines.append("| Post-Processing Variant | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | **Composite (%)** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    order_a = ["gaussian", "deb_replicate", "raw_replicate", "deb_valid_mask", "raw_valid_mask"]
    for m in order_a:
        sub = df_A[df_A["postproc"] == m]
        sm = sub.groupby("seed")[["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite"]].mean() * 100.0
        lines.append(
            f"| `{m}` | {sm['I-AUROC'].mean():.2f} ± {sm['I-AUROC'].std(ddof=1):.2f} "
            f"| {sm['I-AUPR'].mean():.2f} ± {sm['I-AUPR'].std(ddof=1):.2f} "
            f"| {sm['P-AUROC'].mean():.2f} ± {sm['P-AUROC'].std(ddof=1):.2f} "
            f"| {sm['PRO'].mean():.2f} ± {sm['PRO'].std(ddof=1):.2f} "
            f"| **{sm['Composite'].mean():.2f} ± {sm['Composite'].std(ddof=1):.2f}** |"
        )
    lines.append("")

    lines.append("### 配对差值与统计检验（5-Seed 宏观均值 paired $t$-test & 27-Cat 跨种子均值 Wilcoxon）")
    lines.append("")
    lines.append("| Comparison (A − B) | Metric | Mean Δ (%) | 95% CI (5-seed) | Paired $t$ $p$ | 27-Cat Wilcoxon $p$ (Wins) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for name_a, name_b in (
        ("raw_replicate", "deb_replicate"),
        ("raw_valid_mask", "deb_valid_mask"),
        ("raw_valid_mask", "raw_replicate"),
        ("raw_replicate", "gaussian"),
        ("deb_replicate", "gaussian"),
    ):
        for col in ("I-AUROC", "P-AUROC", "PRO", "Composite"):
            sa = df_A[df_A["postproc"] == name_a].groupby("seed")[col].mean().values * 100.0
            sb = df_A[df_A["postproc"] == name_b].groupby("seed")[col].mean().values * 100.0
            st5 = paired_stats_summary(sa, sb)
            ca = df_A[df_A["postproc"] == name_a].groupby(["dataset", "category"])[col].mean().values * 100.0
            cb = df_A[df_A["postproc"] == name_b].groupby(["dataset", "category"])[col].mean().values * 100.0
            st27 = paired_stats_summary(ca, cb)
            lines.append(
                f"| `{name_a}` − `{name_b}` | {col} | **{st5['mean']:+.3f}** "
                f"| [{st5['ci_lo']:+.3f}, {st5['ci_hi']:+.3f}] | {st5['p_t']:.4g} "
                f"| {st27['p_w']:.4g} ({st27['wins']}/27) |"
            )
    lines.append("")

    # Also dataset breakdown of raw vs deb
    lines.append("### MVTec-AD vs. VisA 分数据集 `raw_replicate − deb_replicate` 拆解")
    lines.append("")
    for dsn in ("mvtec_ad", "visa"):
        sub_d = df_A[df_A["dataset"] == dsn]
        r_m = sub_d[sub_d["postproc"] == "raw_replicate"].groupby("seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
        d_m = sub_d[sub_d["postproc"] == "deb_replicate"].groupby("seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
        lines.append(
            f"- **{dsn}**: ΔI-AUROC = `{(r_m['I-AUROC']-d_m['I-AUROC']).mean():+.3f}%`, "
            f"ΔPRO = `{(r_m['PRO']-d_m['PRO']).mean():+.3f}%`, "
            f"ΔComp = `{(r_m['Composite']-d_m['Composite']).mean():+.3f}%`"
        )
    lines.append("")

    # Top boundary examples
    if not df_A_bnd.empty:
        top_bnd = df_A_bnd.sort_values("delta_raw_minus_deb", ascending=False).head(8)
        lines.append("### 缺陷边界典型样本（seed=0，`raw_replicate − deb_replicate` 单图 PRO 差异 Top-8）")
        lines.append("")
        lines.append("| Dataset / Cat | Image | Area | Gaussian PRO | Deb-Graph PRO | Raw-Graph PRO | Δ(Raw−Deb) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
        for _, r in top_bnd.iterrows():
            lines.append(
                f"| `{r['dataset']}/{r['category']}` | `{r['file']}` | {r['defect_area_frac']*100:.2f}% "
                f"| {r['pro_gaussian']*100:.2f} | {r['pro_deb_graph']*100:.2f} | {r['pro_raw_graph']*100:.2f} "
                f"| **{r['delta_raw_minus_deb']*100:+.2f}** |"
            )
        lines.append("")

    # --- Report Exp B ---
    lines.append("## Exp B：等预算探针对照（12 低频 vs. 12 白噪声 vs. 1 白噪声 vs. 9 纯解析）与真实图像位置能量")
    lines.append("")
    lines.append("### B0. Grassmann 子空间稳定性（5 个独立 probe seeds 两两主夹角余弦均值）")
    lines.append("")
    for k, v in grassmann_summary.items():
        lines.append(f"- `{k}`: **{v:.4f}**")
    lines.append("")

    lines.append("### B1. 等预算 5-Seed 评测（All 27 类，`data_seed = probe_seed ∈ {0..4}`）")
    lines.append("")
    lines.append("| Probe (s=32) | M | Post-Proc | I-AUROC (%) | PRO (%) | **Composite (%)** |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: |")
    for pname in ("LowFreq-12", "Analytic-9", "WhiteNoise-12", "WhiteNoise-1"):
        for m_cl, pp in ((1, "gaussian"), (12, "gaussian"), (12, "raw_diffusion")):
            sub = df_B5[(df_B5["probe"] == pname) & (df_B5["num_clusters"] == m_cl) & (df_B5["postproc"] == pp)]
            sm = sub.groupby("data_seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
            lines.append(
                f"| `{pname}` | {m_cl} | `{pp}` | {sm['I-AUROC'].mean():.2f} ± {sm['I-AUROC'].std(ddof=1):.2f} "
                f"| {sm['PRO'].mean():.2f} ± {sm['PRO'].std(ddof=1):.2f} "
                f"| **{sm['Composite'].mean():.2f} ± {sm['Composite'].std(ddof=1):.2f}** |"
            )
    lines.append("")

    # Paired difference LowFreq-12 vs WhiteNoise-12 and WhiteNoise-1 + matched 2x2 synergy vs No-Proj
    mod1_path = res_dir / "tip_mod1_4x2_5seed_raw.csv"
    if mod1_path.exists():
        df_m1 = pd.read_csv(mod1_path)
        np1 = df_m1[(df_m1["projection"] == "No-Proj (s=0)") & (df_m1["num_clusters"] == 1)].groupby("seed")[["I-AUROC", "Composite"]].mean() * 100.0
        np12 = df_m1[(df_m1["projection"] == "No-Proj (s=0)") & (df_m1["num_clusters"] == 12)].groupby("seed")[["I-AUROC", "Composite"]].mean() * 100.0
        g_noproj_i = (np12["I-AUROC"] - np1["I-AUROC"]).values
        g_noproj_c = (np12["Composite"] - np1["Composite"]).values
        lines.append("### B1-syn. 等预算严格同秩 $2\\times 2$ 交互项 $\\Delta_{\\text{syn}}$（相对 `No-Proj`, Gaussian, 5-Seed）")
        lines.append("")
        lines.append("| Probe (s=32) | $\\Delta_{\\text{syn}}$ I-AUROC (%) | 95% CI | $p$-val | $\\Delta_{\\text{syn}}$ Comp (%) | $p$-val |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for pname in ("LowFreq-12", "Analytic-9", "WhiteNoise-12", "WhiteNoise-1"):
            p1 = df_B5[(df_B5["probe"] == pname) & (df_B5["num_clusters"] == 1) & (df_B5["postproc"] == "gaussian")].groupby("data_seed")[["I-AUROC", "Composite"]].mean() * 100.0
            p12 = df_B5[(df_B5["probe"] == pname) & (df_B5["num_clusters"] == 12) & (df_B5["postproc"] == "gaussian")].groupby("data_seed")[["I-AUROC", "Composite"]].mean() * 100.0
            sti = paired_stats_summary((p12["I-AUROC"] - p1["I-AUROC"]).values, g_noproj_i)
            stc = paired_stats_summary((p12["Composite"] - p1["Composite"]).values, g_noproj_c)
            lines.append(
                f"| `{pname}` | **{sti['mean']:+.2f} ± {sti['std']:.2f}** | [{sti['ci_lo']:+.2f}, {sti['ci_hi']:+.2f}] "
                f"| {sti['p_t']:.4g} | **{stc['mean']:+.2f} ± {stc['std']:.2f}** | {stc['p_t']:.4g} |"
            )
        lines.append("")

    lines.append("### B1 配对差值（`LowFreq-12 − WhiteNoise-12` 及 `LowFreq-12 − WhiteNoise-1`，5-Seed）")
    lines.append("")
    for ref_p in ("WhiteNoise-12", "WhiteNoise-1", "Analytic-9"):
        for pp in ("gaussian", "raw_diffusion"):
            a_i = df_B5[(df_B5["probe"] == "LowFreq-12") & (df_B5["num_clusters"] == 12) & (df_B5["postproc"] == pp)].groupby("data_seed")["I-AUROC"].mean().values * 100.0
            b_i = df_B5[(df_B5["probe"] == ref_p) & (df_B5["num_clusters"] == 12) & (df_B5["postproc"] == pp)].groupby("data_seed")["I-AUROC"].mean().values * 100.0
            a_c = df_B5[(df_B5["probe"] == "LowFreq-12") & (df_B5["num_clusters"] == 12) & (df_B5["postproc"] == pp)].groupby("data_seed")["Composite"].mean().values * 100.0
            b_c = df_B5[(df_B5["probe"] == ref_p) & (df_B5["num_clusters"] == 12) & (df_B5["postproc"] == pp)].groupby("data_seed")["Composite"].mean().values * 100.0
            sti = paired_stats_summary(a_i, b_i)
            stc = paired_stats_summary(a_c, b_c)
            lines.append(
                f"- `LowFreq-12 − {ref_p}` (`M=12, {pp}`): "
                f"ΔI-AUROC = `{sti['mean']:+.3f}%` (95% CI `[{sti['ci_lo']:+.3f}, {sti['ci_hi']:+.3f}]`, $p={sti['p_t']:.4g}$), "
                f"ΔComp = `{stc['mean']:+.3f}%` (95% CI `[{stc['ci_lo']:+.3f}, {stc['ci_hi']:+.3f}]`, $p={stc['p_t']:.4g}$)"
            )
    lines.append("")

    # B2 pure probe variance at fixed data_seed=0
    lines.append("### B2. 固定数据划分（`data_seed=0`）下 5 个独立探针基的方差对比（27 类宏观均值）")
    lines.append("")
    lines.append("| Probe (s=32) | Post-Proc | I-AUROC Mean ± Std (Range) | PRO Mean ± Std | Composite Mean ± Std (Range) |")
    lines.append("| :--- | :--- | :---: | :---: | :---: |")
    for pname in ("LowFreq-12", "WhiteNoise-12", "WhiteNoise-1"):
        for pp in ("gaussian", "raw_diffusion"):
            sub = df_Bpvar[(df_Bpvar["probe"] == pname) & (df_Bpvar["postproc"] == pp)]
            pm = sub.groupby("probe_seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
            lines.append(
                f"| `{pname}` | `{pp}` "
                f"| {pm['I-AUROC'].mean():.3f} ± {pm['I-AUROC'].std(ddof=1):.4f} ({pm['I-AUROC'].max()-pm['I-AUROC'].min():.3f}) "
                f"| {pm['PRO'].mean():.3f} ± {pm['PRO'].std(ddof=1):.4f} "
                f"| {pm['Composite'].mean():.3f} ± {pm['Composite'].std(ddof=1):.4f} ({pm['Composite'].max()-pm['Composite'].min():.3f}) |"
            )
    lines.append("")

    # B3 real normal image energy & R^2_pos
    lines.append("### B3. 真实工业正常测试图上的投影能量、方差占比与坐标可预测性 $R^2_{\\text{pos}}$（27 类均值 ± 标准差）")
    lines.append("")
    lines.append("| Probe (s=32) | Uncentered $B$ Energy (%) | Centered $B$ Var (%) | $\\|B^\\top \\mu_{\\text{real}}\\|^2/\\|\\mu_{\\text{real}}\\|^2$ (%) | Mean-Grid Spatial Var in $B$ (%) | $R^2_{\\text{pos}}$ (Raw 1024D) | $R^2_{\\text{pos}}$ ($B$ 32D only) | $R^2_{\\text{pos}}$ ($B_\\perp$ 992D) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for pname in ("LowFreq-12", "WhiteNoise-12", "WhiteNoise-1", "Rand-Proj"):
        s = df_Bener[df_Bener["probe"] == pname]
        lines.append(
            f"| `{pname}` | {s['uncentered_B_energy_frac'].mean()*100:.2f} ± {s['uncentered_B_energy_frac'].std()*100:.2f} "
            f"| {s['centered_B_var_frac'].mean()*100:.2f} ± {s['centered_B_var_frac'].std()*100:.2f} "
            f"| {s['mu_B_energy_frac'].mean()*100:.2f} ± {s['mu_B_energy_frac'].std()*100:.2f} "
            f"| {s['spatial_grid_B_var_frac'].mean()*100:.2f} ± {s['spatial_grid_B_var_frac'].std()*100:.2f} "
            f"| {s['r2_pos_raw'].mean():.3f} | {s['r2_pos_B_only'].mean():.3f} | {s['r2_pos_B_perp'].mean():.3f} |"
        )
    lines.append("")

    # --- Report Exp C ---
    lines.append("## Exp C：Proposition 2 真实特征假设实证检验（All 27 类，1-Shot，`seed=0`）")
    lines.append("")
    lines.append(f"- 真实训练正常特征均值 $\\mu_{{\\text{{real}}}}$ 落入 $\\mathrm{{col}}(B)$ 的能量占比：`{df_C['mu_pos_energy_frac'].mean()*100:.2f}% ± {df_C['mu_pos_energy_frac'].std()*100:.2f}%`（min `{df_C['mu_pos_energy_frac'].min()*100:.2f}%`, max `{df_C['mu_pos_energy_frac'].max()*100:.2f}%`）")
    lines.append(f"- 全局中心化方差中 $\\mathrm{{col}}(B)$ 占比：`{df_C['global_pos_var_frac'].mean()*100:.2f}% ± {df_C['global_pos_var_frac'].std()*100:.2f}%`")
    lines.append(f"- **簇内位置方差残余率** $\\frac{{\\sum_m \\sum_{{i\\in\\mathcal{{C}}_m}}\\|BB^\\top x_i - \\overline{{BB^\\top x}}_m\\|^2}}{{\\sum_i \\|BB^\\top x_i - \\overline{{BB^\\top x}}\\|^2}}$：")
    lines.append(f"  - `No-Proj (M=12)`：`{df_C['raw_m12_pos_within_ratio'].mean()*100:.2f}% ± {df_C['raw_m12_pos_within_ratio'].std()*100:.2f}%`（即位置方差被压缩掉 `{(1.0-df_C['raw_m12_pos_within_ratio'].mean())*100:.2f}%`）")
    lines.append(f"  - `Ours-LowFreq (M=12)`：`{df_C['deb_m12_pos_within_ratio'].mean()*100:.2f}% ± {df_C['deb_m12_pos_within_ratio'].std()*100:.2f}%`")
    lines.append(f"  - 纯空间 $3\\times 4$ 网格划分：`{df_C['grid_m12_pos_within_ratio'].mean()*100:.2f}% ± {df_C['grid_m12_pos_within_ratio'].std()*100:.2f}%`")
    lines.append(f"- **簇内总方差中位置残余占比**（`SS_pos_within / SS_total_within`）：`No-Proj M=12` = `{df_C['raw_m12_pos_share_within'].mean()*100:.2f}%` vs. `Ours-LowFreq M=12` = `{df_C['deb_m12_pos_share_within'].mean()*100:.2f}%`")
    lines.append(f"- **主子空间吸收 $\\mathrm{{col}}(B)$ 比例** $\\|B^\\top C_m\\|_F^2 / s$（验证 Prop. 2(2)）：")
    lines.append(f"  - Global PCA (`No-Proj M=1`): 32D = `{df_C['subspace_B32_absorb_M1'].mean()*100:.2f}%`, Top-8D = `{df_C['subspace_B8_absorb_M1'].mean()*100:.2f}%`")
    lines.append(f"  - Raw Local PCA (`No-Proj M=12`, mean across clusters): 32D = `{df_C['subspace_B32_absorb_M12_mean'].mean()*100:.2f}%`, Top-8D = `{df_C['subspace_B8_absorb_M12_mean'].mean()*100:.2f}%`")
    lines.append(f"- **目标排序检验**：")
    lines.append(f"  - 欧氏目标 `J_euc(P_raw) < J_euc(P_sem)` 成立类别数：`{int(df_C['euc_raw_beats_sem'].sum())}/27`")
    lines.append(f"  - 球面目标 `O_sph(P_raw) > O_sph(P_sem)` 成立类别数：`{int(df_C['sph_raw_beats_sem'].sum())}/27`（均值 `{df_C['sph_o_raw'].mean():.4f}` vs. `{df_C['sph_o_sem'].mean():.4f}`）")
    lines.append(f"  - 充分条件 Eq.(6) `B(P_raw) - B(P_sem) > A(P_sem)` 成立类别数：`{int(df_C['sph_suff_cond_Bdiff_gt_A'].sum())}/27`（平均 `B_diff/N = {df_C['sph_Bdiff_norm'].mean():.4f}` vs. `A_sem/N = {df_C['sph_Asem_norm'].mean():.4f}`）")
    lines.append("")

    # --- Report Exp D ---
    lines.append("## Exp D：MVTec-LOCO 拆分 `Structural` 与 `Logical` 异常评测（5 类 × 1/2/4-Shot × 5 Seeds）")
    lines.append("")
    lines.append("| Shot | Subset | SubspaceAD I-AUROC / PRO / Comp (%) | **DPLM-AD I-AUROC / PRO / Comp (%)** | Δ I-AUROC | Δ PRO | Δ Comp |")
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")
    for k_shot in (1, 2, 4):
        for sub_name in ("All", "Structural", "Logical"):
            s0 = df_D[(df_D["k_shot"] == k_shot) & (df_D["anomaly_subset"] == sub_name) & (df_D["method"] == "SubspaceAD")]
            s1 = df_D[(df_D["k_shot"] == k_shot) & (df_D["anomaly_subset"] == sub_name) & (df_D["method"] == "DPLM-AD")]
            m0 = s0.groupby("seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
            m1 = s1.groupby("seed")[["I-AUROC", "PRO", "Composite"]].mean() * 100.0
            st_i = paired_stats_summary(m1["I-AUROC"].values, m0["I-AUROC"].values)
            st_p = paired_stats_summary(m1["PRO"].values, m0["PRO"].values)
            st_c = paired_stats_summary(m1["Composite"].values, m0["Composite"].values)
            lines.append(
                f"| {k_shot}-shot | **{sub_name}** "
                f"| {m0['I-AUROC'].mean():.2f} / {m0['PRO'].mean():.2f} / {m0['Composite'].mean():.2f} "
                f"| **{m1['I-AUROC'].mean():.2f} / {m1['PRO'].mean():.2f} / {m1['Composite'].mean():.2f}** "
                f"| **{st_i['mean']:+.2f}** ($p={st_i['p_t']:.3g}$) "
                f"| **{st_p['mean']:+.2f}** ($p={st_p['p_t']:.3g}$) "
                f"| **{st_c['mean']:+.2f}** ($p={st_c['p_t']:.3g}$) |"
            )
    lines.append("")

    # Per-category 1-shot & 4-shot LOCO split
    lines.append("### MVTec-LOCO 逐类 1-shot & 4-shot `Structural` vs. `Logical` I-AUROC (%)")
    lines.append("")
    lines.append("| Category | 1-shot Struct (Base→Ours, Δ) | 1-shot Logic (Base→Ours, Δ) | 4-shot Struct (Base→Ours, Δ) | 4-shot Logic (Base→Ours, Δ) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for cat in sorted(df_D["category"].unique()):
        cells = []
        for ks in (1, 4):
            for sn in ("Structural", "Logical"):
                b = df_D[(df_D["category"] == cat) & (df_D["k_shot"] == ks) & (df_D["anomaly_subset"] == sn) & (df_D["method"] == "SubspaceAD")]["I-AUROC"].mean() * 100.0
                o = df_D[(df_D["category"] == cat) & (df_D["k_shot"] == ks) & (df_D["anomaly_subset"] == sn) & (df_D["method"] == "DPLM-AD")]["I-AUROC"].mean() * 100.0
                cells.append(f"{b:.2f}→{o:.2f} (**{o-b:+.2f}**)")
        lines.append(f"| `{cat}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    lines.append("")

    # --- Report Exp E ---
    lines.append("## Exp E：36 类相图留一数据集验证（LODO）")
    lines.append("")
    lines.append("| Held-Out Dataset | N | Train-Opt $D_{\\text{crit}}$ | OOF Rule Mean ΔComp (%) | Always-Local Mean ΔComp (%) | OOF Rule Sign Acc | Always-Local Sign Acc | Switched to Global |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in lodo_res["per_fold"]:
        lines.append(
            f"| `{r['held_out_dataset']}` | {r['n_cats']} | {r['train_opt_D_crit']:.3f} "
            f"| {r['oof_rule_mean_comp_gain']:+.3f} | {r['oof_always_local_mean_comp_gain']:+.3f} "
            f"| {r['oof_rule_sign_acc']*100:.1f}% | {r['oof_always_local_sign_acc']*100:.1f}% | {r['oof_n_switched_to_global']} |"
        )
    lines.append("")
    lines.append(
        f"- **36 类总计 OOF**：Rule 平均 Composite 增益 = `{lodo_res['oof_rule_mean_comp_gain']:+.4f}%`（符号命中 `{lodo_res['oof_rule_sign_hits']}/{lodo_res['n_total']}`）"
        f" vs. Always-Local = `{lodo_res['oof_always_local_mean_comp_gain']:+.4f}%`（符号命中 `{lodo_res['oof_always_local_sign_hits']}/{lodo_res['n_total']}`）。"
    )
    lines.append("")

    rep_path = res_dir / "tip_rev_verifications_report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[ALL DONE] Report saved to: {rep_path} (Total elapsed: {(time.perf_counter()-t_global)/60.0:.2f} min)")


if __name__ == "__main__":
    main()
