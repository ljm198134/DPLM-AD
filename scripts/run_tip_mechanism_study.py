#!/usr/bin/env python3
"""
Unified IEEE TIP Mechanism Study (`scripts/run_tip_mechanism_study.py`)
Reuses cached `dinov3_vitl16@512` (`layers=[13..19]`) features and rigorously answers:
  (Q1) When does positional bias destroy local modeling?
  (Q2) After debiasing, when is local modeling worthwhile over global PCA?

Outputs:
  - results/tip_mod1_4x2_5seed_raw.csv        (Module 1: 27 cats x 5 seeds x 4 proj x 2 PCA)
  - results/tip_mod2_counterfactual_raw.csv   (Module 2: 6 cats x 4 proj x 5 pose shifts)
  - results/tip_mod3_phase_diagram_36cats.csv (Module 3: 36 cats training-only predictors + 5-seed gains)
  - results/tip_mod3_transistor_km_raw.csv    (Module 3: transistor k in {1,2,4} x M in {1,4,8,12} x 5 seeds)
  - results/tip_mechanism_study_report.md     (Full scientific report with tables, Grassmann stats, CIs, p-values)
"""

import argparse
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import tvar_image_score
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
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    extract_train_kshot,
    load_or_extract_test_features,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.post_process.scoring import post_process_map

EXTRA_CACHE_DIR = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_extra_dinov3_vitl16_512"

MOD1_COLS = [
    "dataset",
    "category",
    "seed",
    "projection",
    "num_clusters",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
]

MOD2_COLS = [
    "regime",
    "dataset",
    "category",
    "projection",
    "shift_tag",
    "spatial_nmi",
    "r2_pos",
    "cluster_agreement",
    "cluster_ari",
    "normal_score_orig",
    "normal_score_shifted",
    "score_drift_pct",
    "fpr_at_95tpr_orig",
    "fpr_at_95tpr_shifted",
    "full_i_auroc",
]

MOD3_RAW_COLS = [
    "dataset",
    "category",
    "seed",
    "num_clusters",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "rho_var",
    "d_cent",
    "silhouette",
    "kappa_med",
    "kappa_min",
]

MOD3_TR_COLS = [
    "k_shot",
    "seed",
    "num_clusters",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "kappa_med",
    "kappa_min",
    "rho_var",
]


def append_csv(path: Path, cols: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in cols})
        f.flush()


class ProjectionOperator:
    """Linear orthogonal complement projection `F_proj = F_raw @ B_perp`."""

    def __init__(self, name: str, b_pos: torch.Tensor, b_perp: torch.Tensor, device: torch.device) -> None:
        self.name = name
        self.b_pos = b_pos.to(device=device, dtype=torch.float64)    # [D, s]
        self.b_perp = b_perp.to(device=device, dtype=torch.float32)  # [D, D-s]
        self.device = device

    @torch.no_grad()
    def apply(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.to(device=self.device, dtype=torch.float32)
        if self.b_pos.shape[1] == 0:
            return x32
        return x32 @ self.b_perp


@torch.no_grad()
def build_four_projections(
    extractor: FeatureExtractor,
    layers: List[int],
    image_res: int,
    device: torch.device,
) -> Tuple[Dict[str, ProjectionOperator], Dict[str, Any]]:
    """
    Build the 4 strictly matched projections (s=0 or s=32):
      1. No-Proj      (s=0)  : Identity [1024, 1024]
      2. Rand-Proj    (s=32) : Haar-random orthonormal complement [1024, 992]
      3. INSID3-Noise (s=32) : Single standard white-noise probe SVD [1024, 992]
      4. Ours-LowFreq (s=32) : 12 low-frequency multi-probe SVD [1024, 992]
    And compute exact Grassmann principal-angle statistics between 32D subspaces.
    """
    cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider"
    deb_ours = OrthogonalPositionDebiaser(
        position_rank=32, cache_dir=cache_dir, probe_seed=0, batch_size=4
    ).fit(extractor, resolution=image_res, layers=layers, agg_method="mean")
    b_pos_ours = deb_ours.B.to(dtype=torch.float64, device="cpu")       # [D, 32]
    b_perp_ours = deb_ours.B_perp.to(dtype=torch.float64, device="cpu") # [D, D-32]
    D = int(b_pos_ours.shape[0])

    # 1. No-Proj (s=0)
    eye_d = torch.eye(D, dtype=torch.float64)
    p_none = ProjectionOperator("No-Proj (s=0)", torch.empty((D, 0), dtype=torch.float64), eye_d, device)

    # 2. Rand-Proj (s=32): Haar-random orthogonal basis via float64 QR
    gen = torch.Generator(device="cpu")
    gen.manual_seed(2026)
    g_mat = torch.randn((D, D), generator=gen, dtype=torch.float64)
    q_rand, _ = torch.linalg.qr(g_mat)
    b_pos_rand = q_rand[:, :32]
    b_perp_rand = q_rand[:, 32:]
    p_rand = ProjectionOperator("Rand-Proj (s=32)", b_pos_rand, b_perp_rand, device)

    # 3. INSID3-Noise (s=32): Single standard Gaussian white-noise image SVD
    rng_np = np.random.default_rng(0)
    # Standard white noise centered at 0.5 with std=0.25 clipped to [0, 1] -> [0, 255] RGB
    noise_arr = np.clip(0.5 + 0.25 * rng_np.standard_normal((image_res, image_res, 3)), 0.0, 1.0)
    noise_pil = Image.fromarray((noise_arr * 255.0).round().astype(np.uint8), mode="RGB")
    toks_n, _, _ = extractor.extract_tokens(
        [noise_pil], image_res, layers, "mean", [], False, False, return_saliency=False
    )
    f_noise = torch.from_numpy(toks_n.reshape(-1, D)).to(dtype=torch.float64)  # [1024, D]
    f_noise_c = f_noise - f_noise.mean(dim=0, keepdim=True)
    _, s_noise, vh_noise = torch.linalg.svd(f_noise_c, full_matrices=False)
    v_noise = vh_noise.T  # [D, D]
    b_pos_noise = v_noise[:, :32]
    b_perp_noise = v_noise[:, 32:]
    p_noise = ProjectionOperator("INSID3-Noise (s=32)", b_pos_noise, b_perp_noise, device)

    # 4. Ours-LowFreq (s=32)
    p_ours = ProjectionOperator("Ours-LowFreq (s=32)", b_pos_ours, b_perp_ours, device)

    # Grassmann principal angle cosines: singular values of B_a^T @ B_b
    def _grassmann_stats(ba: torch.Tensor, bb: torch.Tensor) -> Dict[str, float]:
        sv = torch.linalg.svdvals(ba.T @ bb).clamp(0.0, 1.0).numpy()
        angles_deg = np.degrees(np.arccos(sv))
        return {
            "mean_cos": float(np.mean(sv)),
            "median_cos": float(np.median(sv)),
            "min_cos": float(np.min(sv)),
            "max_cos": float(np.max(sv)),
            "rms_cos": float(np.sqrt(np.mean(sv ** 2))),
            "mean_angle_deg": float(np.mean(angles_deg)),
            "top8_mean_cos": float(np.mean(sv[:8])),
        }

    sv_ours_e = float((deb_ours.singular_values[:32] ** 2).sum() / (deb_ours.singular_values ** 2).sum()) * 100.0
    sv_noise_e = float((s_noise[:32] ** 2).sum() / (s_noise ** 2).sum()) * 100.0

    grassmann = {
        "noise_vs_ours": _grassmann_stats(b_pos_noise, b_pos_ours),
        "rand_vs_ours": _grassmann_stats(b_pos_rand, b_pos_ours),
        "ours_s32_energy_pct": sv_ours_e,
        "noise_s32_energy_pct": sv_noise_e,
    }
    projs = {
        "No-Proj (s=0)": p_none,
        "Rand-Proj (s=32)": p_rand,
        "INSID3-Noise (s=32)": p_noise,
        "Ours-LowFreq (s=32)": p_ours,
    }
    return projs, grassmann


@torch.no_grad()
def fit_and_eval_strict_gaussian(
    tr_proj: torch.Tensor,
    te_proj: torch.Tensor,
    n_clusters: int,
    seed: int,
    image_res: int,
    evaluator: FastExactEvaluator,
    device: torch.device,
) -> Tuple[Dict[str, float], LocalRiemannianManifold]:
    """
    Strictly controlled estimator & post-processing across ALL compared methods:
      tau=0.95, r_max=192, shrinkage='oas', metric='cone_euclidean',
      k_c=M hard-min (beta=0.0, alpha=0.0, sigma_power=0.0, dof_norm=False),
      Gaussian sigma=4 smoothing + TVaR top-1%.
    """
    mf = LocalRiemannianManifold(
        n_clusters=n_clusters,
        tau=0.95,
        r_max=192,
        shrinkage="oas",
        metric="cone_euclidean",
        seed=seed,
        device=device,
    ).fit(tr_proj)

    n_test = te_proj.shape[0]
    maps, img_scores = [], []
    for i in range(n_test):
        s0 = mf.score(
            te_proj[i],
            k_c=n_clusters,
            alpha=0.0,
            beta=0.0,
            sigma_power=0.0,
            dof_norm=False,
        )
        amap = post_process_map(s0.detach().cpu().numpy().astype(np.float32), image_res, blur=True)
        maps.append(amap)
        img_scores.append(float(tvar_image_score(amap, rho=1.0)))
    met = evaluator.evaluate(maps, img_scores)
    return met, mf


@torch.no_grad()
def compute_training_geometric_predictors(
    tr_proj: torch.Tensor, mf: LocalRiemannianManifold, seed: int = 0
) -> Dict[str, float]:
    """
    Compute ZERO-LEAKAGE training-only geometric predictors strictly from `tr_proj` [N, d]
    and fitted manifold `mf`:
      - rho_var   : 1 - sum_m n_m Tr(Sigma_m) / (N Tr(Sigma_global))
      - d_cent    : 1 - mean_{a != b} <mu_a, mu_b> on L2-normalized cluster centroids
      - silhouette: mean cosine silhouette score on up to 2048 stratified training patches
      - kappa_med : median_m(n_m) / d
      - kappa_min : min_m(n_m) / d
    """
    x = tr_proj.to(dtype=torch.float64)
    n_tot, d = x.shape
    labels = mf.labels_  # [N]
    M = mf.num_clusters_fitted

    # Global trace: Tr(Sigma_global) = (1/N) * ||X - mean(X)||_F^2
    x_c_glob = x - x.mean(dim=0, keepdim=True)
    ss_glob = float((x_c_glob * x_c_glob).sum().item())

    ss_within = 0.0
    counts = []
    for m in range(M):
        xm = x[labels == m]
        nm = int(xm.shape[0])
        counts.append(nm)
        if nm > 0:
            xm_c = xm - xm.mean(dim=0, keepdim=True)
            ss_within += float((xm_c * xm_c).sum().item())

    rho_var = float(1.0 - ss_within / max(ss_glob, 1e-12)) if M > 1 else 0.0

    if M > 1:
        cents = normalize_sphere(mf.centroids_.to(dtype=torch.float64))  # [M, d]
        sim_mat = (cents @ cents.T).cpu().numpy()
        off_diag = sim_mat[~np.eye(M, dtype=bool)]
        d_cent = float(1.0 - np.mean(off_diag))

        # Subsampled cosine Silhouette (max 2048 tokens for deterministic speed)
        rng = np.random.default_rng(seed + 17)
        x_s_np = normalize_sphere(tr_proj.to(dtype=torch.float32)).cpu().numpy()
        lab_np = labels.cpu().numpy()
        if n_tot > 2048:
            sub_idx = rng.choice(n_tot, size=2048, replace=False)
            x_sub, lab_sub = x_s_np[sub_idx], lab_np[sub_idx]
        else:
            x_sub, lab_sub = x_s_np, lab_np
        if len(np.unique(lab_sub)) >= 2:
            sil = float(silhouette_score(x_sub, lab_sub, metric="cosine"))
        else:
            sil = 0.0
    else:
        d_cent = 0.0
        sil = 0.0

    kappa_med = float(np.median(counts) / float(d))
    kappa_min = float(np.min(counts) / float(d))
    return {
        "rho_var": rho_var,
        "d_cent": d_cent,
        "silhouette": sil,
        "kappa_med": kappa_med,
        "kappa_min": kappa_min,
    }


# ==============================================================================
# Module 1: Strict 4 Projections x 2 PCA (M=1 vs M=12) 5-Seed on All 27 Cats
# ==============================================================================
@torch.no_grad()
def run_module1(
    extractor: FeatureExtractor,
    projs: Dict[str, ProjectionOperator],
    layers: List[int],
    ds_paths: Dict[str, str],
    seeds: List[int],
    image_res: int,
    aug_count: int,
    batch_size: int,
    mod1_csv: Path,
    mod3_raw_csv: Path,
    device: torch.device,
) -> pd.DataFrame:
    print("\n" + "=" * 88)
    print(">>> MODULE 1: Strict Same-Rank, Same-Gaussian 4 Projections x 2 PCA (27 Cats, 5 Seeds)")
    print("=" * 88)

    done1 = set()
    if mod1_csv.exists():
        df0 = pd.read_csv(mod1_csv)
        done1 = {
            (str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["projection"]), int(r["num_clusters"]))
            for _, r in df0.iterrows()
        }
    done3 = set()
    if mod3_raw_csv.exists():
        df3 = pd.read_csv(mod3_raw_csv)
        done3 = {(str(r["dataset"]), str(r["category"]), int(r["seed"]), int(r["num_clusters"])) for _, r in df3.iterrows()}

    proj_names = list(projs.keys())
    t_all = time.perf_counter()

    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
        for idx_c, cat in enumerate(cats, 1):
            needed_seeds = [
                sd
                for sd in seeds
                if any((ds_name, cat, sd, pn, m) not in done1 for pn in proj_names for m in (1, 12))
                or any((ds_name, cat, sd, m) not in done3 for m in (1, 12))
            ]
            if not needed_seeds:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: completed, skipping.")
                continue

            t_cat = time.perf_counter()
            handler = get_dataset_handler(ds_name, ds_root, cat)
            te_data = load_or_extract_test_features(
                extractor, ds_name, ds_root, cat, image_res, layers, batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR
            )
            evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
            te_raw = te_data["test_raw_t"].to(device=device, dtype=torch.float32)

            # Pre-project test features for each projection once per category
            te_proj_map = {pn: projs[pn].apply(te_raw) for pn in proj_names}

            for sd in needed_seeds:
                tr_np, _ = extract_train_kshot(
                    extractor, handler.get_train_paths(), cat, 1, sd, image_res, layers, aug_count, batch_size
                )
                tr_raw = torch.from_numpy(tr_np).to(device=device, dtype=torch.float32)

                for pn in proj_names:
                    need_ms = [
                        m
                        for m in (1, 12)
                        if (ds_name, cat, sd, pn, m) not in done1
                        or (pn == "Ours-LowFreq (s=32)" and (ds_name, cat, sd, m) not in done3)
                    ]
                    if not need_ms:
                        continue
                    tr_p = projs[pn].apply(tr_raw)
                    te_p = te_proj_map[pn]
                    for m_cl in need_ms:
                        met, mf = fit_and_eval_strict_gaussian(
                            tr_p, te_p, m_cl, sd, image_res, evaluator, device
                        )
                        if (ds_name, cat, sd, pn, m_cl) not in done1:
                            append_csv(
                                mod1_csv,
                                MOD1_COLS,
                                {
                                    "dataset": ds_name,
                                    "category": cat,
                                    "seed": sd,
                                    "projection": pn,
                                    "num_clusters": m_cl,
                                    **met,
                                },
                            )
                            done1.add((ds_name, cat, sd, pn, m_cl))

                        # Also log Module 3 zero-leakage training predictors for Ours-LowFreq (s=32)
                        if pn == "Ours-LowFreq (s=32)" and (ds_name, cat, sd, m_cl) not in done3:
                            geom = compute_training_geometric_predictors(tr_p, mf, seed=sd)
                            append_csv(
                                mod3_raw_csv,
                                MOD3_RAW_COLS,
                                {
                                    "dataset": ds_name,
                                    "category": cat,
                                    "seed": sd,
                                    "num_clusters": m_cl,
                                    **met,
                                    **geom,
                                },
                            )
                            done3.add((ds_name, cat, sd, m_cl))

            print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} (seeds={needed_seeds}) done in {time.perf_counter()-t_cat:.1f}s")

    print(f"[Module 1 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    return pd.read_csv(mod1_csv)


# ==============================================================================
# Module 2: 3-Quadrant Controlled Pose Counterfactual Study (6 Cats, M=12, seed=0)
# ==============================================================================
def _shift_image_and_mask(
    pil_img: Image.Image, gt_mask: np.ndarray, shift_tag: str, image_res: int
) -> Tuple[Image.Image, np.ndarray]:
    """
    Exact integer-patch spatial shifts on 512x512 images (1 patch = 16 px):
      - Shift-0p : identity
      - Shift-2p : horizontal shift +32 px (2 patches) with BORDER_REFLECT_101 (zero seam/black bars)
      - Shift-4p : horizontal shift +64 px (4 patches)
      - Shift-8p : horizontal shift +128 px (8 patches)
      - Rot-90   : exact 90-degree clockwise rotation (zero interpolation, 100% overlap!)
    """
    img_rs = np.asarray(pil_img.resize((image_res, image_res), Image.Resampling.BILINEAR), dtype=np.uint8)
    if shift_tag == "Shift-0p":
        return Image.fromarray(img_rs), gt_mask
    elif shift_tag == "Rot-90":
        return Image.fromarray(np.ascontiguousarray(np.rot90(img_rs, k=-1))), np.ascontiguousarray(np.rot90(gt_mask, k=-1))
    else:
        delta_p = int(shift_tag.split("-")[1].replace("p", ""))
        dx = delta_p * 16
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        sh_img = cv2.warpAffine(img_rs, M, (image_res, image_res), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        sh_msk = cv2.warpAffine(gt_mask.astype(np.uint8), M, (image_res, image_res), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return Image.fromarray(sh_img), (sh_msk > 0).astype(np.uint8)


def _compute_static_r2_pos(norm_proj_feats: torch.Tensor) -> float:
    """
    Compute 2D coordinate linear predictability R^2_pos on normal test images
    using split-half image cross-validation (first half train, second half eval -> zero leakage).
    `norm_proj_feats`: [N_norm, 32, 32, d]
    """
    n_img, h, w, d = norm_proj_feats.shape
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    coords_one = np.stack([yy.ravel(), xx.ravel()], axis=-1)  # [1024, 2]

    # Use up to 16 normal images (8 train, 8 eval) for fast, exact Ridge regression
    n_use = min(n_img, 16)
    split = max(1, n_use // 2)
    arr = norm_proj_feats[:n_use].reshape(n_use, h * w, d).cpu().numpy()

    x_tr = arr[:split].reshape(-1, d)
    y_tr = np.tile(coords_one, (split, 1))
    x_te = arr[split:].reshape(-1, d)
    y_te = np.tile(coords_one, (n_use - split, 1))

    reg = Ridge(alpha=10.0)
    reg.fit(x_tr, y_tr)
    pred = reg.predict(x_te)
    ss_res = np.sum((y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2_per_axis = 1.0 - ss_res / np.clip(ss_tot, 1e-12, None)
    return float(np.mean(r2_per_axis))


@torch.no_grad()
def run_module2(
    extractor: FeatureExtractor,
    projs: Dict[str, ProjectionOperator],
    layers: List[int],
    ds_paths: Dict[str, str],
    image_res: int,
    aug_count: int,
    batch_size: int,
    mod2_csv: Path,
    device: torch.device,
) -> pd.DataFrame:
    print("\n" + "=" * 88)
    print(">>> MODULE 2: 3-Quadrant Controlled Pose Counterfactual Study (6 Cats, M=12, seed=0)")
    print("=" * 88)

    targets = [
        ("Non-Stationary Multi-Part", "visa", "pcb1"),
        ("Non-Stationary Multi-Part", "mvtec_ad", "hazelnut"),
        ("Non-Stationary Multi-Part", "mvtec_ad", "cable"),
        ("Stationary Texture", "mvtec_ad", "carpet"),
        ("Stationary Texture", "mvtec_ad", "wood"),
        ("Strictly Aligned Object", "mvtec_ad", "transistor"),
    ]
    shift_tags = ["Shift-0p", "Shift-2p", "Shift-4p", "Shift-8p", "Rot-90"]
    proj_names = list(projs.keys())

    # 4x4 spatial quadrant labels on 32x32 grid
    q_grid = np.zeros((32, 32), dtype=np.int64)
    for r in range(32):
        for c in range(32):
            q_grid[r, c] = (r // 8) * 4 + (c // 8)
    q_flat = q_grid.ravel()

    done = set()
    if mod2_csv.exists():
        df0 = pd.read_csv(mod2_csv)
        done = {(str(r["dataset"]), str(r["category"]), str(r["projection"]), str(r["shift_tag"])) for _, r in df0.iterrows()}

    t_all = time.perf_counter()

    for idx_c, (regime, ds_name, cat) in enumerate(targets, 1):
        if all((ds_name, cat, pn, st) in done for pn in proj_names for st in shift_tags):
            print(f"  [{idx_c}/6] {ds_name}/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        ds_root = ds_paths[ds_name]
        handler = get_dataset_handler(ds_name, ds_root, cat)
        test_paths = handler.get_test_paths()
        img_labels = np.array([0 if ("good" in Path(p).parts or "Normal" in Path(p).parts) else 1 for p in test_paths], dtype=np.int64)
        norm_idx = np.where(img_labels == 0)[0]
        anom_idx = np.where(img_labels == 1)[0]

        base_pils = [Image.open(p).convert("RGB") for p in test_paths]
        base_masks = []
        for p in test_paths:
            gp = handler.get_ground_truth_path(p)
            if not gp or not os.path.exists(gp):
                base_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
            else:
                gt_pil = Image.open(gp).convert("L").resize((image_res, image_res), Image.Resampling.NEAREST)
                base_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

        # Fit M=12 for all 4 projections ONCE on clean 1-shot seed=0 reference set
        tr_np, _ = extract_train_kshot(
            extractor, handler.get_train_paths(), cat, 1, 0, image_res, layers, aug_count, batch_size
        )
        tr_raw = torch.from_numpy(tr_np).to(device=device, dtype=torch.float32)

        models: Dict[str, LocalRiemannianManifold] = {}
        for pn in proj_names:
            tr_p = projs[pn].apply(tr_raw)
            models[pn] = LocalRiemannianManifold(
                n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=0, device=device
            ).fit(tr_p)

        # Extract test features for each shift_tag
        shift_feats: Dict[str, torch.Tensor] = {}
        for st in shift_tags:
            if st == "Shift-0p":
                te_data = load_or_extract_test_features(
                    extractor, ds_name, ds_root, cat, image_res, layers, batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR
                )
                shift_feats[st] = te_data["test_raw_t"]
            else:
                sh_pils = [_shift_image_and_mask(pi, mi, st, image_res)[0] for pi, mi in zip(base_pils, base_masks)]
                chunks = []
                for s0_i in range(0, len(sh_pils), batch_size):
                    tb, _, _ = extractor.extract_tokens(
                        sh_pils[s0_i : s0_i + batch_size], image_res, layers, "mean", [], False, False, return_saliency=False
                    )
                    for j in range(tb.shape[0]):
                        chunks.append(tb[j])
                shift_feats[st] = torch.from_numpy(np.stack(chunks, axis=0).astype(np.float32))

        print(f"\n  [{idx_c}/6] {ds_name}/{cat} ({regime}, N_norm={len(norm_idx)}, N_anom={len(anom_idx)})")

        for pn in proj_names:
            mf = models[pn]
            # Evaluate Shift-0p first to get baseline clusters, static NMI/R2_pos, and fixed 95%-TPR threshold
            f0_proj = projs[pn].apply(shift_feats["Shift-0p"])  # [N_test, 32, 32, d]
            norm_f0 = f0_proj[norm_idx]  # [N_norm, 32, 32, d]
            r2_pos = _compute_static_r2_pos(norm_f0)

            def _assign_clusters(fp: torch.Tensor) -> np.ndarray:
                # fp: [N, 32, 32, d] -> [N, 32, 32] int64
                n_b, h_p, w_p, d_p = fp.shape
                u = normalize_sphere(fp.reshape(-1, d_p))
                cid = (u @ mf.centroids_.T).argmax(dim=-1).reshape(n_b, h_p, w_p).cpu().numpy()
                return cid

            def _score_images(fp: torch.Tensor, valid_x_start: int = 0) -> np.ndarray:
                # Compute Gaussian-smoothed TVaR top-1% score on valid interior region
                n_b = fp.shape[0]
                out = np.zeros(n_b, dtype=np.float64)
                for i in range(n_b):
                    s0 = mf.score(fp[i], k_c=12, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
                    amap = post_process_map(s0.detach().cpu().numpy().astype(np.float32), image_res, blur=True)
                    if valid_x_start > 0:
                        amap_eval = amap[:, valid_x_start:]
                    else:
                        amap_eval = amap
                    out[i] = float(tvar_image_score(amap_eval, rho=1.0))
                return out

            c0_norm = _assign_clusters(norm_f0)  # [N_norm, 32, 32]
            nmi_list = [float(normalized_mutual_info_score(q_flat, c0_norm[i].ravel())) for i in range(c0_norm.shape[0])]
            static_nmi = float(np.mean(nmi_list))

            scores_orig = _score_images(f0_proj, valid_x_start=0)
            norm_score_orig = float(np.mean(scores_orig[norm_idx]))
            # Fixed threshold at 95%-TPR on original anomalous test set
            thr_95tpr = float(np.quantile(scores_orig[anom_idx], 0.05))
            fpr_orig = float(np.mean(scores_orig[norm_idx] >= thr_95tpr))

            for st in shift_tags:
                if (ds_name, cat, pn, st) in done:
                    continue
                fst_proj = projs[pn].apply(shift_feats[st])
                norm_fst = fst_proj[norm_idx]
                cst_norm = _assign_clusters(norm_fst)  # [N_norm, 32, 32]

                # Inverse-align physical patches on valid interior overlap
                if st == "Shift-0p":
                    agree_pct = 100.0
                    ari_val = 1.0
                    valid_px_x = 0
                elif st == "Rot-90":
                    # Image rotated 90 deg CW -> rotate cluster grid 90 deg CCW (k=+1) to align!
                    cst_aligned = np.rot90(cst_norm, k=1, axes=(1, 2))
                    agree_pct = float(np.mean(cst_aligned == c0_norm)) * 100.0
                    ari_val = float(
                        np.mean([adjusted_rand_score(c0_norm[i].ravel(), cst_aligned[i].ravel()) for i in range(c0_norm.shape[0])])
                    )
                    valid_px_x = 0
                else:
                    delta_p = int(st.split("-")[1].replace("p", ""))
                    # Physical pixel at col x in orig moved to col x + delta_p in shifted
                    orig_ov = c0_norm[:, :, : 32 - delta_p]
                    sh_ov = cst_norm[:, :, delta_p:]
                    agree_pct = float(np.mean(sh_ov == orig_ov)) * 100.0
                    ari_val = float(
                        np.mean([adjusted_rand_score(orig_ov[i].ravel(), sh_ov[i].ravel()) for i in range(c0_norm.shape[0])])
                    )
                    valid_px_x = delta_p * 16

                scores_st = _score_images(fst_proj, valid_x_start=valid_px_x)
                norm_score_st = float(np.mean(scores_st[norm_idx]))
                drift_pct = (norm_score_st - norm_score_orig) / max(norm_score_orig, 1e-12) * 100.0
                fpr_st = float(np.mean(scores_st[norm_idx] >= thr_95tpr))
                auroc_st = float(roc_auc_score(img_labels, scores_st))

                append_csv(
                    mod2_csv,
                    MOD2_COLS,
                    {
                        "regime": regime,
                        "dataset": ds_name,
                        "category": cat,
                        "projection": pn,
                        "shift_tag": st,
                        "spatial_nmi": static_nmi,
                        "r2_pos": r2_pos,
                        "cluster_agreement": agree_pct,
                        "cluster_ari": ari_val,
                        "normal_score_orig": norm_score_orig,
                        "normal_score_shifted": norm_score_st,
                        "score_drift_pct": drift_pct,
                        "fpr_at_95tpr_orig": fpr_orig,
                        "fpr_at_95tpr_shifted": fpr_st,
                        "full_i_auroc": auroc_st,
                    },
                )
                done.add((ds_name, cat, pn, st))

            print(
                f"    {pn:22s} | NMI={static_nmi:.3f}, R2_pos={r2_pos:.3f} | "
                f"0p I={roc_auc_score(img_labels, scores_orig)*100:.2f} | "
                f"FPR@95TPR(0p)={fpr_orig*100:.1f}%"
            )

        print(f"  --> {ds_name}/{cat} finished in {time.perf_counter()-t_cat:.1f}s")

    print(f"[Module 2 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    return pd.read_csv(mod2_csv)


# ==============================================================================
# Module 3: 36-Category Training-Only Geometric Predictor Study + Transistor k x M
# ==============================================================================
@torch.no_grad()
def run_module3(
    extractor: FeatureExtractor,
    proj_ours: ProjectionOperator,
    layers: List[int],
    ds_paths: Dict[str, str],
    seeds: List[int],
    image_res: int,
    aug_count: int,
    batch_size: int,
    mod3_raw_csv: Path,
    mod3_phase_csv: Path,
    mod3_tr_csv: Path,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 88)
    print(">>> MODULE 3: 36-Category Training-Only Geometric Predictors + Transistor k x M")
    print("=" * 88)

    done3 = set()
    if mod3_raw_csv.exists():
        df3 = pd.read_csv(mod3_raw_csv)
        done3 = {(str(r["dataset"]), str(r["category"]), int(r["seed"]), int(r["num_clusters"])) for _, r in df3.iterrows()}

    # 1. Run remaining 9 categories: MPDD (6) + BTAD (3) (MVTec-AD 15 + VisA 12 already logged in Module 1!)
    extra_specs = [
        ("mpdd", REPO_ROOT / "datasets" / "MPDD"),
        ("btad", REPO_ROOT / "datasets" / "btad"),
    ]
    t_all = time.perf_counter()
    for ds_key, ds_root in extra_specs:
        cats = []
        for d in sorted(ds_root.iterdir()):
            if not d.is_dir() or d.name.startswith("."):
                continue
            ad = StandardExtraDatasetAdapter(ds_key, ds_root, d.name)
            if len(ad.get_train_paths()) > 0 and len(ad.get_test_items()) > 0:
                cats.append(d.name)

        for idx_c, cat in enumerate(cats, 1):
            needed_seeds = [sd for sd in seeds if any((ds_key, cat, sd, m) not in done3 for m in (1, 12))]
            if not needed_seeds:
                print(f"  [{idx_c}/{len(cats)}] {ds_key}/{cat}: completed, skipping.")
                continue

            t_cat = time.perf_counter()
            adapter = StandardExtraDatasetAdapter(ds_key, ds_root, cat)
            te_data = load_or_extract_extra_test(
                extractor, adapter, image_res, layers, batch_size, device, EXTRA_CACHE_DIR
            )
            evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
            te_p = proj_ours.apply(te_data["test_raw_t"])

            for sd in needed_seeds:
                tr_np, _ = extract_train_kshot(
                    extractor, adapter.get_train_paths(), cat, 1, sd, image_res, layers, aug_count, batch_size
                )
                tr_p = proj_ours.apply(torch.from_numpy(tr_np))
                for m_cl in (1, 12):
                    if (ds_key, cat, sd, m_cl) in done3:
                        continue
                    met, mf = fit_and_eval_strict_gaussian(
                        tr_p, te_p, m_cl, sd, image_res, evaluator, device
                    )
                    geom = compute_training_geometric_predictors(tr_p, mf, seed=sd)
                    append_csv(
                        mod3_raw_csv,
                        MOD3_RAW_COLS,
                        {
                            "dataset": ds_key,
                            "category": cat,
                            "seed": sd,
                            "num_clusters": m_cl,
                            **met,
                            **geom,
                        },
                    )
                    done3.add((ds_key, cat, sd, m_cl))

            print(f"  [{idx_c}/{len(cats)}] {ds_key}/{cat} (seeds={needed_seeds}) done in {time.perf_counter()-t_cat:.1f}s")

    # 2. Extra Transistor k in {1, 2, 4} x M in {1, 4, 8, 12} x 5 seeds
    done_tr = set()
    if mod3_tr_csv.exists():
        dft = pd.read_csv(mod3_tr_csv)
        done_tr = {(int(r["k_shot"]), int(r["seed"]), int(r["num_clusters"])) for _, r in dft.iterrows()}

    tr_jobs = [(k, sd) for k in (1, 2, 4) for sd in seeds if any((k, sd, m) not in done_tr for m in (1, 4, 8, 12))]
    if tr_jobs:
        print("\n  [Transistor k x M sweep] Running k in {1,2,4} x M in {1,4,8,12} x 5 seeds...")
        ds_root = ds_paths["mvtec_ad"]
        handler = get_dataset_handler("mvtec_ad", ds_root, "transistor")
        te_data = load_or_extract_test_features(
            extractor, "mvtec_ad", ds_root, "transistor", image_res, layers, batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR
        )
        evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
        te_p = proj_ours.apply(te_data["test_raw_t"])

        for k_shot, sd in tr_jobs:
            tr_np, _ = extract_train_kshot(
                extractor, handler.get_train_paths(), "transistor", k_shot, sd, image_res, layers, aug_count, batch_size
            )
            tr_p = proj_ours.apply(torch.from_numpy(tr_np))
            for m_cl in (1, 4, 8, 12):
                if (k_shot, sd, m_cl) in done_tr:
                    continue
                met, mf = fit_and_eval_strict_gaussian(tr_p, te_p, m_cl, sd, image_res, evaluator, device)
                geom = compute_training_geometric_predictors(tr_p, mf, seed=sd)
                append_csv(
                    mod3_tr_csv,
                    MOD3_TR_COLS,
                    {
                        "k_shot": k_shot,
                        "seed": sd,
                        "num_clusters": m_cl,
                        **met,
                        "kappa_med": geom["kappa_med"],
                        "kappa_min": geom["kappa_min"],
                        "rho_var": geom["rho_var"],
                    },
                )
                done_tr.add((k_shot, sd, m_cl))

    # 3. Aggregate 36-category Phase Diagram CSV
    df_all = pd.read_csv(mod3_raw_csv)
    df1 = df_all[df_all["num_clusters"] == 1].groupby(["dataset", "category"]).mean(numeric_only=True).reset_index()
    df12 = df_all[df_all["num_clusters"] == 12].groupby(["dataset", "category"]).mean(numeric_only=True).reset_index()
    merged = pd.merge(df1, df12, on=["dataset", "category"], suffixes=("_M1", "_M12"))
    merged["delta_loc_I"] = (merged["I-AUROC_M12"] - merged["I-AUROC_M1"]) * 100.0
    merged["delta_loc_P"] = (merged["P-AUROC_M12"] - merged["P-AUROC_M1"]) * 100.0
    merged["delta_loc_PRO"] = (merged["PRO_M12"] - merged["PRO_M1"]) * 100.0
    merged["delta_loc_Comp"] = (merged["Composite_M12"] - merged["Composite_M1"]) * 100.0

    phase_cols = [
        "dataset",
        "category",
        "I-AUROC_M1",
        "I-AUROC_M12",
        "delta_loc_I",
        "PRO_M1",
        "PRO_M12",
        "delta_loc_PRO",
        "Composite_M1",
        "Composite_M12",
        "delta_loc_Comp",
        "rho_var_M12",
        "d_cent_M12",
        "silhouette_M12",
        "kappa_med_M12",
        "kappa_min_M12",
    ]
    phase_df = merged[phase_cols].rename(
        columns={
            "rho_var_M12": "rho_var",
            "d_cent_M12": "d_cent",
            "silhouette_M12": "silhouette",
            "kappa_med_M12": "kappa_med",
            "kappa_min_M12": "kappa_min",
        }
    )
    phase_df = phase_df.sort_values("delta_loc_Comp", ascending=False).reset_index(drop=True)
    phase_df.to_csv(mod3_phase_csv, index=False, float_format="%.6f")
    print(f"[Module 3 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min | Phase CSV: {mod3_phase_csv}")
    return phase_df, pd.read_csv(mod3_tr_csv)


# ==============================================================================
# Report Generator
# ==============================================================================
def write_full_report(
    grassmann: Dict[str, Any],
    df_mod1: pd.DataFrame,
    df_mod2: pd.DataFrame,
    df_phase: pd.DataFrame,
    df_tr: pd.DataFrame,
    report_path: Path,
) -> None:
    lines: List[str] = []
    lines.append("# IEEE TIP 一体化机理验证报告：位置偏置破坏边界与局部流形生效判据")
    lines.append("")
    lines.append(
        "*(Backbone: `dinov3_vitl16 @ 512px`, `layers=[13..19]`, 严格统一估计器 `tau=0.95, r_max=192, shrinkage='oas', dof_norm=False` 与后处理 `gaussian sigma=4`)*"
    )
    lines.append("")

    # ==================== MODULE 1 ====================
    lines.append("## 一、模块 1：严格同秩、同后处理 `4 种投影 × 2 种 PCA` 5-Seed 消融（All 27 类，1-shot）")
    lines.append("")

    lines.append("### 1.1 32 维位置子空间 Grassmann 主夹角重叠度与能量占比")
    lines.append("")
    gn = grassmann["noise_vs_ours"]
    gr = grassmann["rand_vs_ours"]
    lines.append("| 子空间对 | Mean $\\cos\\theta_i$ | Median $\\cos\\theta_i$ | Top-8 Mean $\\cos\\theta_i$ | RMS $\\cos\\theta_i$ | Min / Max $\\cos\\theta_i$ | Mean Angle (°) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    lines.append(
        f"| **`INSID3-Noise (s=32)` vs `Ours-LowFreq (s=32)`** | **{gn['mean_cos']:.4f}** | {gn['median_cos']:.4f} | "
        f"**{gn['top8_mean_cos']:.4f}** | **{gn['rms_cos']:.4f}** | {gn['min_cos']:.4f} / {gn['max_cos']:.4f} | {gn['mean_angle_deg']:.2f}° |"
    )
    lines.append(
        f"| `Rand-Proj (s=32)` vs `Ours-LowFreq (s=32)` (随机对照) | {gr['mean_cos']:.4f} | {gr['median_cos']:.4f} | "
        f"{gr['top8_mean_cos']:.4f} | {gr['rms_cos']:.4f} | {gr['min_cos']:.4f} / {gr['max_cos']:.4f} | {gr['mean_angle_deg']:.2f}° |"
    )
    lines.append("")
    lines.append(
        f"- 探针前 32 维累计奇异值能量：`Ours-LowFreq` = **`{grassmann['ours_s32_energy_pct']:.2f}%`**，`INSID3-Noise` = **`{grassmann['noise_s32_energy_pct']:.2f}%`**。"
    )
    lines.append("")

    # 1.2 Full 4x2 Table (All-27, MVTec-15, VisA-12)
    proj_order = ["No-Proj (s=0)", "Rand-Proj (s=32)", "INSID3-Noise (s=32)", "Ours-LowFreq (s=32)"]
    lines.append("### 1.2 严格同秩 `4 × 2` 5-Seed 均值 ± 标准差对比（All-27 / MVTec-15 / VisA-12）")
    lines.append("")

    def _ms(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        sm = sub.groupby("seed")[col].mean() * 100.0
        return float(sm.mean()), (float(sm.std(ddof=1)) if len(sm) > 1 else 0.0)

    for scope_lbl, sdf in [
        ("All 27 Categories", df_mod1),
        ("MVTec-AD (15 Categories)", df_mod1[df_mod1["dataset"] == "mvtec_ad"]),
        ("VisA (12 Categories)", df_mod1[df_mod1["dataset"] == "visa"]),
    ]:
        lines.append(f"#### {scope_lbl}")
        lines.append("")
        lines.append("| Projection | Model (`M`) | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | **Composite (%)** | Δ Local (M12 − M1) Comp |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for pn in proj_order:
            s1 = sdf[(sdf["projection"] == pn) & (sdf["num_clusters"] == 1)]
            s12 = sdf[(sdf["projection"] == pn) & (sdf["num_clusters"] == 12)]
            c1_mu = _ms(s1, "Composite")[0]
            c12_mu = _ms(s12, "Composite")[0]
            for m_cl, s_cur in [(1, s1), (12, s12)]:
                cells = [f"{_ms(s_cur, col)[0]:.2f} ± {_ms(s_cur, col)[1]:.2f}" for col in ("I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite")]
                d_str = f"**{c12_mu - c1_mu:+.2f}**" if m_cl == 12 else "—"
                lines.append(f"| **{pn}** | `M={m_cl}` | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | **{cells[4]}** | {d_str} |")
        lines.append("")

    # 1.3 Per-seed 2x2 synergy interaction Delta_syn + 95% CI + p-value
    lines.append("### 1.3 严格同秩下的逐种子 $2\\times 2$ 交互项 $\\Delta_{\\text{syn}}$（5-Seed 均值、配对 95% CI 与 $p$ 值）")
    lines.append("")
    lines.append("$$\\Delta_{\\text{syn}}(s) = (\\text{Local}_{\\text{proj}} - \\text{Global}_{\\text{proj}}) - (\\text{Local}_{\\text{No-Proj}} - \\text{Global}_{\\text{No-Proj}})$$")
    lines.append("")
    lines.append("| Projection vs `No-Proj` | Metric | seed=0 | seed=1 | seed=2 | seed=3 | seed=4 | **Mean ± Std (%)** | **Paired 95% CI (%)** | **$p$-value** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    t_crit = float(stats.t.ppf(0.975, df=4))
    seed_syn_store: Dict[Tuple[str, str], np.ndarray] = {}
    for pn in ("Rand-Proj (s=32)", "INSID3-Noise (s=32)", "Ours-LowFreq (s=32)"):
        for col in ("I-AUROC", "PRO", "Composite"):
            vals = []
            for sd in (0, 1, 2, 3, 4):
                def _v(p_k: str, m_k: int) -> float:
                    return float(
                        df_mod1[(df_mod1["seed"] == sd) & (df_mod1["projection"] == p_k) & (df_mod1["num_clusters"] == m_k)][col].mean()
                    ) * 100.0
                syn = (_v(pn, 12) - _v(pn, 1)) - (_v("No-Proj (s=0)", 12) - _v("No-Proj (s=0)", 1))
                vals.append(syn)
            arr = np.array(vals, dtype=np.float64)
            seed_syn_store[(pn, col)] = arr
            mu = float(np.mean(arr))
            std = float(np.std(arr, ddof=1))
            ci_half = t_crit * std / np.sqrt(len(arr))
            _, pval = stats.ttest_1samp(arr, 0.0)
            lines.append(
                f"| **{pn}** | `{col}` | " + " | ".join(f"{v:+.2f}" for v in arr) +
                f" | **{mu:+.2f} ± {std:.2f}** | `[{mu-ci_half:+.2f}, {mu+ci_half:+.2f}]` | `{pval:.2e}` |"
            )
    lines.append("")

    # Paired comparison: Ours-LowFreq (M=12) vs INSID3-Noise (M=12)
    lines.append("#### 配对检验：`Ours-LowFreq (M=12)` vs `INSID3-Noise (M=12)`（All-27，5-Seed）")
    lines.append("")
    for col in ("I-AUROC", "PRO", "Composite"):
        diffs = []
        for sd in (0, 1, 2, 3, 4):
            v_o = float(df_mod1[(df_mod1["seed"] == sd) & (df_mod1["projection"] == "Ours-LowFreq (s=32)") & (df_mod1["num_clusters"] == 12)][col].mean()) * 100.0
            v_n = float(df_mod1[(df_mod1["seed"] == sd) & (df_mod1["projection"] == "INSID3-Noise (s=32)") & (df_mod1["num_clusters"] == 12)][col].mean()) * 100.0
            diffs.append(v_o - v_n)
        arr = np.array(diffs)
        mu, sd_v = float(arr.mean()), float(arr.std(ddof=1))
        ci = t_crit * sd_v / np.sqrt(len(arr))
        _, pv = stats.ttest_1samp(arr, 0.0)
        lines.append(f"- **`{col}`**：Δ(`Ours` − `INSID3-Noise`) = **`{mu:+.2f} ± {sd_v:.2f}%`**, 95% CI `[{mu-ci:+.2f}, {mu+ci:+.2f}]`, $p = {pv:.4f}$")
    lines.append("")

    # ==================== MODULE 2 ====================
    lines.append("## 二、模块 2：三象限受控姿态反事实实验（`M=12`, 1-shot `seed=0`）")
    lines.append("")

    lines.append("### 2.1 静态空间位置依赖度（`Spatial-NMI` 与线性坐标可预测度 $R^2_{\\text{pos}}$）")
    lines.append("")
    lines.append("| Regime | Category | `No-Proj` (NMI / $R^2$) | `Rand-Proj` (NMI / $R^2$) | `INSID3-Noise` (NMI / $R^2$) | **`Ours-LowFreq` (NMI / $R^2$)** |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    df_m2_0 = df_mod2[df_mod2["shift_tag"] == "Shift-0p"]
    for _, r_grp in df_m2_0[["regime", "dataset", "category"]].drop_duplicates().iterrows():
        cells = []
        for pn in proj_order:
            s = df_m2_0[(df_m2_0["category"] == r_grp["category"]) & (df_m2_0["projection"] == pn)].iloc[0]
            cells.append(f"{s['spatial_nmi']:.3f} / {s['r2_pos']:.3f}")
        lines.append(f"| {r_grp['regime']} | `{r_grp['dataset']}/{r_grp['category']}` | {cells[0]} | {cells[1]} | {cells[2]} | **{cells[3]}** |")
    lines.append("")

    lines.append("### 2.2 关键反事实反转曲线：`transistor`（严格对齐）vs `carpet/wood`（平稳纹理）vs `pcb1/hazelnut/cable`（非平稳多部件）")
    lines.append("")
    lines.append("*(每格显示 `Agreement% / ARI / ΔScore% / FPR@95%TPR / I-AUROC%`)*")
    lines.append("")

    # Dedicated clean summary table for Transistor I-AUROC & FPR crossover
    lines.append("#### (a) `mvtec_ad/transistor` 全测试集 I-AUROC (%) & 正常图 FPR@95%TPR (%) 随空间错位 $\\Delta$ 反转曲线")
    lines.append("")
    lines.append("| Projection | $\\Delta=0$ (Aligned) | $\\Delta=2$ (`32px`) | $\\Delta=4$ (`64px`) | $\\Delta=8$ (`128px`) | `Rot-90°` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    df_tr2 = df_mod2[df_mod2["category"] == "transistor"]
    for pn in proj_order:
        cells = []
        for st in ("Shift-0p", "Shift-2p", "Shift-4p", "Shift-8p", "Rot-90"):
            s = df_tr2[(df_tr2["projection"] == pn) & (df_tr2["shift_tag"] == st)].iloc[0]
            cells.append(f"I:**{s['full_i_auroc']*100:.2f}** / FPR:{s['fpr_at_95tpr_shifted']*100:.1f}% / ΔS:{s['score_drift_pct']:+.1f}%")
        lines.append(f"| **{pn}** | " + " | ".join(cells) + " |")
    lines.append("")

    # Regime-aggregated comparison at Shift-4p (64px) and Rot-90
    lines.append("#### (b) 三大几何象限在 $\\Delta=4$ (`64px`) 平移与 `Rot-90°` 下的机制对比（`Agreement% / ARI / ΔScore% / FPR变化 / I-AUROC%`）")
    lines.append("")
    lines.append("| Regime | Shift | `No-Proj (s=0)` | `INSID3-Noise (s=32)` | **`Ours-LowFreq (s=32)`** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for reg in ("Non-Stationary Multi-Part", "Stationary Texture", "Strictly Aligned Object"):
        for st in ("Shift-4p", "Rot-90"):
            cells = []
            for pn in ("No-Proj (s=0)", "INSID3-Noise (s=32)", "Ours-LowFreq (s=32)"):
                sub = df_mod2[(df_mod2["regime"] == reg) & (df_mod2["shift_tag"] == st) & (df_mod2["projection"] == pn)]
                cells.append(
                    f"Agr:{sub['cluster_agreement'].mean():.1f}% · ARI:{sub['cluster_ari'].mean():.2f} · "
                    f"ΔS:{sub['score_drift_pct'].mean():+.1f}% · FPR:{sub['fpr_at_95tpr_orig'].mean()*100:.1f}%→{sub['fpr_at_95tpr_shifted'].mean()*100:.1f}% · "
                    f"I:**{sub['full_i_auroc'].mean()*100:.2f}**"
                )
            lines.append(f"| **{reg}** | `{st}` | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    # ==================== MODULE 3 ====================
    lines.append("## 三、模块 3：全 36 类（MVTec-15 + VisA-12 + MPDD-6 + BTAD-3）训练期零泄漏几何判据分析")
    lines.append("")

    # 3.1 Summary of M=1 vs M=12 across all 4 datasets (36 cats)
    lines.append("### 3.1 四大工业基准 36 类严格同秩 `Global (M=1)` vs `Local (M=12)` 5-Seed 汇总")
    lines.append("")
    lines.append("| Dataset (#Cats) | M=1 I-AUROC | M=12 I-AUROC | **Δ I-AUROC** | M=1 PRO | M=12 PRO | **Δ PRO** | M=1 Comp | M=12 Comp | **Δ Comp** |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lbl, sub in [
        ("MVTec-AD (15)", df_phase[df_phase["dataset"] == "mvtec_ad"]),
        ("VisA (12)", df_phase[df_phase["dataset"] == "visa"]),
        ("MPDD (6)", df_phase[df_phase["dataset"] == "mpdd"]),
        ("BTAD (3)", df_phase[df_phase["dataset"] == "btad"]),
        ("**All 36 Structural Cats**", df_phase),
    ]:
        lines.append(
            f"| {lbl} | {sub['I-AUROC_M1'].mean()*100:.2f} | {sub['I-AUROC_M12'].mean()*100:.2f} | **{sub['delta_loc_I'].mean():+.2f}** | "
            f"{sub['PRO_M1'].mean()*100:.2f} | {sub['PRO_M12'].mean()*100:.2f} | **{sub['delta_loc_PRO'].mean():+.2f}** | "
            f"{sub['Composite_M1'].mean()*100:.2f} | {sub['Composite_M12'].mean()*100:.2f} | **{sub['delta_loc_Comp'].mean():+.2f}** |"
        )
    lines.append("")

    # 3.2 Spearman rank correlations across all 36 categories
    lines.append("### 3.2 训练期零泄漏几何判据 vs. 真实局部净增益 Spearman 秩相关性（$N = 36$ 类）")
    lines.append("")
    lines.append("| Training-Only Predictor (Zero Test Leakage) | vs. $\\Delta_{\\text{loc}}^{\\text{Comp}}$ ($\\rho_s$ / $p$) | vs. $\\Delta_{\\text{loc}}^{\\text{PRO}}$ ($\\rho_s$ / $p$) | vs. $\\Delta_{\\text{loc}}^{\\text{I}}$ ($\\rho_s$ / $p$) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for pred_col, pred_lbl in [
        ("rho_var", "簇间方差缩减率 $\\rho_{\\text{var}}$"),
        ("d_cent", "簇中心余弦离散度 $D_{\\text{cent}}$"),
        ("silhouette", "训练集余弦 Silhouette Score"),
        ("kappa_med", "单簇样本维数比中位数 $\\kappa_{\\text{med}}$"),
        ("kappa_min", "最小单簇样本维数比 $\\kappa_{\\min}$"),
    ]:
        cells = []
        for tgt in ("delta_loc_Comp", "delta_loc_PRO", "delta_loc_I"):
            r_s, p_v = stats.spearmanr(df_phase[pred_col], df_phase[tgt])
            sig = " *" if p_v < 0.05 else ""
            sig = " **" if p_v < 0.01 else sig
            cells.append(f"**{r_s:+.4f}** (`p={p_v:.4f}`){sig}")
        lines.append(f"| {pred_lbl} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    # 3.3 Tertile bucketing by rho_var and d_cent
    lines.append("### 3.3 按训练期多模态度三分位分桶（高/中/低各 12 类）的平均局部增益")
    lines.append("")
    for pred_col, pred_name in [("rho_var", "$\\rho_{\\text{var}}$"), ("d_cent", "$D_{\\text{cent}}$")]:
        df_s = df_phase.sort_values(pred_col, ascending=False).reset_index(drop=True)
        n_t = len(df_s) // 3
        top_g = df_s.iloc[:n_t]
        mid_g = df_s.iloc[n_t : 2 * n_t]
        bot_g = df_s.iloc[2 * n_t :]
        lines.append(f"#### 按 {pred_name} 分桶")
        lines.append("")
        lines.append(f"| Bucket (12 Cats) | {pred_name} Range | Mean $\\Delta_{{\\text{{loc}}}}^{{\\text{{I}}}}$ (%) | Mean $\\Delta_{{\\text{{loc}}}}^{{\\text{{PRO}}}}$ (%) | **Mean $\\Delta_{{\\text{{loc}}}}^{{\\text{{Comp}}}}$ (%)** | Win Rate (Comp ≥ 0) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for b_lbl, bg in [("Top Tertile (High Multimodality)", top_g), ("Middle Tertile", mid_g), ("Bottom Tertile (Low Multimodality)", bot_g)]:
            wr = int((bg["delta_loc_Comp"] >= -1e-6).sum())
            lines.append(
                f"| **{b_lbl}** | `{bg[pred_col].min():.3f} – {bg[pred_col].max():.3f}` | "
                f"{bg['delta_loc_I'].mean():+.2f} | {bg['delta_loc_PRO'].mean():+.2f} | "
                f"**{bg['delta_loc_Comp'].mean():+.2f}** | {wr} / {len(bg)} |"
            )
        lines.append("")

    # 3.4 Transistor k x M sample-sufficiency table
    lines.append("### 3.4 `mvtec_ad/transistor` 样本充分性验证（无旋转增强，`k ∈ {1, 2, 4}` × `M ∈ {1, 4, 8, 12}`，5-Seed）")
    lines.append("")
    lines.append("| Shot (`N_ref`) | `M=1` (I / Comp / $\\kappa_{\\text{med}}$) | `M=4` (I / Comp / $\\kappa_{\\text{med}}$) | `M=8` (I / Comp / $\\kappa_{\\text{med}}$) | `M=12` (I / Comp / $\\kappa_{\\text{med}}$) | Best `M` (Comp) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for k_s in (1, 2, 4):
        cells = []
        best_m, best_c = -1, -1.0
        for m_c in (1, 4, 8, 12):
            sub = df_tr[(df_tr["k_shot"] == k_s) & (df_tr["num_clusters"] == m_c)]
            i_mu = sub["I-AUROC"].mean() * 100.0
            c_mu = sub["Composite"].mean() * 100.0
            km = sub["kappa_med"].mean()
            cells.append(f"{i_mu:.2f} / **{c_mu:.2f}** / `{km:.2f}`")
            if c_mu > best_c:
                best_c = c_mu
                best_m = m_c
        lines.append(f"| **{k_s}-shot** (`{k_s*1024}`) | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | **`M={best_m}`** ({best_c:.2f}%) |")
    lines.append("")

    # 3.5 Top & Bottom categories preview
    lines.append("### 3.5 全 36 类逐类局部净增益与训练期几何特征总表（按 $\\Delta_{\\text{loc}}^{\\text{Comp}}$ 降序）")
    lines.append("")
    lines.append("| Dataset | Category | $\\rho_{\\text{var}}$ | $D_{\\text{cent}}$ | Silh | $\\kappa_{\\text{med}}$ | $\\Delta_{\\text{loc}}^{\\text{I}}$ (%) | $\\Delta_{\\text{loc}}^{\\text{PRO}}$ (%) | **$\\Delta_{\\text{loc}}^{\\text{Comp}}$ (%)** |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, r in df_phase.iterrows():
        lines.append(
            f"| {r['dataset']} | `{r['category']}` | {r['rho_var']:.3f} | {r['d_cent']:.3f} | {r['silhouette']:.3f} | "
            f"{r['kappa_med']:.2f} | {r['delta_loc_I']:+.2f} | {r['delta_loc_PRO']:+.2f} | **{r['delta_loc_Comp']:+.2f}** |"
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Report] Saved Unified TIP Mechanism Study Report to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified IEEE TIP Mechanism Study (Modules 1, 2, 3).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TIP Mechanism Study] Using device: {device}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    projs, grassmann = build_four_projections(extractor, layers, args.image_res, device)
    print(
        f"[Grassmann] INSID3-Noise vs Ours-LowFreq (s=32): "
        f"mean_cos={grassmann['noise_vs_ours']['mean_cos']:.4f}, "
        f"rms_cos={grassmann['noise_vs_ours']['rms_cos']:.4f}, "
        f"top8_mean_cos={grassmann['noise_vs_ours']['top8_mean_cos']:.4f}"
    )

    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    mod1_csv = REPO_ROOT / "results" / "tip_mod1_4x2_5seed_raw.csv"
    mod2_csv = REPO_ROOT / "results" / "tip_mod2_counterfactual_raw.csv"
    mod3_raw_csv = REPO_ROOT / "results" / "tip_mod3_36cats_5seed_raw.csv"
    mod3_phase_csv = REPO_ROOT / "results" / "tip_mod3_phase_diagram_36cats.csv"
    mod3_tr_csv = REPO_ROOT / "results" / "tip_mod3_transistor_km_raw.csv"
    report_path = REPO_ROOT / "results" / "tip_mechanism_study_report.md"

    df_mod1 = run_module1(
        extractor, projs, layers, ds_paths, args.seeds, args.image_res, args.aug_count, args.extract_batch_size,
        mod1_csv, mod3_raw_csv, device,
    )
    df_mod2 = run_module2(
        extractor, projs, layers, ds_paths, args.image_res, args.aug_count, args.extract_batch_size,
        mod2_csv, device,
    )
    df_phase, df_tr = run_module3(
        extractor, projs["Ours-LowFreq (s=32)"], layers, ds_paths, args.seeds,
        args.image_res, args.aug_count, args.extract_batch_size,
        mod3_raw_csv, mod3_phase_csv, mod3_tr_csv, device,
    )
    write_full_report(grassmann, df_mod1, df_mod2, df_phase, df_tr, report_path)


if __name__ == "__main__":
    main()
