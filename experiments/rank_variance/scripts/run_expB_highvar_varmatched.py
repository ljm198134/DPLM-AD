#!/usr/bin/env python3
"""
Experiment B: High-Variance Principal Direction Removal (Reference-PCA-32) and
Variance-Matched Control (Variance-Matched-32), strictly aligned to Table II(b)
(`results/tip_mod1_4x2_5seed_raw.csv`).

Strictly reuses all 1,080 baseline rows (No-Proj, Rand-Proj-32, INSID3-Noise-32,
Ours-LowFreq-32) from `results/tip_mod1_4x2_5seed_raw.csv` (verified 0.0 diff vs
reference/B_table_IIb_baselines.csv).

Runs a gate check on visa/candle and mvtec_ad/transistor (seed=0, M in {1,12}) first,
then evaluates ONLY the 540 new cells (Reference-PCA-32: 270, Variance-Matched-32: 270)
and computes full subspace diagnostics & actual fitted ranks across all 6 projections
on the exact same reference feature matrix X per (dataset, category, seed).

Supports --resume and --summary_only modes; writes strictly inside output/DPLM_AD_FixedRank_Variance_20261222/.
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

OUT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = OUT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.manifold import LocalRiemannianManifold
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    NO_AUG_CATEGORIES,
    FastExactEvaluator,
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    extract_train_kshot,
    load_or_extract_test_features,
)
from scripts.run_tip_mechanism_study import (
    ProjectionOperator,
    build_four_projections,
    fit_and_eval_strict_gaussian,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.data.datasets import get_dataset_handler

S_REMOVE = 32
PROJ_REFPCA = "Reference-PCA-32"
PROJ_VARMATCH = "Variance-Matched-32"

B_NEW_COLS = [
    "dataset", "category", "seed", "projection", "num_clusters",
    "source_type", "source_file", "base_source",
    "I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR", "PRO", "Composite",
    "actual_mean_rank", "actual_total_rank", "M_eff",
]

B_DIAG_COLS = [
    "dataset", "category", "seed", "projection", "base_source",
    "N_ref", "n_views", "removed_dim",
    "e_Q_centered_var_removed", "e_B_target", "var_match_err_vs_B_pp",
    "uncentered_energy_removed", "mean_vector_energy_removed",
    "spatial_mean_grid_var_removed", "spatial_grid_note",
    "overlap_with_B_frob", "principal_cos_mean", "principal_cos_top8",
    "principal_cos_max", "principal_cos_min",
    "orthogonality_err_Q", "orthogonality_err_Qperp", "orthogonality_err_cross",
    "t_raw", "t_clipped", "e_U_top32", "e_V_bot32",
    "eig_gap_32_33", "eig_gap_992_993", "near_zero_or_deg_flag",
    "actual_rank_M1", "actual_mean_rank_M12", "actual_total_rank_M12",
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


def canonicalize_eigenvector_signs(w: torch.Tensor) -> torch.Tensor:
    """Fix deterministic column sign convention: entry with largest abs value is positive."""
    idx = w.abs().argmax(dim=0)
    signs = torch.sign(w[idx, torch.arange(w.shape[1], device=w.device)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return w * signs.unsqueeze(0)


@torch.no_grad()
def build_refpca_and_varmatched_bases(
    x_raw_64: torch.Tensor,
    b_ours_64: torch.Tensor,
    s: int = S_REMOVE,
) -> Tuple[Dict[str, Tuple[torch.Tensor, torch.Tensor]], Dict[str, Any]]:
    """
    Construct deterministic FP64 orthonormal bases for:
      1. Reference-PCA-32: U = top-s eigenvectors of centered ref covariance C, U_perp = W[:, s:]
      2. Variance-Matched-32: Q = sqrt(t) U + sqrt(1-t) V, Q_perp = [sqrt(1-t) U - sqrt(t) V, W[:, s:D-s]]
         where V = bottom-s eigenvectors of C, so U^T C V = 0 => Q^T Q = I, Q_perp^T Q_perp = I,
         Q^T Q_perp = 0, and e(Q) = tr(Q^T C Q)/tr(C) == e(B) identically.
    Uses ONLY reference features X and the scalar e(B); zero test leakage.
    """
    n_tok, d = x_raw_64.shape
    mu = x_raw_64.mean(dim=0, keepdim=True)
    xc = x_raw_64 - mu
    cov = (xc.T @ xc) / float(max(n_tok - 1, 1))
    cov = 0.5 * (cov + cov.T)
    tr_c = float(torch.trace(cov).item())

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.flip(0)          # descending: lambda_1 >= ... >= lambda_D
    w = canonicalize_eigenvector_signs(evecs.flip(1))  # [D, D]

    u = w[:, :s].contiguous()          # top-32
    w_mid = w[:, s : d - s].contiguous()  # middle 960
    v = w[:, d - s :].contiguous()     # bottom-32

    # Reference-PCA-32 complement
    u_perp = w[:, s:].contiguous()     # [D, D-s]

    # Centered variance fractions
    e_b = float(torch.trace(b_ours_64.T @ cov @ b_ours_64).item()) / max(tr_c, 1e-30)
    e_u = float(evals[:s].sum().item()) / max(tr_c, 1e-30)
    e_v = float(evals[d - s :].sum().item()) / max(tr_c, 1e-30)
    denom = e_u - e_v

    gap_32_33 = float((evals[s - 1] - evals[s]).item())
    gap_992_993 = float((evals[d - s - 1] - evals[d - s]).item())

    deg_flag = 0
    if tr_c <= 1e-15 or abs(denom) <= 1e-15:
        deg_flag = 1
        t_raw = float("nan")
        t_clip = 0.5
    else:
        t_raw = (e_b - e_v) / denom
        if t_raw < -1e-9 or t_raw > 1.0 + 1e-9:
            deg_flag = 2
        t_clip = float(min(1.0, max(0.0, t_raw)))

    sq_t = math.sqrt(t_clip)
    sq_1mt = math.sqrt(1.0 - t_clip)
    q_vm = (sq_t * u + sq_1mt * v).contiguous()
    q_partner = (sq_1mt * u - sq_t * v).contiguous()
    q_vm_perp = torch.cat([q_partner, w_mid], dim=1).contiguous()  # [D, D-s]

    meta = {
        "cov": cov,
        "tr_c": tr_c,
        "mu": mu.squeeze(0),
        "e_b": e_b,
        "e_u": e_u,
        "e_v": e_v,
        "t_raw": t_raw,
        "t_clipped": t_clip,
        "eig_gap_32_33": gap_32_33,
        "eig_gap_992_993": gap_992_993,
        "near_zero_or_deg_flag": deg_flag,
    }
    return {PROJ_REFPCA: (u, u_perp), PROJ_VARMATCH: (q_vm, q_vm_perp)}, meta


@torch.no_grad()
def compute_projection_diagnostics(
    proj_name: str,
    base_source: str,
    q_rem_64: torch.Tensor,
    q_perp_64: torch.Tensor,
    x_raw_64: torch.Tensor,
    b_ours_64: torch.Tensor,
    meta: Dict[str, Any],
    n_views: int,
    cat: str,
    ds_name: str,
    sd: int,
    rank_m1: int,
    mean_rank_m12: float,
    total_rank_m12: int,
) -> Dict[str, Any]:
    """Compute all required subspace diagnostics on the exact same reference matrix X."""
    n_tok, d = x_raw_64.shape
    s_rem = int(q_rem_64.shape[1])
    cov = meta["cov"]
    tr_c = meta["tr_c"]
    mu = meta["mu"]
    e_b = meta["e_b"]

    # Spatial mean map across all N_views views (each 32x32=1024 patches)
    p_grid = 1024
    x_views = x_raw_64.reshape(n_views, p_grid, d)
    f_grid_mean = x_views.mean(dim=0)  # [1024, D]
    f_grid_c = f_grid_mean - f_grid_mean.mean(dim=0, keepdim=True)
    grid_tot_var = float((f_grid_c * f_grid_c).sum().item())
    uncent_tot = float((x_raw_64 * x_raw_64).sum().item())
    mean_tot = float((mu * mu).sum().item())

    grid_note = (
        f"Mean over {n_views} views (1 orig + {n_views - 1} rot) at 32x32 grid"
        if n_views > 1
        else "Single unrotated view (transistor: 1 view == its own 32x32 grid)"
    )

    if s_rem == 0:
        return {
            "dataset": ds_name, "category": cat, "seed": sd,
            "projection": proj_name, "base_source": base_source,
            "N_ref": n_tok, "n_views": n_views, "removed_dim": 0,
            "e_Q_centered_var_removed": 0.0, "e_B_target": e_b,
            "var_match_err_vs_B_pp": -e_b * 100.0,
            "uncentered_energy_removed": 0.0, "mean_vector_energy_removed": 0.0,
            "spatial_mean_grid_var_removed": 0.0, "spatial_grid_note": grid_note,
            "overlap_with_B_frob": "NA", "principal_cos_mean": "NA",
            "principal_cos_top8": "NA", "principal_cos_max": "NA", "principal_cos_min": "NA",
            "orthogonality_err_Q": 0.0, "orthogonality_err_Qperp": 0.0, "orthogonality_err_cross": 0.0,
            "t_raw": "NA", "t_clipped": "NA", "e_U_top32": meta["e_u"], "e_V_bot32": meta["e_v"],
            "eig_gap_32_33": meta["eig_gap_32_33"], "eig_gap_992_993": meta["eig_gap_992_993"],
            "near_zero_or_deg_flag": meta["near_zero_or_deg_flag"],
            "actual_rank_M1": rank_m1, "actual_mean_rank_M12": mean_rank_m12,
            "actual_total_rank_M12": total_rank_m12,
        }

    e_q = float(torch.trace(q_rem_64.T @ cov @ q_rem_64).item()) / max(tr_c, 1e-30)
    uncent_rem = float(((x_raw_64 @ q_rem_64) ** 2).sum().item()) / max(uncent_tot, 1e-30)
    mean_rem = float(((mu @ q_rem_64) ** 2).sum().item()) / max(mean_tot, 1e-30)
    grid_rem = (
        float(((f_grid_c @ q_rem_64) ** 2).sum().item()) / grid_tot_var
        if grid_tot_var > 1e-30
        else float("nan")
    )

    # Subspace overlap ||B^T Q||_F^2 / 32 and principal angle cosines
    btq = b_ours_64.T @ q_rem_64
    frob_overlap = float((btq * btq).sum().item()) / float(s_rem)
    sv = torch.linalg.svdvals(btq).clamp(0.0, 1.0).cpu().numpy()

    # Orthogonality verification
    eye_s = torch.eye(s_rem, dtype=torch.float64, device=q_rem_64.device)
    eye_p = torch.eye(d - s_rem, dtype=torch.float64, device=q_perp_64.device)
    err_q = float((q_rem_64.T @ q_rem_64 - eye_s).abs().max().item())
    err_qp = float((q_perp_64.T @ q_perp_64 - eye_p).abs().max().item())
    err_cross = float((q_rem_64.T @ q_perp_64).abs().max().item())

    return {
        "dataset": ds_name, "category": cat, "seed": sd,
        "projection": proj_name, "base_source": base_source,
        "N_ref": n_tok, "n_views": n_views, "removed_dim": s_rem,
        "e_Q_centered_var_removed": e_q, "e_B_target": e_b,
        "var_match_err_vs_B_pp": (e_q - e_b) * 100.0,
        "uncentered_energy_removed": uncent_rem, "mean_vector_energy_removed": mean_rem,
        "spatial_mean_grid_var_removed": grid_rem, "spatial_grid_note": grid_note,
        "overlap_with_B_frob": frob_overlap,
        "principal_cos_mean": float(np.mean(sv)),
        "principal_cos_top8": float(np.mean(sv[:8])),
        "principal_cos_max": float(np.max(sv)),
        "principal_cos_min": float(np.min(sv)),
        "orthogonality_err_Q": err_q,
        "orthogonality_err_Qperp": err_qp,
        "orthogonality_err_cross": err_cross,
        "t_raw": meta["t_raw"] if proj_name == PROJ_VARMATCH else "NA",
        "t_clipped": meta["t_clipped"] if proj_name == PROJ_VARMATCH else "NA",
        "e_U_top32": meta["e_u"], "e_V_bot32": meta["e_v"],
        "eig_gap_32_33": meta["eig_gap_32_33"], "eig_gap_992_993": meta["eig_gap_992_993"],
        "near_zero_or_deg_flag": meta["near_zero_or_deg_flag"],
        "actual_rank_M1": rank_m1, "actual_mean_rank_M12": mean_rank_m12,
        "actual_total_rank_M12": total_rank_m12,
    }


def build_combined_B_cells(new_csv: Path, diag_csv: Path, out_csv: Path) -> pd.DataFrame:
    """Combine 1,080 reused baseline rows from tip_mod1_4x2_5seed_raw.csv + 540 new Ref-PCA/Var-Matched rows."""
    base = pd.read_csv(REPO_ROOT / "results/tip_mod1_4x2_5seed_raw.csv")
    diag = pd.read_csv(diag_csv) if diag_csv.exists() else pd.DataFrame()
    rank_lookup = {}
    if not diag.empty:
        for _, r in diag.iterrows():
            key = (str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["projection"]))
            rank_lookup[(key, 1)] = (float(r["actual_rank_M1"]), int(r["actual_rank_M1"]))
            rank_lookup[(key, 12)] = (float(r["actual_mean_rank_M12"]), int(r["actual_total_rank_M12"]))

    base_source_map = {
        "No-Proj (s=0)": "Identity (s=0)",
        "Rand-Proj (s=32)": "Haar-random QR FP64 (CPU seed=2026)",
        "INSID3-Noise (s=32)": "Single white-noise probe SVD (np rng seed=0)",
        "Ours-LowFreq (s=32)": "12 low-freq probe SVD (probe_seed=0, cached)",
    }

    base_rows = []
    for _, r in base.iterrows():
        key = (str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["projection"]))
        m_cl = int(r["num_clusters"])
        mr, tr = rank_lookup.get((key, m_cl), ("NA", "NA"))
        base_rows.append({
            "dataset": key[0], "category": key[1], "seed": key[2],
            "projection": key[3], "num_clusters": m_cl,
            "source_type": "reused", "source_file": "results/tip_mod1_4x2_5seed_raw.csv",
            "base_source": base_source_map.get(key[3], "historical"),
            "I-AUROC": float(r["I-AUROC"]),
            "I-AUPR": float(r["I-AUPR"]),
            "P-AUROC": float(r["P-AUROC"]),
            "P-AUPR": "NA_not_logged_in_tip_mod1",
            "PRO": float(r["PRO"]),
            "Composite": float(r["Composite"]),
            "actual_mean_rank": mr,
            "actual_total_rank": tr,
            "M_eff": m_cl,
        })

    df_base = pd.DataFrame(base_rows)
    df_new = pd.read_csv(new_csv) if new_csv.exists() else pd.DataFrame(columns=B_NEW_COLS)
    df_all = pd.concat([df_base, df_new], ignore_index=True)
    df_all = df_all.sort_values(["projection", "dataset", "category", "seed", "num_clusters"]).reset_index(drop=True)
    df_all.to_csv(out_csv, index=False)
    return df_all


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--summary_only", action="store_true")
    parser.add_argument("--gate_only", action="store_true")
    args = parser.parse_args()

    new_csv = OUT_DIR / "B_new_projections_raw.csv"
    diag_csv = OUT_DIR / "B_subspace_diagnostics.csv"
    cells_csv = OUT_DIR / "B_cells.csv"
    gate_json = OUT_DIR / "B_gate_check.json"

    if args.summary_only:
        df_all = build_combined_B_cells(new_csv, diag_csv, cells_csv)
        print(f"[Exp B summary_only] B_cells.csv rows={len(df_all)}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    layers = get_default_layers("dinov3_vitl16") or [13, 14, 15, 16, 17, 18, 19]
    ds_paths = {
        "mvtec_ad": str(REPO_ROOT / "datasets/mvtec-ad"),
        "visa": str(REPO_ROOT / "datasets/VisA_pytorch/1cls"),
    }
    df_mod1 = pd.read_csv(REPO_ROOT / "results/tip_mod1_4x2_5seed_raw.csv")

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )
    projs_base, _ = build_four_projections(extractor, layers, args.image_res, device)
    # Extract FP64 CPU copies of base projections (reconstruct exact b_perp_64 from ProjectionOperator)
    b_ours_64 = projs_base["Ours-LowFreq (s=32)"].b_pos.to(device=device, dtype=torch.float64)

    done_new = set()
    if new_csv.exists():
        d0 = pd.read_csv(new_csv)
        done_new = {
            (str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["projection"]), int(r["num_clusters"]))
            for _, r in d0.iterrows()
        }
    done_diag = set()
    if diag_csv.exists():
        dd = pd.read_csv(diag_csv)
        done_diag = {
            (str(r["dataset"]), str(r["category"]), int(r["seed"]), str(r["projection"]))
            for _, r in dd.iterrows()
        }

    # Build category list; put gate categories first so gate verifies immediately!
    all_pairs = []
    for ds_name in ("mvtec_ad", "visa"):
        cats = sorted([p.name for p in Path(ds_paths[ds_name]).iterdir() if p.is_dir() and p.name != "split_csv"])
        for c in cats:
            all_pairs.append((ds_name, c))

    gate_pairs = [("visa", "candle"), ("mvtec_ad", "transistor")]
    ordered_pairs = gate_pairs + [p for p in all_pairs if p not in gate_pairs]
    if args.gate_only:
        ordered_pairs = gate_pairs
        seeds_run = [0]
    else:
        seeds_run = args.seeds

    gate_records = []
    t_all = time.perf_counter()

    base_source_desc = {
        "No-Proj (s=0)": "Identity (s=0)",
        "Rand-Proj (s=32)": "Haar-random QR FP64 (CPU seed=2026)",
        "INSID3-Noise (s=32)": "Single white-noise probe SVD (np rng seed=0)",
        "Ours-LowFreq (s=32)": "12 low-freq probe SVD (probe_seed=0, cached)",
        PROJ_REFPCA: "Per-split centered ref covariance top-32 eigenvectors (FP64 eigh)",
        PROJ_VARMATCH: "Per-split deterministic Q=sqrt(t)U+sqrt(1-t)V matching e(B) on ref X (FP64)",
    }

    for idx_p, (ds_name, cat) in enumerate(ordered_pairs, 1):
        need_any = any(
            (ds_name, cat, sd, pn, m_cl) not in done_new
            for sd in seeds_run
            for pn in (PROJ_REFPCA, PROJ_VARMATCH)
            for m_cl in (1, 12)
        ) or any(
            (ds_name, cat, sd, pn) not in done_diag
            for sd in seeds_run
            for pn in (list(projs_base.keys()) + [PROJ_REFPCA, PROJ_VARMATCH])
        )
        if not need_any and not ((ds_name, cat) in gate_pairs and not gate_json.exists()):
            print(f"  [{idx_p:2d}/{len(ordered_pairs)}] {ds_name}/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        handler = get_dataset_handler(ds_name, ds_paths[ds_name], cat)
        train_paths = handler.get_train_paths()
        te_data = load_or_extract_test_features(
            extractor, ds_name, ds_paths[ds_name], cat, args.image_res, layers,
            args.batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR,
        )
        evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)
        te_raw = te_data["test_raw_t"].to(device=device, dtype=torch.float32)

        for sd in seeds_run:
            tr_np, _ = extract_train_kshot(
                extractor, train_paths, cat, 1, sd, args.image_res, layers, args.aug_count, args.batch_size
            )
            tr_raw_32 = torch.from_numpy(tr_np).to(device=device, dtype=torch.float32)
            tr_raw_64 = tr_raw_32.to(dtype=torch.float64)
            n_views = 1 if cat in NO_AUG_CATEGORIES else (1 + args.aug_count)
            assert tr_raw_32.shape == (n_views * 1024, 1024), f"Unexpected ref shape {tr_raw_32.shape}"

            # Build Reference-PCA-32 & Variance-Matched-32 on THIS exact ref X
            new_bases_64, meta = build_refpca_and_varmatched_bases(tr_raw_64, b_ours_64, s=S_REMOVE)
            projs_new = {
                pn: ProjectionOperator(pn, new_bases_64[pn][0], new_bases_64[pn][1], device)
                for pn in (PROJ_REFPCA, PROJ_VARMATCH)
            }

            # Gate check on visa/candle & mvtec_ad/transistor (seed=0)
            if (ds_name, cat) in gate_pairs and sd == 0:
                for pn_g in ("No-Proj (s=0)", "Ours-LowFreq (s=32)"):
                    tr_p_g = projs_base[pn_g].apply(tr_raw_32)
                    te_p_g = projs_base[pn_g].apply(te_raw)
                    for m_cl in (1, 12):
                        met_g, _ = fit_and_eval_strict_gaussian(tr_p_g, te_p_g, m_cl, sd, args.image_res, evaluator, device)
                        ref_r = df_mod1[
                            (df_mod1["dataset"] == ds_name) & (df_mod1["category"] == cat)
                            & (df_mod1["seed"] == sd) & (df_mod1["projection"] == pn_g)
                            & (df_mod1["num_clusters"] == m_cl)
                        ].iloc[0]
                        diffs = {k: abs(float(met_g[k]) - float(ref_r[k])) for k in ("I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite")}
                        max_d = max(diffs.values())
                        gate_records.append({
                            "dataset": ds_name, "category": cat, "seed": sd,
                            "projection": pn_g, "M": m_cl, "max_diff": max_d, "diffs": diffs,
                        })
                        print(f"    [GATE {ds_name}/{cat} {pn_g} M={m_cl}] max|diff|={max_d:.2e}")
                        assert max_d < 1e-4, f"Exp B GATE FAILED: {diffs}"

            # Evaluate NEW projections (Reference-PCA-32 & Variance-Matched-32)
            new_ranks: Dict[str, Tuple[int, float, int]] = {}
            for pn in (PROJ_REFPCA, PROJ_VARMATCH):
                tr_p = projs_new[pn].apply(tr_raw_32)
                te_p = projs_new[pn].apply(te_raw)
                r_m1, mr_m12, tr_m12 = -1, -1.0, -1
                for m_cl in (1, 12):
                    need_score = (not args.gate_only) and ((ds_name, cat, sd, pn, m_cl) not in done_new)
                    if need_score or ((ds_name, cat, sd, pn) not in done_diag) or args.gate_only:
                        if need_score or args.gate_only:
                            met, mf = fit_and_eval_strict_gaussian(tr_p, te_p, m_cl, sd, args.image_res, evaluator, device)
                        else:
                            mf = LocalRiemannianManifold(
                                n_clusters=m_cl, tau=0.95, r_max=192, shrinkage="oas",
                                metric="cone_euclidean", seed=sd, device=device,
                            ).fit(tr_p)
                            met = None
                        ranks_c = [int(cl.rank) for cl in mf.clusters_]
                        if m_cl == 1:
                            r_m1 = ranks_c[0]
                        else:
                            mr_m12 = float(np.mean(ranks_c))
                            tr_m12 = int(np.sum(ranks_c))
                        if need_score and met is not None:
                            append_csv(new_csv, B_NEW_COLS, {
                                "dataset": ds_name, "category": cat, "seed": sd,
                                "projection": pn, "num_clusters": m_cl,
                                "source_type": "new", "source_file": "B_new_projections_raw.csv",
                                "base_source": base_source_desc[pn],
                                "I-AUROC": float(met["I-AUROC"]),
                                "I-AUPR": float(met["I-AUPR"]),
                                "P-AUROC": float(met["P-AUROC"]),
                                "P-AUPR": float(met["P-AUPR"]),
                                "PRO": float(met["PRO"]),
                                "Composite": float(met["Composite"]),
                                "actual_mean_rank": float(np.mean(ranks_c)),
                                "actual_total_rank": int(np.sum(ranks_c)),
                                "M_eff": mf.num_clusters_fitted,
                            })
                            done_new.add((ds_name, cat, sd, pn, m_cl))
                new_ranks[pn] = (r_m1, mr_m12, tr_m12)

            # Compute subspace diagnostics + actual fitted ranks for ALL 6 projections on this X
            for pn in (list(projs_base.keys()) + [PROJ_REFPCA, PROJ_VARMATCH]):
                if (ds_name, cat, sd, pn) in done_diag:
                    continue
                if pn in projs_base:
                    q_rem_64 = projs_base[pn].b_pos.to(device=device, dtype=torch.float64)
                    q_perp_64 = projs_base[pn].b_perp.to(device=device, dtype=torch.float64)
                    # Fit-only (no test scoring!) to record exact actual_rank_M1 / M12
                    tr_p_b = projs_base[pn].apply(tr_raw_32)
                    mf1 = LocalRiemannianManifold(
                        n_clusters=1, tau=0.95, r_max=192, shrinkage="oas",
                        metric="cone_euclidean", seed=sd, device=device,
                    ).fit(tr_p_b)
                    mf12 = LocalRiemannianManifold(
                        n_clusters=12, tau=0.95, r_max=192, shrinkage="oas",
                        metric="cone_euclidean", seed=sd, device=device,
                    ).fit(tr_p_b)
                    r_m1 = int(mf1.clusters_[0].rank)
                    ranks12 = [int(cl.rank) for cl in mf12.clusters_]
                    mr_m12 = float(np.mean(ranks12))
                    tr_m12 = int(np.sum(ranks12))
                else:
                    q_rem_64, q_perp_64 = new_bases_64[pn]
                    r_m1, mr_m12, tr_m12 = new_ranks[pn]

                drow = compute_projection_diagnostics(
                    pn, base_source_desc[pn], q_rem_64, q_perp_64, tr_raw_64, b_ours_64,
                    meta, n_views, cat, ds_name, sd, r_m1, mr_m12, tr_m12,
                )
                if pn == PROJ_VARMATCH:
                    assert drow["orthogonality_err_Q"] < 1e-11, f"Ortho Q err: {drow['orthogonality_err_Q']}"
                    assert drow["orthogonality_err_Qperp"] < 1e-11, f"Ortho Qp err: {drow['orthogonality_err_Qperp']}"
                    assert abs(drow["var_match_err_vs_B_pp"]) < 1e-8, f"Var match err: {drow['var_match_err_vs_B_pp']}"
                if not args.gate_only:
                    append_csv(diag_csv, B_DIAG_COLS, drow)
                    done_diag.add((ds_name, cat, sd, pn))
                elif sd == 0 and pn in (PROJ_REFPCA, PROJ_VARMATCH):
                    print(f"    [GATE DIAG {ds_name}/{cat} {pn}] e(Q)={drow['e_Q_centered_var_removed']*100:.3f}%, "
                          f"e(B)={drow['e_B_target']*100:.3f}%, err={drow['var_match_err_vs_B_pp']:+.2e} pp, "
                          f"overlap={drow['overlap_with_B_frob']:.4f}, ortho_err={drow['orthogonality_err_Q']:.2e}")

        if idx_p == len(gate_pairs) and gate_records:
            gate_json.write_text(json.dumps(gate_records, indent=2), encoding="utf-8")
            print(f"  [Exp B GATE PASSED] Saved {gate_json.name} (all 8 baseline checks < 1e-4)!")
        print(f"  [{idx_p:2d}/{len(ordered_pairs)}] {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")

    if not args.gate_only:
        df_all = build_combined_B_cells(new_csv, diag_csv, cells_csv)
        print(f"\n[Exp B COMPLETE] Total time: {(time.perf_counter() - t_all)/60.0:.2f} min | B_cells.csv rows={len(df_all)}")


if __name__ == "__main__":
    main()
