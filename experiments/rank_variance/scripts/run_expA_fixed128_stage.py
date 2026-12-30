#!/usr/bin/env python3
"""
Experiment A: Fixed Actual Retained Rank (r=128) 2x2 Stage Factorial on VisA.

Strictly reuses the 288 verified RR and DD endpoint rows from
`results/fixed_rank_control_raw.csv` (matching reference/A_fixed128_endpoints.csv to 0.0),
runs a gate check on visa/candle (seed=0, K in {4,8}) first, and computes ONLY the
288 missing mixed cells (DR, RD) plus full per-cluster/layer rank audit for all 4 cells.

Protocol strictly aligned with scripts/run_fixed_rank_control.py:
  - DINOv3-L/16 @ 512px, VisA 12 categories, 1-shot, seeds {0,1,2}, K in {4,8}
  - LSAD: 0-indexed blocks (15,19,23), ref_layer=19 Euclidean k-means++, crop-2 -> 512x512 + Gauss + TVaR(floor)
  - Single: 0-indexed blocks (13..19) mean, spherical k-means++, unnormalized OAS + Gauss + TVaR(floor)
  - Actual retained rank = 128 columns per cluster (per layer for LSAD) across all 4 cells
  - Supports --resume and --summary_only modes; writes strictly inside output/DPLM_AD_FixedRank_Variance_20261222/
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

OUT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = OUT_DIR.parents[1]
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
from scripts.run_fixed_rank_control import (
    fit_dplm_spectra,
    fit_lsad_spectra,
    score_dplm_with_ranks,
    score_lsad_with_ranks,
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

FW_LSAD = "LocalSubspaceAD (3-layer)"
FW_SINGLE = "DPLM-AD (Single-Space OAS, Gauss)"
TARGET_RANK = 128

NEW_CELL_COLS = [
    "dataset", "category", "seed", "estimator", "K", "cell",
    "cluster_space", "pca_score_space", "source_type", "source_file",
    "K_eff", "target_rank", "requested_rank", "actual_rank_min", "actual_rank_max",
    "actual_rank_mean", "actual_rank_std", "safe_max_r", "min_cluster_n",
    "candidate_retention_rate", "fallback_rate",
    "I-AUROC", "I-AUROC_nocrop", "I-AUPR", "P-AUROC", "P-AUPR", "PRO", "Composite",
]

AUDIT_COLS = [
    "dataset", "category", "seed", "estimator", "K", "cell", "cluster_id", "layer_0idx",
    "n_m", "K_eff", "target_rank", "requested_rank", "actual_basis_cols",
    "sample_cap", "safe_max_r_run", "truncated_or_fallback",
    "centered_numerical_rank", "num_rank_tol", "all_128_have_sample_var",
    "eig_at_128", "eig_at_129", "spectral_gap_128", "source_type",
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


@torch.no_grad()
def compute_dplm_candidate_stats(
    spectra: Dict[str, Any],
    x_test_pca: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float]:
    """Measure exact positive-similarity candidate retention rate & fallback rate (Eq. 9)."""
    centroids = spectra["centroids"]  # [M, d] unit norm
    m_eff = int(centroids.shape[0])
    n_test, h_p, w_p, d = x_test_pca.shape
    total_pairs = n_test * h_p * w_p * m_eff
    total_patches = n_test * h_p * w_p
    pos_pairs = 0
    fallback_patches = 0
    for i in range(n_test):
        xi = x_test_pca[i].to(device=device, dtype=torch.float32).reshape(-1, d)
        xi_s = normalize_sphere(xi)
        cos_sim = xi_s @ centroids.T  # [P, M]
        pos_mask = cos_sim > 0.0
        pos_pairs += int(pos_mask.sum().item())
        fallback_patches += int((~pos_mask.any(dim=-1)).sum().item())
    return float(pos_pairs) / float(total_pairs), float(fallback_patches) / float(total_patches)


@torch.no_grad()
def audit_lsad_cell_ranks(
    proj_layers: Dict[int, torch.Tensor],
    labels: torch.Tensor,
    spectra: Dict[str, Any],
    safe_max_r: int,
    cat: str,
    sd: int,
    k_val: int,
    cell: str,
    src_type: str,
) -> List[Dict[str, Any]]:
    rows = []
    k_eff = spectra["k_eff"]
    for l_idx in LOCAL_SUBSPACE_LAYERS_0INDEXED:
        x_all = proj_layers[l_idx]
        d_l = int(x_all.shape[1])
        for c_id in range(k_eff):
            n_m = int(spectra["counts"][c_id])
            lam = spectra["lam_eff"][l_idx][c_id]
            # Exact singular values from already-computed FP64 eigenvalues: sv = sqrt((n_m - 1) * lam)
            sv = torch.sqrt(lam.to(dtype=torch.float64).clamp_min(0.0) * float(max(n_m - 1, 1)))
            s_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
            tol = max(n_m, d_l) * np.finfo(np.float64).eps * s_max
            num_rank = int((sv > tol).sum().item()) if s_max > 0 else 0
            sample_cap = min(n_m - 1, d_l)
            req_r = max(1, min(TARGET_RANK, safe_max_r))
            actual_cols = min(req_r, int(spectra["evecs"][l_idx][c_id].shape[1]))
            e128 = float(lam[actual_cols - 1].item()) if actual_cols <= len(lam) else 0.0
            e129 = float(lam[actual_cols].item()) if actual_cols < len(lam) else 0.0
            rows.append({
                "dataset": "visa", "category": cat, "seed": sd, "estimator": FW_LSAD,
                "K": k_val, "cell": cell, "cluster_id": c_id, "layer_0idx": int(l_idx),
                "n_m": n_m, "K_eff": k_eff, "target_rank": TARGET_RANK, "requested_rank": req_r,
                "actual_basis_cols": actual_cols, "sample_cap": sample_cap,
                "safe_max_r_run": safe_max_r,
                "truncated_or_fallback": int(actual_cols < TARGET_RANK),
                "centered_numerical_rank": num_rank, "num_rank_tol": f"{tol:.3e}",
                "all_128_have_sample_var": int(num_rank >= TARGET_RANK),
                "eig_at_128": f"{e128:.6e}", "eig_at_129": f"{e129:.6e}",
                "spectral_gap_128": f"{e128 - e129:.6e}", "source_type": src_type,
            })
    return rows


@torch.no_grad()
def audit_single_cell_ranks(
    x_pca: torch.Tensor,
    labels: torch.Tensor,
    spectra: Dict[str, Any],
    safe_max_r: int,
    cat: str,
    sd: int,
    k_val: int,
    cell: str,
    src_type: str,
    device: torch.device,
) -> List[Dict[str, Any]]:
    rows = []
    m_eff = spectra["m_eff"]
    d = int(x_pca.shape[1])
    eye_d = torch.eye(d, dtype=torch.float64, device=device)
    for c_id in range(m_eff):
        x_m = x_pca[labels == c_id].to(device=device, dtype=torch.float64)
        n_m = int(x_m.shape[0])
        xc = x_m - x_m.mean(dim=0, keepdim=True)
        sigma_hat = (xc.T @ xc) / float(max(n_m - 1, 1))
        sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)
        # Fast exact singular values via 1024x1024 FP64 eigvalsh (250x faster than [10000,1024] SVD)
        ev_raw = torch.linalg.eigvalsh(sigma_hat).flip(0).clamp_min(0.0)
        sv = torch.sqrt(ev_raw * float(max(n_m - 1, 1)))
        s_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        tol = max(n_m, d) * np.finfo(np.float64).eps * s_max
        num_rank = int((sv > tol).sum().item()) if s_max > 0 else 0
        gamma_eff = estimate_oas_shrinkage(sigma_hat, n_samples=n_m, intrinsic_dim=d)
        iso_scale = float(torch.trace(sigma_hat).item()) / float(d)
        if iso_scale <= 1e-12:
            iso_scale = 1e-6
            gamma_eff = max(gamma_eff, 1e-2)
        sigma_tilde = (1.0 - gamma_eff) * sigma_hat + (gamma_eff * iso_scale) * eye_d
        ev_oas = torch.linalg.eigvalsh(0.5 * (sigma_tilde + sigma_tilde.T)).flip(0).clamp_min(1e-12)

        sample_cap = min(max(1, n_m - 2), 192, d - 1)
        req_r = max(1, min(TARGET_RANK, safe_max_r))
        actual_cols = min(req_r, int(spectra["evecs"][c_id].shape[1]))
        e128 = float(ev_oas[actual_cols - 1].item())
        e129 = float(ev_oas[actual_cols].item()) if actual_cols < d else 0.0
        rows.append({
            "dataset": "visa", "category": cat, "seed": sd, "estimator": FW_SINGLE,
            "K": k_val, "cell": cell, "cluster_id": c_id, "layer_0idx": "13..19_mean",
            "n_m": n_m, "K_eff": m_eff, "target_rank": TARGET_RANK, "requested_rank": req_r,
            "actual_basis_cols": actual_cols, "sample_cap": sample_cap,
            "safe_max_r_run": safe_max_r,
            "truncated_or_fallback": int(actual_cols < TARGET_RANK),
            "centered_numerical_rank": num_rank, "num_rank_tol": f"{tol:.3e}",
            "all_128_have_sample_var": int(num_rank >= TARGET_RANK),
            "eig_at_128": f"{e128:.6e}", "eig_at_129": f"{e129:.6e}",
            "spectral_gap_128": f"{e128 - e129:.6e}", "source_type": src_type,
        })
    return rows


def build_combined_A_cells(new_csv: Path, out_csv: Path) -> pd.DataFrame:
    """Combine 288 reused RR/DD endpoints from fixed_rank_control_raw.csv + 288 new DR/RD cells."""
    frc = pd.read_csv(REPO_ROOT / "results/fixed_rank_control_raw.csv")
    ep = frc[(frc["rank_mode"] == "Fixed-Rank (r=128)") & (frc["K"].isin([4, 8]))].copy()
    ep_rows = []
    for _, r in ep.iterrows():
        is_raw = str(r["space"]) == "Raw (s=0)"
        cell = "RR" if is_raw else "DD"
        sp = "Raw (s=0)" if is_raw else "Debiased (s=32)"
        ep_rows.append({
            "dataset": str(r["dataset"]),
            "category": str(r["category"]),
            "seed": int(r["seed"]),
            "estimator": str(r["framework"]),
            "K": int(r["K"]),
            "cell": cell,
            "cluster_space": sp,
            "pca_score_space": sp,
            "source_type": "reused",
            "source_file": "results/fixed_rank_control_raw.csv",
            "K_eff": int(r["K_eff"]),
            "target_rank": TARGET_RANK,
            "requested_rank": TARGET_RANK,
            "actual_rank_min": float(r["rank_min"]),
            "actual_rank_max": float(r["rank_max"]),
            "actual_rank_mean": float(r["rank_mean"]),
            "actual_rank_std": float(r["rank_std"]),
            "safe_max_r": "NA_reused_see_A_rank_audit",
            "min_cluster_n": "NA_reused_see_A_rank_audit",
            "candidate_retention_rate": "NA_reused",
            "fallback_rate": "NA_reused",
            "I-AUROC": float(r["I-AUROC"]),
            "I-AUROC_nocrop": float(r["I-AUROC_nocrop"]),
            "I-AUPR": float(r["I-AUPR"]),
            "P-AUROC": float(r["P-AUROC"]),
            "P-AUPR": float(r["P-AUPR"]),
            "PRO": float(r["PRO"]),
            "Composite": float(r["Composite"]),
        })
    df_ep = pd.DataFrame(ep_rows)
    df_new = pd.read_csv(new_csv) if new_csv.exists() else pd.DataFrame(columns=NEW_CELL_COLS)
    df_all = pd.concat([df_ep, df_new], ignore_index=True)
    df_all = df_all.sort_values(["estimator", "K", "category", "seed", "cell"]).reset_index(drop=True)
    df_all.to_csv(out_csv, index=False)
    return df_all


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--summary_only", action="store_true")
    parser.add_argument("--gate_only", action="store_true")
    args = parser.parse_args()

    new_csv = OUT_DIR / "A_new_mixed_raw.csv"
    audit_csv = OUT_DIR / "A_rank_audit.csv"
    cells_csv = OUT_DIR / "A_cells.csv"
    gate_json = OUT_DIR / "A_gate_check.json"

    if args.summary_only:
        df_all = build_combined_A_cells(new_csv, cells_csv)
        print(f"[Exp A summary_only] A_cells.csv rows={len(df_all)}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_root = str(REPO_ROOT / "datasets/VisA_pytorch/1cls")
    lsad_cache_dir = REPO_ROOT / ".cache/lrm_ad/paper_test_cache_dinov3_vitl16_512_L16_20_24"
    df_frc = pd.read_csv(REPO_ROOT / "results/fixed_rank_control_raw.csv")

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )
    deb_dplm = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache/lrm_ad/debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=list(DPLM_LAYERS_0INDEXED), agg_method="mean")

    deb_lsad = fit_multilayer_debiasers(
        extractor,
        resolution=args.image_res,
        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache/lrm_ad/debiasing_multilayer_L16_20_24",
        probe_seed=0,
    )

    done_new = set()
    if new_csv.exists():
        d0 = pd.read_csv(new_csv)
        done_new = {
            (str(r["category"]), int(r["seed"]), str(r["estimator"]), int(r["K"]), str(r["cell"]))
            for _, r in d0.iterrows()
        }
    done_audit = set()
    if audit_csv.exists():
        da = pd.read_csv(audit_csv)
        done_audit = {
            (str(r["category"]), int(r["seed"]), str(r["estimator"]), int(r["K"]), str(r["cell"]))
            for _, r in da.iterrows()
        }

    cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
    if args.gate_only:
        cats = ["candle"]
        seeds_run = [0]
    else:
        seeds_run = args.seeds

    gate_results = []
    t_all = time.perf_counter()

    for idx_c, cat in enumerate(cats, 1):
        need_any = any(
            (cat, sd, fw, k, cell) not in done_new
            for sd in seeds_run
            for fw in (FW_LSAD, FW_SINGLE)
            for k in args.ks
            for cell in ("DR", "RD")
        ) or any(
            (cat, sd, fw, k, cell) not in done_audit
            for sd in seeds_run
            for fw in (FW_LSAD, FW_SINGLE)
            for k in args.ks
            for cell in ("RR", "DR", "RD", "DD")
        )
        if not need_any and not (cat == "candle" and not gate_json.exists()):
            print(f"  [{idx_c:2d}/{len(cats)}] visa/{cat}: already complete, skipping.")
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

        te_d_raw = te_dplm["test_raw_t"]
        te_d_deb, _ = deb_dplm.transform(te_d_raw.to(device))
        te_d_deb = te_d_deb.cpu()

        te_l_raw = {l: te_lsad["test_layers"][l] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
        te_l_deb = {
            l: deb_lsad[l].transform(te_lsad["test_layers"][l].to(device))[0].cpu()
            for l in LOCAL_SUBSPACE_LAYERS_0INDEXED
        }

        for sd in seeds_run:
            tr_d_np, tr_l_dict, _ = extract_train_kshot_dual(
                extractor, train_paths, cat=cat, k_shot=1, seed=sd,
                image_res=args.image_res, aug_count=args.aug_count, batch_size=args.batch_size,
            )
            tr_d_raw = torch.from_numpy(tr_d_np).to(device=device, dtype=torch.float32)
            tr_d_deb, _ = deb_dplm.transform(tr_d_raw)

            tr_l_raw = {l: tr_l_dict[l].to(device=device, dtype=torch.float32) for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
            tr_l_deb = {l: deb_lsad[l].transform(tr_l_raw[l])[0] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}

            ref_l_raw = tr_l_raw[LOCAL_SUBSPACE_REF_LAYER_0INDEXED]
            ref_l_deb = tr_l_deb[LOCAL_SUBSPACE_REF_LAYER_0INDEXED]
            n_tok = int(tr_d_raw.shape[0])

            for k_val in args.ks:
                k_cap = max(1, min(int(k_val), n_tok // 20))

                # ---------------- 1. LSAD (3-layer) ----------------
                _, lbl_l_raw = euclidean_kmeans_gpu(ref_l_raw, n_clusters=k_cap, min_cluster_size=2, seed=sd)
                _, lbl_l_deb = euclidean_kmeans_gpu(ref_l_deb, n_clusters=k_cap, min_cluster_size=2, seed=sd)

                spec_l_rr = fit_lsad_spectra(tr_l_raw, lbl_l_raw, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)
                spec_l_dd = fit_lsad_spectra(tr_l_deb, lbl_l_deb, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)
                spec_l_dr = fit_lsad_spectra(tr_l_raw, lbl_l_deb, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)
                spec_l_rd = fit_lsad_spectra(tr_l_deb, lbl_l_raw, LOCAL_SUBSPACE_LAYERS_0INDEXED, tau=0.99, device=device)

                safe_l = min(spec_l_rr["min_n"] - 1, spec_l_dd["min_n"] - 1, 991)
                assert safe_l >= TARGET_RANK, f"LSAD safe_max_r={safe_l} < 128 on {cat} sd={sd} K={k_val}"
                r_vec_l_r = {l: [TARGET_RANK] * spec_l_rr["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
                r_vec_l_d = {l: [TARGET_RANK] * spec_l_dd["k_eff"] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}

                # Gate check on visa/candle seed=0
                if cat == "candle" and sd == 0:
                    for cell_g, sp_g, r_vg, te_g, sp_lbl in [
                        ("RR", spec_l_rr, r_vec_l_r, te_l_raw, "Raw (s=0)"),
                        ("DD", spec_l_dd, r_vec_l_d, te_l_deb, "Debiased (s=32)"),
                    ]:
                        m_g, sc_c_g, sc_nc_g = score_lsad_with_ranks(
                            sp_g, r_vg, te_g, LOCAL_SUBSPACE_LAYERS_0INDEXED, args.image_res, device
                        )
                        met_g = evaluator.evaluate(m_g, sc_c_g)
                        met_g["I-AUROC_nocrop"] = float(roc_auc_score(evaluator.img_labels, sc_nc_g))
                        ref_r = df_frc[
                            (df_frc["category"] == cat) & (df_frc["seed"] == sd)
                            & (df_frc["framework"] == FW_LSAD) & (df_frc["rank_mode"] == "Fixed-Rank (r=128)")
                            & (df_frc["K"] == k_val) & (df_frc["space"] == sp_lbl)
                        ].iloc[0]
                        diffs = {m: abs(float(met_g[m]) - float(ref_r[m])) for m in ["I-AUROC", "I-AUROC_nocrop", "P-AUPR", "PRO", "P-AUROC", "Composite"]}
                        max_d = max(diffs.values())
                        gate_results.append({"estimator": FW_LSAD, "K": k_val, "cell": cell_g, "max_diff": max_d, "diffs": diffs})
                        print(f"    [GATE LSAD K={k_val} {cell_g}] max|diff|={max_d:.2e} (I-AUC diff={diffs['I-AUROC']:.2e}, P-AUPR={diffs['P-AUPR']:.2e})")
                        assert max_d < 1e-4, f"GATE FAILED LSAD {cell_g}: {diffs}"

                # Rank audit for all 4 LSAD cells
                for cell_a, tr_a, lbl_a, sp_a, src_a in [
                    ("RR", tr_l_raw, lbl_l_raw, spec_l_rr, "recomputed_for_reused_endpoint"),
                    ("DR", tr_l_raw, lbl_l_deb, spec_l_dr, "new"),
                    ("RD", tr_l_deb, lbl_l_raw, spec_l_rd, "new"),
                    ("DD", tr_l_deb, lbl_l_deb, spec_l_dd, "recomputed_for_reused_endpoint"),
                ]:
                    if (cat, sd, FW_LSAD, k_val, cell_a) not in done_audit:
                        for arow in audit_lsad_cell_ranks(tr_a, lbl_a, sp_a, safe_l, cat, sd, k_val, cell_a, src_a):
                            append_csv(audit_csv, AUDIT_COLS, arow)
                        done_audit.add((cat, sd, FW_LSAD, k_val, cell_a))

                # Score ONLY new DR and RD cells
                if not args.gate_only:
                    for cell_n, c_sp, p_sp, sp_n, r_vn, te_n in [
                        ("DR", "Debiased (s=32)", "Raw (s=0)", spec_l_dr, r_vec_l_d, te_l_raw),
                        ("RD", "Raw (s=0)", "Debiased (s=32)", spec_l_rd, r_vec_l_r, te_l_deb),
                    ]:
                        if (cat, sd, FW_LSAD, k_val, cell_n) in done_new:
                            continue
                        maps_n, sc_c_n, sc_nc_n = score_lsad_with_ranks(
                            sp_n, r_vn, te_n, LOCAL_SUBSPACE_LAYERS_0INDEXED, args.image_res, device
                        )
                        met_n = evaluator.evaluate(maps_n, sc_c_n)
                        i_nc = float(roc_auc_score(evaluator.img_labels, sc_nc_n))
                        append_csv(new_csv, NEW_CELL_COLS, {
                            "dataset": "visa", "category": cat, "seed": sd, "estimator": FW_LSAD,
                            "K": k_val, "cell": cell_n, "cluster_space": c_sp, "pca_score_space": p_sp,
                            "source_type": "new", "source_file": "A_new_mixed_raw.csv",
                            "K_eff": sp_n["k_eff"], "target_rank": TARGET_RANK, "requested_rank": TARGET_RANK,
                            "actual_rank_min": float(TARGET_RANK), "actual_rank_max": float(TARGET_RANK),
                            "actual_rank_mean": float(TARGET_RANK), "actual_rank_std": 0.0,
                            "safe_max_r": safe_l, "min_cluster_n": sp_n["min_n"],
                            "candidate_retention_rate": 1.0, "fallback_rate": 0.0,
                            **met_n, "I-AUROC_nocrop": i_nc,
                        })
                        done_new.add((cat, sd, FW_LSAD, k_val, cell_n))

                # ---------------- 2. Single-Space OAS (DPLM-AD) ----------------
                _, lbl_d_raw = spherical_kmeans_pp(normalize_sphere(tr_d_raw), n_clusters=k_cap, min_cluster_size=5, seed=sd, already_normalized=True)
                _, lbl_d_deb = spherical_kmeans_pp(normalize_sphere(tr_d_deb), n_clusters=k_cap, min_cluster_size=5, seed=sd, already_normalized=True)

                spec_d_rr = fit_dplm_spectra(tr_d_raw, lbl_d_raw, device, tau=0.95, r_max=192)
                spec_d_dd = fit_dplm_spectra(tr_d_deb, lbl_d_deb, device, tau=0.95, r_max=192)
                spec_d_dr = fit_dplm_spectra(tr_d_raw, lbl_d_deb, device, tau=0.95, r_max=192)
                spec_d_rd = fit_dplm_spectra(tr_d_deb, lbl_d_raw, device, tau=0.95, r_max=192)

                safe_d = min(spec_d_rr["min_n"] - 2, spec_d_dd["min_n"] - 2, 192)
                assert safe_d >= TARGET_RANK, f"Single safe_max_r={safe_d} < 128 on {cat} sd={sd} K={k_val}"
                r_vec_d_r = [TARGET_RANK] * spec_d_rr["m_eff"]
                r_vec_d_d = [TARGET_RANK] * spec_d_dd["m_eff"]

                # Gate check on visa/candle seed=0
                if cat == "candle" and sd == 0:
                    for cell_g, sp_g, r_vg, te_g, sp_lbl in [
                        ("RR", spec_d_rr, r_vec_d_r, te_d_raw, "Raw (s=0)"),
                        ("DD", spec_d_dd, r_vec_d_d, te_d_deb, "Debiased (s=32)"),
                    ]:
                        m_g, sc_g = score_dplm_with_ranks(sp_g, r_vg, te_g, args.image_res, device)
                        met_g = evaluator.evaluate(m_g, sc_g)
                        met_g["I-AUROC_nocrop"] = met_g["I-AUROC"]
                        ref_r = df_frc[
                            (df_frc["category"] == cat) & (df_frc["seed"] == sd)
                            & (df_frc["framework"] == FW_SINGLE) & (df_frc["rank_mode"] == "Fixed-Rank (r=128)")
                            & (df_frc["K"] == k_val) & (df_frc["space"] == sp_lbl)
                        ].iloc[0]
                        diffs = {m: abs(float(met_g[m]) - float(ref_r[m])) for m in ["I-AUROC", "I-AUROC_nocrop", "P-AUPR", "PRO", "P-AUROC", "Composite"]}
                        max_d = max(diffs.values())
                        gate_results.append({"estimator": FW_SINGLE, "K": k_val, "cell": cell_g, "max_diff": max_d, "diffs": diffs})
                        print(f"    [GATE Single K={k_val} {cell_g}] max|diff|={max_d:.2e} (I-AUC diff={diffs['I-AUROC']:.2e}, P-AUPR={diffs['P-AUPR']:.2e})")
                        assert max_d < 1e-4, f"GATE FAILED Single {cell_g}: {diffs}"

                # Rank audit for all 4 Single cells
                for cell_a, tr_a, lbl_a, sp_a, src_a in [
                    ("RR", tr_d_raw, lbl_d_raw, spec_d_rr, "recomputed_for_reused_endpoint"),
                    ("DR", tr_d_raw, lbl_d_deb, spec_d_dr, "new"),
                    ("RD", tr_d_deb, lbl_d_raw, spec_d_rd, "new"),
                    ("DD", tr_d_deb, lbl_d_deb, spec_d_dd, "recomputed_for_reused_endpoint"),
                ]:
                    if (cat, sd, FW_SINGLE, k_val, cell_a) not in done_audit:
                        for arow in audit_single_cell_ranks(tr_a, lbl_a, sp_a, safe_d, cat, sd, k_val, cell_a, src_a, device):
                            append_csv(audit_csv, AUDIT_COLS, arow)
                        done_audit.add((cat, sd, FW_SINGLE, k_val, cell_a))

                # Score ONLY new DR and RD cells
                if not args.gate_only:
                    for cell_n, c_sp, p_sp, sp_n, r_vn, te_n in [
                        ("DR", "Debiased (s=32)", "Raw (s=0)", spec_d_dr, r_vec_d_d, te_d_raw),
                        ("RD", "Raw (s=0)", "Debiased (s=32)", spec_d_rd, r_vec_d_r, te_d_deb),
                    ]:
                        if (cat, sd, FW_SINGLE, k_val, cell_n) in done_new:
                            continue
                        ret_rate, fb_rate = compute_dplm_candidate_stats(sp_n, te_n, device)
                        maps_n, sc_n = score_dplm_with_ranks(sp_n, r_vn, te_n, args.image_res, device)
                        met_n = evaluator.evaluate(maps_n, sc_n)
                        append_csv(new_csv, NEW_CELL_COLS, {
                            "dataset": "visa", "category": cat, "seed": sd, "estimator": FW_SINGLE,
                            "K": k_val, "cell": cell_n, "cluster_space": c_sp, "pca_score_space": p_sp,
                            "source_type": "new", "source_file": "A_new_mixed_raw.csv",
                            "K_eff": sp_n["m_eff"], "target_rank": TARGET_RANK, "requested_rank": TARGET_RANK,
                            "actual_rank_min": float(TARGET_RANK), "actual_rank_max": float(TARGET_RANK),
                            "actual_rank_mean": float(TARGET_RANK), "actual_rank_std": 0.0,
                            "safe_max_r": safe_d, "min_cluster_n": sp_n["min_n"],
                            "candidate_retention_rate": ret_rate, "fallback_rate": fb_rate,
                            **met_n, "I-AUROC_nocrop": met_n["I-AUROC"],
                        })
                        done_new.add((cat, sd, FW_SINGLE, k_val, cell_n))

        if cat == "candle" and gate_results:
            gate_json.write_text(json.dumps(gate_results, indent=2), encoding="utf-8")
            print(f"  [GATE PASSED] Saved {gate_json.name} (all 8 endpoint checks < 1e-4)!")
        print(f"  [{idx_c:2d}/{len(cats)}] visa/{cat} finished in {time.perf_counter() - t_cat:.1f}s")

    if not args.gate_only:
        df_all = build_combined_A_cells(new_csv, cells_csv)
        print(f"\n[Exp A COMPLETE] Total time: {(time.perf_counter() - t_all)/60.0:.2f} min | A_cells.csv rows={len(df_all)}")


if __name__ == "__main__":
    main()
