#!/usr/bin/env python3
"""
Offline exact paired statistical analysis for Experiment A & Experiment B.

Reads ONLY from the independent output directory (plus read-only historical
adaptive-rank Table IX CSVs for side-by-side comparison) and produces:
  - A_interactions.csv
  - B_contrasts.csv
  - stats_summary.json
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = OUT_DIR.parents[1]

FW_LSAD = "LocalSubspaceAD (3-layer)"
FW_SINGLE = "DPLM-AD (Single-Space OAS, Gauss)"


def paired_t_summary(diffs_pp: np.ndarray, tol: float = 1e-12) -> Dict[str, Any]:
    arr = np.asarray(diffs_pp, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if n > 1 and se > 0.0:
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean - t_crit * se, mean + t_crit * se
        t_stat, p_val = stats.ttest_1samp(arr, 0.0)
        p_val = float(p_val)
        t_stat = float(t_stat)
    elif n > 1:
        ci_lo, ci_hi = mean, mean
        t_stat = 0.0 if abs(mean) <= tol else float(np.sign(mean) * np.inf)
        p_val = 1.0 if abs(mean) <= tol else 0.0
    else:
        ci_lo, ci_hi, t_stat, p_val = mean, mean, float("nan"), float("nan")
    pos = int(np.sum(arr > tol))
    neg = int(np.sum(arr < -tol))
    ties = n - pos - neg
    return {
        "n": n,
        "df": n - 1,
        "mean_pp": mean,
        "sd_pp": sd,
        "ci95_lo_pp": ci_lo,
        "ci95_hi_pp": ci_hi,
        "t_stat": t_stat,
        "p_value": p_val,
        "wins_pos": pos,
        "ties_zero": ties,
        "losses_neg": neg,
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def analyze_exp_a() -> Dict[str, Any]:
    df = pd.read_csv(OUT_DIR / "A_cells.csv")
    df_aud = pd.read_csv(OUT_DIR / "A_rank_audit.csv")

    assert len(df) == 576, f"Expected 576 rows in A_cells.csv, got {len(df)}"
    assert df.duplicated(["dataset", "category", "seed", "estimator", "K", "cell"]).sum() == 0

    # Adaptive-rank Table IX baseline for side-by-side comparison
    df_skc = pd.read_csv(REPO_ROOT / "results/small_k_collapse_raw.csv")
    df_p0 = pd.read_csv(REPO_ROOT / "results/p0_decoupling_randproj_raw.csv")

    def _get_adapt_interaction(fw: str, k: int, metric: str) -> Dict[str, float]:
        bmap = {
            (FW_LSAD, "RR"): "Curve A: LocalSubspaceAD Raw",
            (FW_LSAD, "DD"): "Curve B: LocalSubspaceAD + Debias (s=32)",
            (FW_SINGLE, "RR"): "Curve C: DPLM-AD Raw (s=0, Gauss)",
            (FW_SINGLE, "DD"): "Curve D1: DPLM-AD Debiased (s=32, Gauss)",
        }
        rr = df_skc[(df_skc["curve"] == bmap[(fw, "RR")]) & (df_skc["K"] == k)].groupby("category")[metric].mean()
        dd = df_skc[(df_skc["curve"] == bmap[(fw, "DD")]) & (df_skc["K"] == k)].groupby("category")[metric].mean()
        dr = df_p0[(df_p0["framework"] == fw) & (df_p0["condition"] == "Deb-Clust + Raw-PCA") & (df_p0["K"] == k)].groupby("category")[metric].mean()
        rd = df_p0[(df_p0["framework"] == fw) & (df_p0["condition"] == "Raw-Clust + Deb-PCA") & (df_p0["K"] == k)].groupby("category")[metric].mean()
        inter = (dd - dr - rd + rr) * 100.0
        s = paired_t_summary(inter.values)
        return {
            "adapt_RR_pct": float(rr.mean() * 100.0),
            "adapt_DR_pct": float(dr.mean() * 100.0),
            "adapt_RD_pct": float(rd.mean() * 100.0),
            "adapt_DD_pct": float(dd.mean() * 100.0),
            "adapt_Delta_stage_pp": s["mean_pp"],
            "adapt_ci95_lo_pp": s["ci95_lo_pp"],
            "adapt_ci95_hi_pp": s["ci95_hi_pp"],
            "adapt_p": s["p_value"],
        }

    metrics = [
        ("I-AUROC", "I-AUROC (primary)"),
        ("P-AUPR", "P-AUPR (stepwise AP)"),
        ("PRO", "AUPRO (mapped from CSV col PRO)"),
        ("P-AUROC", "P-AUROC"),
        ("Composite", "Composite ((I-AUROC+P-AUROC+AUPRO)/3)"),
        ("I-AUROC_nocrop", "I-AUROC_nocrop (LSAD no-crop diagnostic)"),
    ]

    inter_rows = []
    for metric_col, metric_desc in metrics:
        # First collect 4 primary interaction p-values for Holm adjustment per metric
        tmp_rows = []
        p_inter_list = []
        for fw in (FW_LSAD, FW_SINGLE):
            for k in (4, 8):
                sub = df[(df["estimator"] == fw) & (df["K"] == k)]
                # Average 3 paired seeds within each of 12 categories
                piv = sub.pivot_table(index="category", columns="cell", values=metric_col, aggfunc="mean")
                assert len(piv) == 12
                rr_c = piv["RR"].values * 100.0
                dr_c = piv["DR"].values * 100.0
                rd_c = piv["RD"].values * 100.0
                dd_c = piv["DD"].values * 100.0

                rr_m, dr_m, rd_m, dd_m = float(rr_c.mean()), float(dr_c.mean()), float(rd_c.mean()), float(dd_c.mean())
                dd_minus_best_single_desc = dd_m - max(dr_m, rd_m)
                best_single_label = "DR" if dr_m >= rd_m else "RD"

                adapt_info = _get_adapt_interaction(fw, k, metric_col) if metric_col in df_skc.columns else {}

                for cname, vec in [
                    ("Delta_stage (DD-DR-RD+RR)", dd_c - dr_c - rd_c + rr_c),
                    ("DD - RR", dd_c - rr_c),
                    ("DD - DR", dd_c - dr_c),
                    ("DD - RD", dd_c - rd_c),
                    ("DR - RR (Cluster-only)", dr_c - rr_c),
                    ("RD - RR (PCA/Score-only)", rd_c - rr_c),
                ]:
                    st = paired_t_summary(vec)
                    row = {
                        "estimator": fw,
                        "K": k,
                        "metric": metric_col,
                        "metric_label": metric_desc,
                        "contrast": cname,
                        "RR_mean_pct": rr_m,
                        "DR_mean_pct": dr_m,
                        "RD_mean_pct": rd_m,
                        "DD_mean_pct": dd_m,
                        "DD_minus_higher_single_macro_desc_pp": dd_minus_best_single_desc,
                        "higher_single_macro_cell": best_single_label,
                        **st,
                        "p_holm_4primary": np.nan,
                        "adapt_Delta_stage_pp": adapt_info.get("adapt_Delta_stage_pp", np.nan),
                        "adapt_ci95_lo_pp": adapt_info.get("adapt_ci95_lo_pp", np.nan),
                        "adapt_ci95_hi_pp": adapt_info.get("adapt_ci95_hi_pp", np.nan),
                        "resolution_note": "LSAD Fixed-128 uses 512x512 crop-2 vs Adaptive Table IX 448x448 crop-2; pixel metrics identical full-map" if fw == FW_LSAD else "Identical 512x512 Gaussian protocol",
                    }
                    tmp_rows.append(row)
                    if cname == "Delta_stage (DD-DR-RD+RR)":
                        p_inter_list.append(st["p_value"])

        # Apply Holm across the 4 primary interactions for this metric
        p_holm = holm_adjust(p_inter_list)
        hi = 0
        for row in tmp_rows:
            if row["contrast"] == "Delta_stage (DD-DR-RD+RR)":
                row["p_holm_4primary"] = p_holm[hi]
                hi += 1
        inter_rows.extend(tmp_rows)

    df_inter = pd.DataFrame(inter_rows)
    df_inter.to_csv(OUT_DIR / "A_interactions.csv", index=False)

    # Audit summary
    aud_summary = {
        "total_audit_rows": int(len(df_aud)),
        "all_actual_cols_eq_128": bool((df_aud["actual_basis_cols"] == 128).all()),
        "truncated_or_fallback_count": int(df_aud["truncated_or_fallback"].sum()),
        "all_128_have_sample_var_count": int(df_aud["all_128_have_sample_var"].sum()),
        "min_n_m": int(df_aud["n_m"].min()),
        "min_centered_numerical_rank": int(df_aud["centered_numerical_rank"].min()),
        "min_spectral_gap_128": float(df_aud["spectral_gap_128"].astype(float).min()),
        "lsad_min_n_m": int(df_aud[df_aud["estimator"] == FW_LSAD]["n_m"].min()),
        "single_min_n_m": int(df_aud[df_aud["estimator"] == FW_SINGLE]["n_m"].min()),
    }
    df_new_a = df[df["source_type"] == "new"]
    cand_single = df_new_a[df_new_a["estimator"] == FW_SINGLE]
    aud_summary["single_new_min_candidate_retention"] = float(cand_single["candidate_retention_rate"].astype(float).min())
    aud_summary["single_new_max_fallback_rate"] = float(cand_single["fallback_rate"].astype(float).max())

    print("=== EXPERIMENT A SUMMARY (Fixed Actual Rank r=128, VisA-12, 3 seeds) ===")
    print("Rank audit:", json.dumps(aud_summary, indent=2))
    print("\nPrimary I-AUROC & Secondary P-AUPR / AUPRO / Composite:")
    for metric_col in ("I-AUROC", "P-AUPR", "PRO", "P-AUROC", "Composite"):
        print(f"\n--- Metric: {metric_col} ---")
        sub = df_inter[(df_inter["metric"] == metric_col) & (df_inter["contrast"] == "Delta_stage (DD-DR-RD+RR)")]
        for _, r in sub.iterrows():
            dd_dr = df_inter[(df_inter["metric"]==metric_col)&(df_inter["estimator"]==r["estimator"])&(df_inter["K"]==r["K"])&(df_inter["contrast"]=="DD - DR")].iloc[0]
            dd_rd = df_inter[(df_inter["metric"]==metric_col)&(df_inter["estimator"]==r["estimator"])&(df_inter["K"]==r["K"])&(df_inter["contrast"]=="DD - RD")].iloc[0]
            dd_rr = df_inter[(df_inter["metric"]==metric_col)&(df_inter["estimator"]==r["estimator"])&(df_inter["K"]==r["K"])&(df_inter["contrast"]=="DD - RR")].iloc[0]
            print(
                f"  {r['estimator'][:10]:10s} K={int(r['K'])} | RR={r['RR_mean_pct']:.2f} DR={r['DR_mean_pct']:.2f} RD={r['RD_mean_pct']:.2f} DD={r['DD_mean_pct']:.2f} | "
                f"DD-RR={dd_rr['mean_pp']:+.2f}(p={dd_rr['p_value']:.4f}) | "
                f"DD-DR={dd_dr['mean_pp']:+.2f}(p={dd_dr['p_value']:.4f}) | "
                f"DD-RD={dd_rd['mean_pp']:+.2f}(p={dd_rd['p_value']:.4f}) | "
                f"DD-maxSingle={r['DD_minus_higher_single_macro_desc_pp']:+.2f}({r['higher_single_macro_cell']}) | "
                f"D_stage={r['mean_pp']:+.2f} [{r['ci95_lo_pp']:+.2f},{r['ci95_hi_pp']:+.2f}] p={r['p_value']:.4f} p_holm={r['p_holm_4primary']:.4f} "
                f"W/T/L={int(r['wins_pos'])}/{int(r['ties_zero'])}/{int(r['losses_neg'])} (Adapt={r['adapt_Delta_stage_pp']:+.2f})"
            )
    return {"expA_rank_audit": aud_summary}


def analyze_exp_b() -> Dict[str, Any]:
    df = pd.read_csv(OUT_DIR / "B_cells.csv")
    df_diag = pd.read_csv(OUT_DIR / "B_subspace_diagnostics.csv")

    assert len(df) == 1620, f"Expected 1620 rows in B_cells.csv, got {len(df)}"
    assert len(df_diag) == 810, f"Expected 810 rows in B_subspace_diagnostics.csv, got {len(df_diag)}"
    assert df.duplicated(["dataset", "category", "seed", "projection", "num_clusters"]).sum() == 0

    projs_order = [
        "No-Proj (s=0)",
        "Rand-Proj (s=32)",
        "INSID3-Noise (s=32)",
        "Ours-LowFreq (s=32)",
        "Reference-PCA-32",
        "Variance-Matched-32",
    ]
    metrics = [
        ("I-AUROC", "I-AUROC (primary)"),
        ("PRO", "AUPRO (mapped from CSV col PRO)"),
        ("P-AUROC", "P-AUROC"),
        ("Composite", "Composite ((I-AUROC+P-AUROC+AUPRO)/3)"),
    ]

    contrast_rows = []

    def _add_contrast_block(scope: str, sub_df: pd.DataFrame, level: str):
        """
        level='seed': average across categories within each seed -> 5 paired seed means (df=4, Table II(b) primary!)
        level='category': average across 5 seeds within each category -> N_cat paired category means (sensitivity!)
        """
        for metric_col, metric_desc in metrics:
            if level == "seed":
                piv = sub_df.pivot_table(index="seed", columns=["projection", "num_clusters"], values=metric_col, aggfunc="mean")
            else:
                piv = sub_df.pivot_table(index=["dataset", "category"], columns=["projection", "num_clusters"], values=metric_col, aggfunc="mean")

            g_map = {p: (piv[(p, 12)].values - piv[(p, 1)].values) * 100.0 for p in projs_order}
            m1_map = {p: piv[(p, 1)].values * 100.0 for p in projs_order}
            m12_map = {p: piv[(p, 12)].values * 100.0 for p in projs_order}

            # 1. Per-projection summaries: M1, M12, g(Q), Delta_syn(Q) = g(Q) - g(No-Proj)
            for p in projs_order:
                st_g = paired_t_summary(g_map[p])
                st_ds = paired_t_summary(g_map[p] - g_map["No-Proj (s=0)"])
                contrast_rows.append({
                    "scope": scope, "inference_level": level, "metric": metric_col, "metric_label": metric_desc,
                    "contrast_type": "projection_synergy",
                    "contrast_name": f"Delta_syn({p}) = g({p}) - g(No-Proj)",
                    "proj_A": p, "proj_B": "No-Proj (s=0)",
                    "M1_A_mean_pct": float(m1_map[p].mean()), "M1_A_sd_pct": float(m1_map[p].std(ddof=1)) if len(m1_map[p])>1 else 0.0,
                    "M12_A_mean_pct": float(m12_map[p].mean()), "M12_A_sd_pct": float(m12_map[p].std(ddof=1)) if len(m12_map[p])>1 else 0.0,
                    "g_A_mean_pp": st_g["mean_pp"],
                    **st_ds,
                    "p_holm_2primary": np.nan,
                })

            # 2. Primary paired contrasts: g(B) - g(RefPCA), g(B) - g(VarMatch), plus M=12 & M=1 direct contrasts
            primary_pairs = [
                ("g(Ours-LowFreq) - g(Reference-PCA-32)", g_map["Ours-LowFreq (s=32)"] - g_map["Reference-PCA-32"], "Ours-LowFreq (s=32)", "Reference-PCA-32", "primary_g_contrast"),
                ("g(Ours-LowFreq) - g(Variance-Matched-32)", g_map["Ours-LowFreq (s=32)"] - g_map["Variance-Matched-32"], "Ours-LowFreq (s=32)", "Variance-Matched-32", "primary_g_contrast"),
            ]
            p_prim = [paired_t_summary(v)["p_value"] for _, v, _, _, _ in primary_pairs]
            p_prim_holm = holm_adjust(p_prim)

            for idx_p, (cname, vec, pa, pb, ctype) in enumerate(primary_pairs):
                st = paired_t_summary(vec)
                contrast_rows.append({
                    "scope": scope, "inference_level": level, "metric": metric_col, "metric_label": metric_desc,
                    "contrast_type": ctype, "contrast_name": cname, "proj_A": pa, "proj_B": pb,
                    "M1_A_mean_pct": float(m1_map[pa].mean()), "M1_A_sd_pct": float(m1_map[pa].std(ddof=1)) if len(m1_map[pa])>1 else 0.0,
                    "M12_A_mean_pct": float(m12_map[pa].mean()), "M12_A_sd_pct": float(m12_map[pa].std(ddof=1)) if len(m12_map[pa])>1 else 0.0,
                    "g_A_mean_pp": float(g_map[pa].mean()),
                    **st,
                    "p_holm_2primary": p_prim_holm[idx_p],
                })

            # Secondary contrasts: M=12 direct, M=1 direct, RefPCA vs VarMatch, B vs INSID3/Rand/No-Proj
            extra_pairs = [
                ("M12: Ours-LowFreq - Reference-PCA-32", m12_map["Ours-LowFreq (s=32)"] - m12_map["Reference-PCA-32"], "Ours-LowFreq (s=32)", "Reference-PCA-32", "direct_M12_contrast"),
                ("M12: Ours-LowFreq - Variance-Matched-32", m12_map["Ours-LowFreq (s=32)"] - m12_map["Variance-Matched-32"], "Ours-LowFreq (s=32)", "Variance-Matched-32", "direct_M12_contrast"),
                ("M12: Ours-LowFreq - No-Proj", m12_map["Ours-LowFreq (s=32)"] - m12_map["No-Proj (s=0)"], "Ours-LowFreq (s=32)", "No-Proj (s=0)", "direct_M12_contrast"),
                ("M12: Ours-LowFreq - Rand-Proj", m12_map["Ours-LowFreq (s=32)"] - m12_map["Rand-Proj (s=32)"], "Ours-LowFreq (s=32)", "Rand-Proj (s=32)", "direct_M12_contrast"),
                ("M12: Ours-LowFreq - INSID3-Noise", m12_map["Ours-LowFreq (s=32)"] - m12_map["INSID3-Noise (s=32)"], "Ours-LowFreq (s=32)", "INSID3-Noise (s=32)", "direct_M12_contrast"),
                ("M12: Reference-PCA-32 - Variance-Matched-32", m12_map["Reference-PCA-32"] - m12_map["Variance-Matched-32"], "Reference-PCA-32", "Variance-Matched-32", "direct_M12_contrast"),
                ("M12: Reference-PCA-32 - No-Proj", m12_map["Reference-PCA-32"] - m12_map["No-Proj (s=0)"], "Reference-PCA-32", "No-Proj (s=0)", "direct_M12_contrast"),
                ("M12: Variance-Matched-32 - No-Proj", m12_map["Variance-Matched-32"] - m12_map["No-Proj (s=0)"], "Variance-Matched-32", "No-Proj (s=0)", "direct_M12_contrast"),
                ("M1: Ours-LowFreq - Reference-PCA-32", m1_map["Ours-LowFreq (s=32)"] - m1_map["Reference-PCA-32"], "Ours-LowFreq (s=32)", "Reference-PCA-32", "direct_M1_contrast"),
                ("M1: Ours-LowFreq - Variance-Matched-32", m1_map["Ours-LowFreq (s=32)"] - m1_map["Variance-Matched-32"], "Ours-LowFreq (s=32)", "Variance-Matched-32", "direct_M1_contrast"),
                ("g(Reference-PCA-32) - g(Variance-Matched-32)", g_map["Reference-PCA-32"] - g_map["Variance-Matched-32"], "Reference-PCA-32", "Variance-Matched-32", "secondary_g_contrast"),
            ]
            # Also Holm-adjust the two M12 primary contrasts
            p_m12_holm = holm_adjust([paired_t_summary(extra_pairs[0][1])["p_value"], paired_t_summary(extra_pairs[1][1])["p_value"]])
            for idx_e, (cname, vec, pa, pb, ctype) in enumerate(extra_pairs):
                st = paired_t_summary(vec)
                contrast_rows.append({
                    "scope": scope, "inference_level": level, "metric": metric_col, "metric_label": metric_desc,
                    "contrast_type": ctype, "contrast_name": cname, "proj_A": pa, "proj_B": pb,
                    "M1_A_mean_pct": float(m1_map[pa].mean()), "M1_A_sd_pct": float(m1_map[pa].std(ddof=1)) if len(m1_map[pa])>1 else 0.0,
                    "M12_A_mean_pct": float(m12_map[pa].mean()), "M12_A_sd_pct": float(m12_map[pa].std(ddof=1)) if len(m12_map[pa])>1 else 0.0,
                    "g_A_mean_pp": float(g_map[pa].mean()),
                    **st,
                    "p_holm_2primary": p_m12_holm[idx_e] if idx_e < 2 else np.nan,
                })

    _add_contrast_block("All-27", df, "seed")
    _add_contrast_block("All-27", df, "category")
    _add_contrast_block("MVTec-AD (15)", df[df["dataset"] == "mvtec_ad"], "seed")
    _add_contrast_block("MVTec-AD (15)", df[df["dataset"] == "mvtec_ad"], "category")
    _add_contrast_block("VisA (12)", df[df["dataset"] == "visa"], "seed")
    _add_contrast_block("VisA (12)", df[df["dataset"] == "visa"], "category")
    _add_contrast_block("mvtec_ad/transistor", df[(df["dataset"] == "mvtec_ad") & (df["category"] == "transistor")], "seed")

    # P-AUPR direct comparison between the two new projections (baselines lack P-AUPR in tip_mod1)
    df_new_b = df[df["projection"].isin(["Reference-PCA-32", "Variance-Matched-32"])].copy()
    df_new_b["P-AUPR"] = df_new_b["P-AUPR"].astype(float)
    piv_pa = df_new_b.pivot_table(index="seed", columns=["projection", "num_clusters"], values="P-AUPR", aggfunc="mean")
    for label_pa, vec_pa in [
        ("M12: Reference-PCA-32 - Variance-Matched-32 (P-AUPR; baselines NA)", (piv_pa[("Reference-PCA-32", 12)] - piv_pa[("Variance-Matched-32", 12)]).values * 100.0),
        ("g(Reference-PCA-32) - g(Variance-Matched-32) (P-AUPR; baselines NA)", ((piv_pa[("Reference-PCA-32", 12)] - piv_pa[("Reference-PCA-32", 1)]) - (piv_pa[("Variance-Matched-32", 12)] - piv_pa[("Variance-Matched-32", 1)])).values * 100.0),
    ]:
        st = paired_t_summary(vec_pa)
        contrast_rows.append({
            "scope": "All-27", "inference_level": "seed", "metric": "P-AUPR", "metric_label": "P-AUPR (new projections only; tip_mod1 baselines NA)",
            "contrast_type": "new_only_P_AUPR", "contrast_name": label_pa,
            "proj_A": "Reference-PCA-32", "proj_B": "Variance-Matched-32",
            "M1_A_mean_pct": float(piv_pa[("Reference-PCA-32", 1)].mean() * 100.0), "M1_A_sd_pct": float(piv_pa[("Reference-PCA-32", 1)].std(ddof=1) * 100.0),
            "M12_A_mean_pct": float(piv_pa[("Reference-PCA-32", 12)].mean() * 100.0), "M12_A_sd_pct": float(piv_pa[("Reference-PCA-32", 12)].std(ddof=1) * 100.0),
            "g_A_mean_pp": float((piv_pa[("Reference-PCA-32", 12)] - piv_pa[("Reference-PCA-32", 1)]).mean() * 100.0),
            **st, "p_holm_2primary": np.nan,
        })

    df_con = pd.DataFrame(contrast_rows)
    df_con.to_csv(OUT_DIR / "B_contrasts.csv", index=False)

    print("\n=== EXPERIMENT B SUMMARY (All-27, 1-shot, 5 seeds, Table II(b) protocol) ===")
    print("\n--- Subspace Diagnostics (Mean across 135 cat*seed splits) ---")
    for p in projs_order:
        s = df_diag[df_diag["projection"] == p]
        ov = pd.to_numeric(s["overlap_with_B_frob"], errors="coerce").mean()
        cm = pd.to_numeric(s["principal_cos_mean"], errors="coerce").mean()
        c8 = pd.to_numeric(s["principal_cos_top8"], errors="coerce").mean()
        print(
            f"  {p:22s} | e(Q)={s['e_Q_centered_var_removed'].mean()*100:6.2f}% (err={s['var_match_err_vs_B_pp'].abs().max():.2e}pp) | "
            f"uncent={s['uncentered_energy_removed'].mean()*100:5.2f}% | mean={s['mean_vector_energy_removed'].mean()*100:5.2f}% | "
            f"grid={s['spatial_mean_grid_var_removed'].mean()*100:5.2f}% | "
            f"overlapB={ov if np.isfinite(ov) else -1:6.4f} (cos={cm if np.isfinite(cm) else -1:.3f}, top8={c8 if np.isfinite(c8) else -1:.3f}) | "
            f"r_M1={s['actual_rank_M1'].mean():5.1f}, r_M12={s['actual_mean_rank_M12'].mean():5.1f} (tot={s['actual_total_rank_M12'].mean():6.1f})"
        )

    print("\n--- Primary Seed-Level Results (All-27, df=4) ---")
    for metric_col in ("I-AUROC", "PRO", "P-AUROC", "Composite"):
        print(f"\n  Metric: {metric_col}")
        sub_syn = df_con[(df_con["scope"]=="All-27")&(df_con["inference_level"]=="seed")&(df_con["metric"]==metric_col)&(df_con["contrast_type"]=="projection_synergy")]
        for _, r in sub_syn.iterrows():
            print(f"    {r['proj_A']:22s}: M1={r['M1_A_mean_pct']:.2f}, M12={r['M12_A_mean_pct']:.2f}, g={r['g_A_mean_pp']:+.2f}, d_syn={r['mean_pp']:+.2f} +/- {r['sd_pp']:.2f} [{r['ci95_lo_pp']:+.2f},{r['ci95_hi_pp']:+.2f}] p={r['p_value']:.4f}")
        sub_pr = df_con[(df_con["scope"]=="All-27")&(df_con["inference_level"]=="seed")&(df_con["metric"]==metric_col)&(df_con["contrast_type"].isin(["primary_g_contrast", "direct_M12_contrast"]))]
        for _, r in sub_pr.head(4).iterrows():
            print(f"    CONTRAST {r['contrast_name']:42s}: {r['mean_pp']:+.2f} +/- {r['sd_pp']:.2f} [{r['ci95_lo_pp']:+.2f},{r['ci95_hi_pp']:+.2f}] p={r['p_value']:.4f} p_holm={r['p_holm_2primary']:.4f}")

    print("\n--- Category-Level Sensitivity (All-27 df=26, MVTec-15, VisA-12, transistor) on I-AUROC ---")
    for sc, lv in [("All-27", "category"), ("MVTec-AD (15)", "category"), ("VisA (12)", "category"), ("mvtec_ad/transistor", "seed")]:
        sub_c = df_con[(df_con["scope"]==sc)&(df_con["inference_level"]==lv)&(df_con["metric"]=="I-AUROC")&(df_con["contrast_type"].isin(["primary_g_contrast", "direct_M12_contrast"]))]
        print(f"  Scope={sc} ({lv}):")
        for _, r in sub_c.head(4).iterrows():
            print(f"    {r['contrast_name']:42s}: {r['mean_pp']:+.2f} [{r['ci95_lo_pp']:+.2f},{r['ci95_hi_pp']:+.2f}] p={r['p_value']:.4f} W/T/L={int(r['wins_pos'])}/{int(r['ties_zero'])}/{int(r['losses_neg'])}")

    return {"expB_n_cells": len(df), "expB_n_diag": len(df_diag)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expA_only", action="store_true")
    parser.add_argument("--expB_only", action="store_true")
    args = parser.parse_args()

    out = {}
    if not args.expB_only:
        out.update(analyze_exp_a())
    if not args.expA_only:
        out.update(analyze_exp_b())
    (OUT_DIR / "stats_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
