#!/usr/bin/env python3
"""
Exp 3: Controlled Pose-Counterfactual Audit including LocalSubspaceAD.

Reuses the exact 6 three-regime categories from Module 2 (1-shot, seed=0):
  - Non-Stationary Multi-Part: visa/pcb1, mvtec_ad/hazelnut, mvtec_ad/cable
  - Stationary Texture:        mvtec_ad/carpet, mvtec_ad/wood
  - Strictly Aligned Object:   mvtec_ad/transistor

Conditions:
  - Shift-0p (Delta=0 Aligned)
  - Shift-4p (64px horizontal shift, BORDER_REFLECT_101)
  - Rot-90   (90-deg CW rotation, zero interpolation)

Methods:
  1. LocalSubspaceAD (K=128, Raw)
  2. LocalSubspaceAD (K=128, + Debias s=32)
  3. DPLM-AD (M=12, + Debias s=32)

Outputs:
  - results/localsubspace_pose_audit_raw.csv
  - results/localsubspace_pose_audit_report.md
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
)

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
from lrm_ad.manifold import LocalRiemannianManifold, normalize_sphere
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
)
from scripts.run_paper_main_5seed import (
    DEFAULT_TEST_CACHE_DIR,
    load_or_extract_test_features,
)
from scripts.run_tip_mechanism_study import _shift_image_and_mask
from src.local_subspace_ad import (
    DPLM_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
    LocalSubspaceAD,
    extract_multilayer_features,
    extract_train_kshot_dual,
    fit_multilayer_debiasers,
    load_or_extract_test_multilayer,
)
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.post_process.scoring import post_process_map

COLS = [
    "regime",
    "dataset",
    "category",
    "method",
    "shift_tag",
    "k_eff",
    "spatial_nmi",
    "cluster_agreement",
    "cluster_ari",
    "normal_score_orig",
    "normal_score_shifted",
    "score_drift_pct",
    "fpr_at_95tpr_orig",
    "fpr_at_95tpr_shifted",
    "full_i_auroc",
]

TARGETS = [
    ("Non-Stationary Multi-Part", "visa", "pcb1"),
    ("Non-Stationary Multi-Part", "mvtec_ad", "hazelnut"),
    ("Non-Stationary Multi-Part", "mvtec_ad", "cable"),
    ("Stationary Texture", "mvtec_ad", "carpet"),
    ("Stationary Texture", "mvtec_ad", "wood"),
    ("Strictly Aligned Object", "mvtec_ad", "transistor"),
]

SHIFT_TAGS = ["Shift-0p", "Shift-4p", "Rot-90"]

METHOD_ORDER = [
    "LocalSubspaceAD (K=128, Raw)",
    "LocalSubspaceAD (K=128, + Debias s=32)",
    "DPLM-AD (M=12, + Debias s=32)",
]


def load_done(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {
        (str(r["dataset"]), str(r["category"]), str(r["method"]), str(r["shift_tag"]))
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


def write_report(raw_csv: Path, report_path: Path) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    if df.empty:
        return

    lines: List[str] = []
    lines.append("# 实验 3 报告：姿态错位反事实审计（纳入 LocalSubspaceAD）")
    lines.append("")
    lines.append(
        "*(6 个三象限代表类别，1-shot, `seed=0`，`dinov3_vitl16 @ 512px`，`Shift-0p / Shift-4p (64px) / Rot-90°`)*"
    )
    lines.append("")

    # Table 1: Overall & Regime-aggregated summary
    lines.append("## 一、按三象限与全 6 类汇总表")
    lines.append("")
    for scope_title, sub_scope in [
        ("All 6 Categories", df),
        ("Non-Stationary Multi-Part (pcb1, hazelnut, cable)", df[df["regime"] == "Non-Stationary Multi-Part"]),
        ("Stationary Texture (carpet, wood)", df[df["regime"] == "Stationary Texture"]),
        ("Strictly Aligned Object (transistor)", df[df["regime"] == "Strictly Aligned Object"]),
    ]:
        if sub_scope.empty:
            continue
        lines.append(f"### {scope_title}")
        lines.append("")
        lines.append(
            "| Method | Condition | Spatial-NMI | Agreement (%) | ARI | ΔScore (%) | FPR@95TPR (Orig→Shift) | Full I-AUROC (%) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in METHOD_ORDER:
            for st in SHIFT_TAGS:
                s = sub_scope[(sub_scope["method"] == m) & (sub_scope["shift_tag"] == st)]
                if s.empty:
                    continue
                nmi = float(s["spatial_nmi"].mean())
                agr = float(s["cluster_agreement"].mean())
                ari = float(s["cluster_ari"].mean())
                drf = float(s["score_drift_pct"].mean())
                fp0 = float(s["fpr_at_95tpr_orig"].mean()) * 100.0
                fp1 = float(s["fpr_at_95tpr_shifted"].mean()) * 100.0
                iauc = float(s["full_i_auroc"].mean()) * 100.0
                lines.append(
                    f"| {m} | `{st}` | {nmi:.3f} | {agr:.2f} | {ari:.3f} | "
                    f"{drf:+.2f}% | {fp0:.1f}% → {fp1:.1f}% | **{iauc:.2f}** |"
                )
        lines.append("")

    # Table 2: Per-category breakdown
    lines.append("## 二、逐类详细审计明细")
    lines.append("")
    lines.append(
        "| Regime | Category | Method | Condition | K_eff | Spatial-NMI | Agree (%) | ARI | ΔScore (%) | FPR (0→Shift) | I-AUROC (%) |"
    )
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for _, ds_name, cat in TARGETS:
        for m in METHOD_ORDER:
            for st in SHIFT_TAGS:
                s = df[(df["dataset"] == ds_name) & (df["category"] == cat) & (df["method"] == m) & (df["shift_tag"] == st)]
                if s.empty:
                    continue
                r = s.iloc[0]
                lines.append(
                    f"| {r['regime']} | `{cat}` | {m} | `{st}` | {int(r['k_eff'])} | "
                    f"{r['spatial_nmi']:.3f} | {r['cluster_agreement']:.2f} | {r['cluster_ari']:.3f} | "
                    f"{r['score_drift_pct']:+.2f}% | {r['fpr_at_95tpr_orig']*100:.1f}%→{r['fpr_at_95tpr_shifted']*100:.1f}% | "
                    f"**{r['full_i_auroc']*100:.2f}** |"
                )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 3: Pose Counterfactual Audit with LocalSubspaceAD.")
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--raw_csv", type=str, default="results/localsubspace_pose_audit_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/localsubspace_pose_audit_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    ds_paths = {
        "mvtec_ad": str(REPO_ROOT / args.mvtec_root),
        "visa": str(REPO_ROOT / args.visa_root),
    }
    lsad_cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "paper_test_cache_dinov3_vitl16_512_L16_20_24"

    # 4x4 spatial quadrant labels on 32x32 patch grid
    q_grid = np.zeros((32, 32), dtype=np.int64)
    for r in range(32):
        for c in range(32):
            q_grid[r, c] = (r // 8) * 4 + (c // 8)
    q_flat = q_grid.ravel()

    print("=" * 86)
    print("[Exp 3] Controlled Pose-Counterfactual Audit (6 Categories, 1-shot, seed=0)")
    print("=" * 86)

    extractor = FeatureExtractor(
        "dinov3_vitl16",
        backend="torch_hub",
        weights_path=DEFAULT_DINOV3_WEIGHTS,
        hub_repo_dir=DEFAULT_DINOV3_REPO,
        device=device,
    )
    deb_dplm = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=list(DPLM_LAYERS_0INDEXED), agg_method="mean")
    deb_lsad = fit_multilayer_debiasers(
        extractor,
        resolution=args.image_res,
        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_multilayer_L16_20_24",
        probe_seed=0,
    )
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)

    done = load_done(raw_csv)
    t_all = time.perf_counter()

    for idx_c, (regime, ds_name, cat) in enumerate(TARGETS, 1):
        if all((ds_name, cat, m, st) in done for m in METHOD_ORDER for st in SHIFT_TAGS):
            print(f"  [{idx_c}/6] {ds_name}/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        ds_root = ds_paths[ds_name]
        handler = get_dataset_handler(ds_name, ds_root, cat)
        test_paths = handler.get_test_paths()
        img_labels = np.array(
            [0 if ("good" in Path(p).parts or "Normal" in Path(p).parts) else 1 for p in test_paths],
            dtype=np.int64,
        )
        norm_idx = np.where(img_labels == 0)[0]
        anom_idx = np.where(img_labels == 1)[0]

        base_pils = [Image.open(p).convert("RGB") for p in test_paths]
        base_masks = []
        for p in test_paths:
            gp = handler.get_ground_truth_path(p)
            if not gp or not os.path.exists(gp):
                base_masks.append(np.zeros((args.image_res, args.image_res), dtype=np.uint8))
            else:
                gt_pil = Image.open(gp).convert("L").resize(
                    (args.image_res, args.image_res), Image.Resampling.NEAREST
                )
                base_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

        # Fit all 3 models ONCE on identical clean 1-shot seed=0 reference set
        tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
            extractor,
            handler.get_train_paths(),
            cat=cat,
            k_shot=1,
            seed=0,
            image_res=args.image_res,
            aug_count=args.aug_count,
            batch_size=args.batch_size,
        )

        lsad_raw = LocalSubspaceAD(
            n_clusters=128,
            tau=0.99,
            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
            ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
            crop_border_2=True,
            debiasers=None,
            chunk_size=16,
            seed=0,
            device=device,
        ).fit(tr_lsad_dict)

        lsad_deb = LocalSubspaceAD(
            n_clusters=128,
            tau=0.99,
            layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
            ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
            crop_border_2=True,
            debiasers=deb_lsad,
            chunk_size=16,
            seed=0,
            device=device,
        ).fit(tr_lsad_dict)

        tr_dplm_t = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
        tr_dplm_deb, _ = deb_dplm.transform(tr_dplm_t)
        mf_dplm = LocalRiemannianManifold(
            n_clusters=12,
            tau=0.95,
            r_max=192,
            shrinkage="oas",
            metric="cone_euclidean",
            seed=0,
            device=device,
        ).fit(tr_dplm_deb)

        # Extract test features for Shift-0p, Shift-4p, Rot-90
        union_layers = sorted(set(DPLM_LAYERS_0INDEXED) | set(LOCAL_SUBSPACE_LAYERS_0INDEXED))
        shift_dplm: Dict[str, torch.Tensor] = {}
        shift_lsad: Dict[str, Dict[int, torch.Tensor]] = {}

        for st in SHIFT_TAGS:
            if st == "Shift-0p":
                te_d = load_or_extract_test_features(
                    extractor,
                    ds_name,
                    ds_root,
                    cat,
                    args.image_res,
                    list(DPLM_LAYERS_0INDEXED),
                    args.batch_size,
                    device,
                    cache_dir=DEFAULT_TEST_CACHE_DIR,
                )
                te_l = load_or_extract_test_multilayer(
                    extractor,
                    ds_name,
                    ds_root,
                    cat,
                    image_res=args.image_res,
                    layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                    batch_size=args.batch_size,
                    device=device,
                    cache_dir=lsad_cache_dir,
                )
                shift_dplm[st] = te_d["test_raw_t"]
                shift_lsad[st] = te_l["test_layers"]
            else:
                sh_pils = [
                    _shift_image_and_mask(pi, mi, st, args.image_res)[0]
                    for pi, mi in zip(base_pils, base_masks)
                ]
                lf_all, _ = extract_multilayer_features(
                    extractor, sh_pils, res=args.image_res, layers=union_layers, batch_size=args.batch_size
                )
                shift_dplm[st] = torch.stack([lf_all[l] for l in DPLM_LAYERS_0INDEXED], dim=0).mean(dim=0)
                shift_lsad[st] = {l: lf_all[l] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}

        print(f"\n  [{idx_c}/6] {ds_name}/{cat} ({regime}, N_norm={len(norm_idx)}, N_anom={len(anom_idx)})")

        def _eval_and_log(
            method_name: str,
            k_eff: int,
            assign_fn,
            score_fn,
        ) -> None:
            c0_norm = assign_fn("Shift-0p", norm_idx)  # [N_norm, 32, 32]
            static_nmi = float(
                np.mean([normalized_mutual_info_score(q_flat, c0_norm[i].ravel()) for i in range(c0_norm.shape[0])])
            )
            scores_orig = score_fn("Shift-0p", valid_patch_x_start=0)
            norm_score_orig = float(np.mean(scores_orig[norm_idx]))
            thr_95tpr = float(np.quantile(scores_orig[anom_idx], 0.05))
            fpr_orig = float(np.mean(scores_orig[norm_idx] >= thr_95tpr))

            for st in SHIFT_TAGS:
                if (ds_name, cat, method_name, st) in done:
                    continue
                cst_norm = assign_fn(st, norm_idx)
                if st == "Shift-0p":
                    agree_pct = 100.0
                    ari_val = 1.0
                    valid_px_start = 0
                elif st == "Rot-90":
                    cst_aligned = np.rot90(cst_norm, k=1, axes=(1, 2))
                    agree_pct = float(np.mean(cst_aligned == c0_norm)) * 100.0
                    ari_val = float(
                        np.mean([adjusted_rand_score(c0_norm[i].ravel(), cst_aligned[i].ravel()) for i in range(c0_norm.shape[0])])
                    )
                    valid_px_start = 0
                else:
                    delta_p = int(st.split("-")[1].replace("p", ""))
                    orig_ov = c0_norm[:, :, : 32 - delta_p]
                    sh_ov = cst_norm[:, :, delta_p:]
                    agree_pct = float(np.mean(sh_ov == orig_ov)) * 100.0
                    ari_val = float(
                        np.mean([adjusted_rand_score(orig_ov[i].ravel(), sh_ov[i].ravel()) for i in range(c0_norm.shape[0])])
                    )
                    valid_px_start = delta_p

                scores_st = score_fn(st, valid_patch_x_start=valid_px_start)
                norm_score_st = float(np.mean(scores_st[norm_idx]))
                drift_pct = (norm_score_st - norm_score_orig) / max(norm_score_orig, 1e-12) * 100.0
                fpr_st = float(np.mean(scores_st[norm_idx] >= thr_95tpr))
                auroc_st = float(roc_auc_score(img_labels, scores_st))

                append_row(
                    raw_csv,
                    {
                        "regime": regime,
                        "dataset": ds_name,
                        "category": cat,
                        "method": method_name,
                        "shift_tag": st,
                        "k_eff": k_eff,
                        "spatial_nmi": static_nmi,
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
                done.add((ds_name, cat, method_name, st))

            print(
                f"    {method_name:38s} | K={k_eff:3d} | NMI={static_nmi:.3f} | "
                f"0p I-AUC={roc_auc_score(img_labels, scores_orig)*100:.2f} | FPR0={fpr_orig*100:.1f}%"
            )

        # 1 & 2: LocalSubspaceAD Raw and + Debias (s=32)
        for m_name, model in [
            (METHOD_ORDER[0], lsad_raw),
            (METHOD_ORDER[1], lsad_deb),
        ]:
            def _make_lsad_fns(mdl: LocalSubspaceAD):
                def _assign(st_tag: str, idxs: np.ndarray) -> np.ndarray:
                    ref_t = shift_lsad[st_tag][LOCAL_SUBSPACE_REF_LAYER_0INDEXED][idxs]  # [N, 32, 32, D]
                    return mdl.assign_clusters(ref_t)

                def _score(st_tag: str, valid_patch_x_start: int = 0) -> np.ndarray:
                    tl = shift_lsad[st_tag]
                    n_b = int(tl[LOCAL_SUBSPACE_REF_LAYER_0INDEXED].shape[0])
                    out = np.zeros(n_b, dtype=np.float64)
                    for i in range(n_b):
                        xi = {l: tl[l][i] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
                        pm = mdl.score_patches(xi).detach().cpu().numpy().astype(np.float32)
                        # Apply official DINOv3 border-2 exclusion and valid interior shift region
                        x0 = max(2, valid_patch_x_start)
                        pm_valid = pm[2:-2, x0:-2]
                        h_v, w_v = pm_valid.shape
                        amap = post_process_map(pm_valid, (h_v * 16, w_v * 16), blur=True)
                        out[i] = float(tvar_image_score(amap, rho=1.0))
                    return out
                return _assign, _score

            afn, sfn = _make_lsad_fns(model)
            _eval_and_log(m_name, model.k_eff_, afn, sfn)

        # 3: DPLM-AD (M=12, + Debias s=32, Graph Diffusion)
        def _assign_dplm(st_tag: str, idxs: np.ndarray) -> np.ndarray:
            fp_raw = shift_dplm[st_tag][idxs].to(device=device, dtype=torch.float32)
            fp_deb, _ = deb_dplm.transform(fp_raw)
            n_b, h_p, w_p, d_p = fp_deb.shape
            u = normalize_sphere(fp_deb.reshape(-1, d_p))
            return (u @ mf_dplm.centroids_.T).argmax(dim=-1).reshape(n_b, h_p, w_p).cpu().numpy()

        def _score_dplm(st_tag: str, valid_patch_x_start: int = 0) -> np.ndarray:
            fp_raw = shift_dplm[st_tag]
            n_b = int(fp_raw.shape[0])
            out = np.zeros(n_b, dtype=np.float64)
            valid_px = valid_patch_x_start * 16
            for i in range(n_b):
                fr = fp_raw[i].to(device=device, dtype=torch.float32)
                fd, _ = deb_dplm.transform(fr)
                s0 = mf_dplm.score(fd, k_c=mf_dplm.num_clusters_fitted, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
                s_d = diffuser.diffuse(fr, s0)
                amap = upsample_anomaly_map(s_d, target_size=(args.image_res, args.image_res)).detach().cpu().numpy().astype(np.float32)
                amap_eval = amap[:, valid_px:] if valid_px > 0 else amap
                out[i] = float(tvar_image_score(amap_eval, rho=1.0))
            return out

        _eval_and_log(METHOD_ORDER[2], mf_dplm.num_clusters_fitted, _assign_dplm, _score_dplm)
        print(f"  --> {ds_name}/{cat} finished in {time.perf_counter() - t_cat:.1f}s")
        write_report(raw_csv, report_path)

    write_report(raw_csv, report_path)
    print(f"\n[Exp 3 Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
