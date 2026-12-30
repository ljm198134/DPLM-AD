#!/usr/bin/env python3
"""
IEEE TIP / TII Strengthening Experiments — Script 2:
  Part A: Edge-Preserving Graph Diffusion Hyperparameter Sensitivity (All 27 categories, 1-shot, seed=0)
    - Reuses cached `F_test` and computes initial residual maps `s0` ONCE per category.
    - Single-factor & grid sweeps around locked default (w_g=5, tau_g=0.1, eta=0.5, T=3):
        1. Steps T in {0 (none), 1, 2, 3, 5, 7}
        2. Damping eta in {0.2, 0.35, 0.5, 0.65, 0.8}
        3. Window w_g in {3, 5, 7} x Temperature tau_g in {0.05, 0.1, 0.2}

  Part B: Industrial Production-Line Perturbation Robustness Stress Test
          (6 representative classes: cable, hazelnut, screw, pcb1, pcb2, pcb4; 1-shot, seed=0)
    - Clean reference image used to fit SubspaceAD vs Ours (Euclid-M12, s=32) ONCE.
    - Perturbations applied ONLY to test images (deterministic per-image seed):
        1. Illumination / Gamma drift: Gamma=0.8, Gamma=1.25, Bright=+20%, Bright=-20%
        2. Sensor Gaussian noise: sigma=0.03, sigma=0.06 (on [0, 1] normalized RGB)
        3. In-plane pose jitter: random rotation in [-15 deg, +15 deg] (BORDER_REPLICATE
           on RGB + synchronized INTER_NEAREST rotation on GT mask)

Outputs:
  - results/diff_sensitivity_raw.csv
  - results/robustness_stress_raw.csv
  - results/diff_and_robustness_report.md
"""

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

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
    extract_train_kshot,
    load_or_extract_test_features,
    run_ours_lrm_ad,
    run_subspace_ad,
)
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.core.pca import PCAModel
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.post_process.scoring import (
    calculate_anomaly_scores,
    post_process_map,
)

DIFF_COLS = [
    "dataset",
    "category",
    "w_g",
    "tau_g",
    "eta",
    "T",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "Diff_Post (ms/img)",
]

ROB_COLS = [
    "dataset",
    "category",
    "perturbation",
    "method",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
]

ROB_TARGETS = [
    ("mvtec_ad", "cable"),
    ("mvtec_ad", "hazelnut"),
    ("mvtec_ad", "screw"),
    ("visa", "pcb1"),
    ("visa", "pcb2"),
    ("visa", "pcb4"),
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


def load_done_diff(path: Path) -> set:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return {
        (str(r["dataset"]), str(r["category"]), int(r["w_g"]), float(r["tau_g"]), float(r["eta"]), int(r["T"]))
        for _, r in df.iterrows()
    }


def load_done_rob(path: Path) -> set:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return {(str(r["dataset"]), str(r["category"]), str(r["perturbation"]), str(r["method"])) for _, r in df.iterrows()}


@torch.no_grad()
def run_part_a_diffusion_sensitivity(
    extractor: FeatureExtractor,
    deb_s32: OrthogonalPositionDebiaser,
    layers: List[int],
    ds_paths: Dict[str, str],
    raw_csv: Path,
    image_res: int,
    aug_count: int,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    print("\n" + "=" * 84)
    print(">>> PART A: Graph Diffusion Hyperparameter Sensitivity (All 27 Categories, 1-shot, seed=0)")
    print("=" * 84)

    # Unique (w_g, tau_g, eta, T) configurations covering:
    #   1) T in {0, 1, 2, 3, 5, 7} @ (w=5, tau=0.1, eta=0.5)
    #   2) eta in {0.2, 0.35, 0.5, 0.65, 0.8} @ (w=5, tau=0.1, T=3)
    #   3) full 3x3 grid w_g in {3, 5, 7} x tau_g in {0.05, 0.1, 0.2} @ (eta=0.5, T=3)
    cfg_set = set()
    for t_val in (0, 1, 2, 3, 5, 7):
        cfg_set.add((5, 0.1, 0.5, t_val))
    for eta_val in (0.2, 0.35, 0.5, 0.65, 0.8):
        cfg_set.add((5, 0.1, eta_val, 3))
    for w_val in (3, 5, 7):
        for tau_val in (0.05, 0.1, 0.2):
            cfg_set.add((w_val, tau_val, 0.5, 3))
    configs = sorted(cfg_set)
    print(f"Total unique diffusion configs per category: {len(configs)}")

    done = load_done_diff(raw_csv)
    t_all = time.perf_counter()

    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted([p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"])
        for idx_c, cat in enumerate(cats, 1):
            pending = [c for c in configs if (ds_name, cat, c[0], c[1], c[2], c[3]) not in done]
            if not pending:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: completed, skipping.")
                continue

            t_cat = time.perf_counter()
            handler = get_dataset_handler(ds_name, ds_root, cat)
            te_data = load_or_extract_test_features(
                extractor, ds_name, ds_root, cat, image_res, layers, batch_size, device, cache_dir=DEFAULT_TEST_CACHE_DIR
            )
            tr_np, _ = extract_train_kshot(
                extractor, handler.get_train_paths(), cat, 1, 0, image_res, layers, aug_count, batch_size
            )
            evaluator = FastExactEvaluator(te_data["img_labels"], te_data["gt_masks"], device)

            # Fit Ours (Euclid-M12, s=32) ONCE and compute initial patch anomaly maps s0 ONCE
            tr_t = torch.from_numpy(tr_np).to(device=device, dtype=torch.float32)
            tr_deb, _ = deb_s32.transform(tr_t)
            mf = LocalRiemannianManifold(
                n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=0, device=device
            ).fit(tr_deb)

            n_test = te_data["test_raw_t"].shape[0]
            s0_list = []
            for i in range(n_test):
                f_deb, _ = deb_s32.transform(te_data["test_raw_t"][i].to(device=device, dtype=torch.float32))
                s0_list.append(
                    mf.score(f_deb, k_c=12, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
                )
            s0_all = torch.stack(s0_list, dim=0)  # [N_test, h, w]

            for w_g, tau_g, eta, t_steps in pending:
                diffuser = (
                    EdgePreservingGraphDiffusion(w_g=w_g, tau_g=tau_g, num_steps=t_steps, eta=eta, rho=1.0)
                    if t_steps > 0
                    else None
                )
                _sync_cuda(device)
                t0 = time.perf_counter()
                maps, img_scores = [], []
                for i in range(n_test):
                    s0_i = s0_all[i]
                    if diffuser is not None:
                        f_raw = te_data["test_raw_t"][i].to(device=device, dtype=torch.float32)
                        s_d = diffuser.diffuse(f_raw, s0_i)
                    else:
                        s_d = s0_i
                    amap = (
                        upsample_anomaly_map(s_d, target_size=(image_res, image_res))
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
                    maps.append(amap)
                    img_scores.append(float(tvar_image_score(amap, rho=1.0)))
                _sync_cuda(device)
                post_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_test, 1)

                met = evaluator.evaluate(maps, img_scores)
                append_csv(
                    raw_csv,
                    DIFF_COLS,
                    {
                        "dataset": ds_name,
                        "category": cat,
                        "w_g": w_g,
                        "tau_g": tau_g,
                        "eta": eta,
                        "T": t_steps,
                        **met,
                        "Diff_Post (ms/img)": post_ms,
                    },
                )
                done.add((ds_name, cat, w_g, tau_g, eta, t_steps))

            print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} ({len(pending)} configs) done in {time.perf_counter()-t_cat:.1f}s")

    print(f"[Part A Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    return pd.read_csv(raw_csv)


def apply_perturbation(
    pil_img: Image.Image,
    gt_mask: np.ndarray,
    pert_name: str,
    rng: np.random.Generator,
    image_res: int,
) -> Tuple[Image.Image, np.ndarray]:
    """
    Apply industrial production-line perturbation strictly to a test image (and synchronized
    rotation to its GT mask when geometric jitter is applied).
    """
    img_rs = pil_img.resize((image_res, image_res), Image.Resampling.BILINEAR)
    arr = np.asarray(img_rs, dtype=np.float32) / 255.0

    if pert_name == "Clean":
        return img_rs, gt_mask
    elif pert_name == "Gamma-0.80":
        out = np.power(np.clip(arr, 1e-6, 1.0), 0.80)
        return Image.fromarray((np.clip(out, 0, 1) * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Gamma-1.25":
        out = np.power(np.clip(arr, 1e-6, 1.0), 1.25)
        return Image.fromarray((np.clip(out, 0, 1) * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Bright-+20%":
        out = np.clip(arr * 1.20, 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Bright--20%":
        out = np.clip(arr * 0.80, 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Noise-0.03":
        noise = rng.normal(0.0, 0.03, size=arr.shape).astype(np.float32)
        out = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Noise-0.06":
        noise = rng.normal(0.0, 0.06, size=arr.shape).astype(np.float32)
        out = np.clip(arr + noise, 0.0, 1.0)
        return Image.fromarray((out * 255.0).round().astype(np.uint8)), gt_mask
    elif pert_name == "Rot-±15deg":
        angle = float(rng.uniform(-15.0, 15.0))
        h, w = image_res, image_res
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        img_u8 = np.asarray(img_rs, dtype=np.uint8)
        rot_img = cv2.warpAffine(
            img_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        rot_mask = cv2.warpAffine(
            gt_mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        return Image.fromarray(rot_img), (rot_mask > 0).astype(np.uint8)
    else:
        raise ValueError(f"Unknown perturbation: {pert_name}")


@torch.no_grad()
def run_part_b_robustness(
    extractor: FeatureExtractor,
    deb_s32: OrthogonalPositionDebiaser,
    layers: List[int],
    ds_paths: Dict[str, str],
    raw_csv: Path,
    image_res: int,
    aug_count: int,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    print("\n" + "=" * 84)
    print(">>> PART B: Industrial Perturbation Robustness Stress Test (6 Classes, 1-shot, seed=0)")
    print("=" * 84)

    perturbations = [
        "Clean",
        "Gamma-0.80",
        "Gamma-1.25",
        "Bright-+20%",
        "Bright--20%",
        "Noise-0.03",
        "Noise-0.06",
        "Rot-±15deg",
    ]
    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    done = load_done_rob(raw_csv)
    t_all = time.perf_counter()

    for idx_c, (ds_name, cat) in enumerate(ROB_TARGETS, 1):
        pending_perts = [
            p
            for p in perturbations
            if (ds_name, cat, p, "SubspaceAD") not in done or (ds_name, cat, p, "Ours (LRM-AD)") not in done
        ]
        if not pending_perts:
            print(f"  [{idx_c}/6] {ds_name}/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        ds_root = ds_paths[ds_name]
        handler = get_dataset_handler(ds_name, ds_root, cat)
        test_paths = handler.get_test_paths()
        img_labels = [0 if ("good" in Path(p).parts or "Normal" in Path(p).parts) else 1 for p in test_paths]
        base_pils = [Image.open(p).convert("RGB") for p in test_paths]
        base_masks = []
        for p in test_paths:
            gp = handler.get_ground_truth_path(p)
            if not gp or not os.path.exists(gp):
                base_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
            else:
                gt_pil = Image.open(gp).convert("L").resize((image_res, image_res), Image.Resampling.NEAREST)
                base_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

        # Fit BOTH models ONCE on the CLEAN 1-shot reference pool
        tr_np, _ = extract_train_kshot(
            extractor, handler.get_train_paths(), cat, 1, 0, image_res, layers, aug_count, batch_size
        )
        n_tok, d_raw = tr_np.shape
        batch_tok = 4096

        def _gen():
            for st in range(0, n_tok, batch_tok):
                yield tr_np[st : st + batch_tok]

        pca_params = PCAModel(k=None, ev=0.99, whiten=False).fit(
            _gen, d_raw, n_tok, (n_tok + batch_tok - 1) // batch_tok
        )
        tr_deb, _ = deb_s32.transform(torch.from_numpy(tr_np).to(device=device, dtype=torch.float32))
        mf = LocalRiemannianManifold(
            n_clusters=12, tau=0.95, r_max=192, shrinkage="oas", metric="cone_euclidean", seed=0, device=device
        ).fit(tr_deb)

        print(f"\n  [{idx_c}/6] {ds_name}/{cat} (N_test={len(base_pils)})")
        for pert in pending_perts:
            rng = np.random.default_rng(seed=2026 + idx_c * 100 + perturbations.index(pert))
            pert_pils, pert_masks = [], []
            for pil_i, m_i in zip(base_pils, base_masks):
                pi, mi = apply_perturbation(pil_i, m_i, pert, rng, image_res)
                pert_pils.append(pi)
                pert_masks.append(mi)

            # Extract features for perturbed test set ONCE, shared by SubspaceAD and Ours
            te_chunks = []
            for st in range(0, len(pert_pils), batch_size):
                toks_b, _, _ = extractor.extract_tokens(
                    pert_pils[st : st + batch_size], image_res, layers, "mean", [], False, False, return_saliency=False
                )
                for j in range(toks_b.shape[0]):
                    te_chunks.append(toks_b[j])
            te_np = np.stack(te_chunks, axis=0).astype(np.float32)
            te_t = torch.from_numpy(te_np)
            evaluator = FastExactEvaluator(img_labels, pert_masks, device)

            # 1. SubspaceAD
            if (ds_name, cat, pert, "SubspaceAD") not in done:
                n_te, h_p, w_p, _ = te_np.shape
                m0, sc0 = [], []
                for i in range(n_te):
                    sc = calculate_anomaly_scores(te_np[i].reshape(-1, d_raw), pca_params, "reconstruction", drop_k=0)
                    amap = post_process_map(sc.reshape(h_p, w_p), image_res, blur=True)
                    m0.append(amap)
                    sc0.append(float(tvar_image_score(amap, rho=1.0)))
                met0 = evaluator.evaluate(m0, sc0)
                append_csv(raw_csv, ROB_COLS, {"dataset": ds_name, "category": cat, "perturbation": pert, "method": "SubspaceAD", **met0})
                done.add((ds_name, cat, pert, "SubspaceAD"))
            else:
                met0 = None

            # 2. Ours (LRM-AD)
            if (ds_name, cat, pert, "Ours (LRM-AD)") not in done:
                n_te = te_t.shape[0]
                m1, sc1 = [], []
                for i in range(n_te):
                    f_raw = te_t[i].to(device=device, dtype=torch.float32)
                    f_deb, _ = deb_s32.transform(f_raw)
                    s0 = mf.score(f_deb, k_c=12, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
                    s_d = diffuser.diffuse(f_raw, s0)
                    amap = upsample_anomaly_map(s_d, target_size=(image_res, image_res)).detach().cpu().numpy().astype(np.float32)
                    m1.append(amap)
                    sc1.append(float(tvar_image_score(amap, rho=1.0)))
                met1 = evaluator.evaluate(m1, sc1)
                append_csv(raw_csv, ROB_COLS, {"dataset": ds_name, "category": cat, "perturbation": pert, "method": "Ours (LRM-AD)", **met1})
                done.add((ds_name, cat, pert, "Ours (LRM-AD)"))
            else:
                met1 = None

            if met0 is not None and met1 is not None:
                print(
                    f"    {pert:12s} | SubspaceAD: I={met0['I-AUROC']*100:.2f} Comp={met0['Composite']*100:.2f} "
                    f"| Ours: I={met1['I-AUROC']*100:.2f} ({(met1['I-AUROC']-met0['I-AUROC'])*100:+.2f}) "
                    f"Comp={met1['Composite']*100:.2f} ({(met1['Composite']-met0['Composite'])*100:+.2f})"
                )

        print(f"  --> {ds_name}/{cat} finished in {time.perf_counter()-t_cat:.1f}s")

    print(f"[Part B Done] Finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    return pd.read_csv(raw_csv)


def write_report(df_diff: pd.DataFrame, df_rob: pd.DataFrame, report_path: Path) -> None:
    lines: List[str] = []
    lines.append("# 图扩散超参敏感性（Part A）与工业产线扰动鲁棒性报告（Part B）")
    lines.append("")
    lines.append(
        "*(固定定版配置：`dinov3_vitl16 @ 512px`, `layers=[13..19]`, `Ours = Euclid-M12, s=32, tau=0.95, r_max=192, oas`, "
        "1-shot, `seed=0`)*"
    )
    lines.append("")

    # --- Part A ---
    lines.append("## 一、Part A：保边图流形扩散超参敏感性（All 27 类，1-shot, `seed=0`）")
    lines.append("")

    def _fmt_diff_table(title: str, sub: pd.DataFrame, key_col: str, default_val: Any) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(f"| `{key_col}` | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | PRO (%) | **All-27 Comp (%)** | MVTec Comp (%) | VisA Comp (%) | Diff Post (ms/img) |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for val in sorted(sub[key_col].unique()):
            d = sub[sub[key_col] == val]
            dm = d[d["dataset"] == "mvtec_ad"]
            dv = d[d["dataset"] == "visa"]
            tag = " ★ (Default)" if abs(float(val) - float(default_val)) < 1e-6 else ""
            lines.append(
                f"| **{val}{tag}** | {d['I-AUROC'].mean()*100:.2f} | {d['I-AUPR'].mean()*100:.2f} | "
                f"{d['P-AUROC'].mean()*100:.2f} | {d['PRO'].mean()*100:.2f} | **{d['Composite'].mean()*100:.2f}** | "
                f"{dm['Composite'].mean()*100:.2f} | {dv['Composite'].mean()*100:.2f} | {d['Diff_Post (ms/img)'].mean():.2f} |"
            )
        lines.append("")

    sub_t = df_diff[(df_diff["w_g"] == 5) & (np.isclose(df_diff["tau_g"], 0.1)) & (np.isclose(df_diff["eta"], 0.5))]
    _fmt_diff_table("A.1 扩散步数 `T` 单因素扫描（固定 `w_g=5, eta=0.5, tau_g=0.1`）", sub_t, "T", 3)

    sub_e = df_diff[(df_diff["w_g"] == 5) & (np.isclose(df_diff["tau_g"], 0.1)) & (df_diff["T"] == 3)]
    _fmt_diff_table("A.2 阻尼系数 `eta` 单因素扫描（固定 `w_g=5, T=3, tau_g=0.1`）", sub_e, "eta", 0.5)

    # 3x3 (w_g, tau_g) grid table
    sub_wt = df_diff[(np.isclose(df_diff["eta"], 0.5)) & (df_diff["T"] == 3)]
    lines.append("### A.3 邻域窗口 `w_g ∈ {3, 5, 7}` × 温度 `tau_g ∈ {0.05, 0.1, 0.2}` 网格（固定 `eta=0.5, T=3`，`I-AUROC / PRO / Comp`）")
    lines.append("")
    lines.append("| Window `w_g` | `tau_g = 0.05` | `tau_g = 0.10` (Default) | `tau_g = 0.20` |")
    lines.append("| :---: | :---: | :---: | :---: |")
    all_wt_comps = []
    for wv in (3, 5, 7):
        cells = []
        for tv in (0.05, 0.1, 0.2):
            d = sub_wt[(sub_wt["w_g"] == wv) & (np.isclose(sub_wt["tau_g"], tv))]
            cp = d["Composite"].mean() * 100.0
            all_wt_comps.append(cp)
            star = " ★" if (wv == 5 and abs(tv - 0.1) < 1e-6) else ""
            cells.append(f"{d['I-AUROC'].mean()*100:.2f} / {d['PRO'].mean()*100:.2f} / **{cp:.2f}**{star}")
        lines.append(f"| **`w_g = {wv}`** | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")
    t_pos = sub_t[sub_t["T"] >= 1].groupby("T")["Composite"].mean() * 100.0
    e_grp = sub_e.groupby("eta")["Composite"].mean() * 100.0
    lines.append(
        f"- **稳健高原验证**：`T ∈ [1, 7]` 波动范围仅 **`{t_pos.max()-t_pos.min():.2f}%`**（vs `T=0` 提升 `{t_pos.loc[3]-sub_t[sub_t['T']==0]['Composite'].mean()*100:+.2f}%`）；"
        f"`eta ∈ [0.2, 0.8]` 波动范围仅 **`{e_grp.max()-e_grp.min():.2f}%`**；"
        f"`w_g × tau_g` 全 9 组网格波动范围仅 **`{max(all_wt_comps)-min(all_wt_comps):.2f}%`**。"
    )
    lines.append("")

    # --- Part B ---
    lines.append("## 二、Part B：工业产线干扰鲁棒性压力测试（6 代表性类别：`cable, hazelnut, screw, pcb1, pcb2, pcb4`）")
    lines.append("")
    lines.append("*(参考训练图 100% 干净，仅在测试图像上施加扰动；`Rot-±15deg` 使用与训练旋转一致的 `BORDER_CONSTANT=0` 填充并对 GT 掩码做同步最近邻旋转对齐)*")
    lines.append("")

    pert_order = [
        "Clean",
        "Gamma-0.80",
        "Gamma-1.25",
        "Bright-+20%",
        "Bright--20%",
        "Noise-0.03",
        "Noise-0.06",
        "Rot-±15deg",
    ]
    clean_base = df_rob[(df_rob["perturbation"] == "Clean") & (df_rob["method"] == "SubspaceAD")]
    clean_ours = df_rob[(df_rob["perturbation"] == "Clean") & (df_rob["method"] == "Ours (LRM-AD)")]
    c_b_comp = clean_base["Composite"].mean() * 100.0
    c_o_comp = clean_ours["Composite"].mean() * 100.0
    c_b_i = clean_base["I-AUROC"].mean() * 100.0
    c_o_i = clean_ours["I-AUROC"].mean() * 100.0

    lines.append(
        "| Perturbation | SubspaceAD I / PRO / Comp (%) | Ours I / PRO / Comp (%) | Δ I-AUROC (%) | Δ Comp (%) | Base Retention (%) | **Ours Retention (%)** |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    pert_deltas_i, pert_deltas_c, pert_ret_b, pert_ret_o = [], [], [], []
    for p in pert_order:
        sb = df_rob[(df_rob["perturbation"] == p) & (df_rob["method"] == "SubspaceAD")]
        so = df_rob[(df_rob["perturbation"] == p) & (df_rob["method"] == "Ours (LRM-AD)")]
        bi, bp, bc = sb["I-AUROC"].mean() * 100, sb["PRO"].mean() * 100, sb["Composite"].mean() * 100
        oi, op, oc = so["I-AUROC"].mean() * 100, so["PRO"].mean() * 100, so["Composite"].mean() * 100
        ret_b = (bc / c_b_comp) * 100.0
        ret_o = (oc / c_o_comp) * 100.0
        if p != "Clean":
            pert_deltas_i.append(oi - bi)
            pert_deltas_c.append(oc - bc)
            pert_ret_b.append(ret_b)
            pert_ret_o.append(ret_o)
        lines.append(
            f"| **{p}** | {bi:.2f} / {bp:.2f} / {bc:.2f} | **{oi:.2f} / {op:.2f} / {oc:.2f}** | "
            f"**{oi-bi:+.2f}** | **{oc-bc:+.2f}** | {ret_b:.2f}% | **{ret_o:.2f}%** |"
        )
    lines.append(
        f"| **Mean (7 Perturbations)** | — | — | **{np.mean(pert_deltas_i):+.2f}** | **{np.mean(pert_deltas_c):+.2f}** | "
        f"{np.mean(pert_ret_b):.2f}% | **{np.mean(pert_ret_o):.2f}%** |"
    )
    lines.append("")

    # Per-category summary across all 7 perturbations
    lines.append("### B.2 逐类扰动均值对比（7 种产线干扰平均 `I-AUROC / Comp`）")
    lines.append("")
    lines.append("| Category | SubspaceAD Clean Comp | Ours Clean Comp | SubspaceAD Pert-Avg I / Comp | **Ours Pert-Avg I / Comp** | Pert-Avg Δ Comp |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    df_p_only = df_rob[df_rob["perturbation"] != "Clean"]
    for ds_n, cat_n in ROB_TARGETS:
        cb0 = df_rob[(df_rob["category"] == cat_n) & (df_rob["perturbation"] == "Clean") & (df_rob["method"] == "SubspaceAD")]["Composite"].iloc[0] * 100
        co0 = df_rob[(df_rob["category"] == cat_n) & (df_rob["perturbation"] == "Clean") & (df_rob["method"] == "Ours (LRM-AD)")]["Composite"].iloc[0] * 100
        pb = df_p_only[(df_p_only["category"] == cat_n) & (df_p_only["method"] == "SubspaceAD")]
        po = df_p_only[(df_p_only["category"] == cat_n) & (df_p_only["method"] == "Ours (LRM-AD)")]
        pbi, pbc = pb["I-AUROC"].mean() * 100, pb["Composite"].mean() * 100
        poi, poc = po["I-AUROC"].mean() * 100, po["Composite"].mean() * 100
        lines.append(
            f"| `{ds_n}/{cat_n}` | {cb0:.2f} | **{co0:.2f}** | {pbi:.2f} / {pbc:.2f} | **{poi:.2f} / {poc:.2f}** | **{poc-pbc:+.2f}** |"
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Report] Saved Diffusion Sensitivity & Robustness Report to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Diffusion sensitivity (27 cats) + Industrial robustness (6 cats).")
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--diff_csv", type=str, default="results/diff_sensitivity_raw.csv")
    parser.add_argument("--rob_csv", type=str, default="results/robustness_stress_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/diff_and_robustness_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Diff & Robustness] Using device: {device}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )
    deb_s32 = OrthogonalPositionDebiaser(
        position_rank=32,
        cache_dir=REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider",
        probe_seed=0,
        batch_size=4,
    ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")

    ds_paths = {"mvtec_ad": str(REPO_ROOT / args.mvtec_root), "visa": str(REPO_ROOT / args.visa_root)}
    df_diff = run_part_a_diffusion_sensitivity(
        extractor, deb_s32, layers, ds_paths, REPO_ROOT / args.diff_csv,
        args.image_res, args.aug_count, args.extract_batch_size, device,
    )
    df_rob = run_part_b_robustness(
        extractor, deb_s32, layers, ds_paths, REPO_ROOT / args.rob_csv,
        args.image_res, args.aug_count, args.extract_batch_size, device,
    )
    write_report(df_diff, df_rob, REPO_ROOT / args.report_path)


if __name__ == "__main__":
    main()
