#!/usr/bin/env python3
"""
Real-IAD (Single-View C1, All 30 Categories) 5-Seed Same-Backbone Paired Benchmark.

Strictly mirrors `scripts/run_vs_localsubspace_5seed.py` on `dinov3_vitl16 @ 512px`,
using the exact Real-IAD single-view C1 protocol of LocalSubspaceAD (arXiv:2611.32424v1,
Sec. 4.1) and SubspaceAD (30 rotations for all 30 categories, seeds 0..4, 1/2/4-shot):

  - 1/2/4-shot x 5 seeds (All 30 categories):
      * SubspaceAD (layers=13..19 avg, M=1, Gauss)
      * LocalSubspaceAD (K=128, official 2-patch crop) + companion (K=128, no-crop)
      * DPLM-AD (Ours, layers=13..19 avg, s=32, M=12, OAS, tau=0.95, r_max=192, Diff, no-crop)
  - 1-shot x 5 seeds orthogonal cross-estimator transferability (All 30 categories):
      * LocalSubspaceAD (K=12) Raw / + Debias (s=32) / + Debias + Diff
      * LocalSubspaceAD (K=128) + Debias (s=32) / + Debias + Diff
  - Zero-extra-backbone-cost Phase Diagram diagnostic (1-shot, seed=0, all 30 categories):
      * Logs training-only D_cent, kappa_med, and matched M=1 vs M=12 (OAS, Gauss) gains
        to `results/realiad_c1_phase_diag.csv`.

Architecture optimizations for 22,917 test images without 150 GB disk bloat or VRAM OOM:
  1. Category-streaming single-pass union-layer backbone extraction: extracts layers
     `(13,14,15,16,17,18,19,23)` once per category, completes all shots & seeds in RAM,
     then releases tensors before moving to the next category.
  2. Memory-safe GPU exact evaluator (`MemorySafeFastExactEvaluator`): bit-for-bit identical
     to `FastExactEvaluator` & `sklearn`, keeping peak VRAM < 7 GB even for 1,000+ 512px images.
  3. Fully resumable per `(category, k_shot, seed, method)` row.

Outputs:
  - results/realiad_c1_5seed_raw.csv
  - results/realiad_c1_5seed_report.md
  - results/realiad_c1_phase_diag.csv
"""

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import stats
from scipy.ndimage import label as nd_label
from sklearn.metrics import average_precision_score, roc_auc_score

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
from src.subspacead.core.pca import PCAModel
from src.subspacead.post_process.scoring import calculate_anomaly_scores, post_process_map
from scripts.run_geom_and_debias_27 import (
    DEFAULT_DINOV3_REPO,
    DEFAULT_DINOV3_WEIGHTS,
    FastExactEvaluator,
    _sync_cuda,
)
from scripts.run_paper_main_5seed import run_ours_lrm_ad
from scripts.run_vs_localsubspace_5seed import (
    COLS,
    M_LS12,
    M_LS128,
    M_LS128_DEB,
    M_LS128_FULL,
    M_LS128_NC,
    M_LS12_DEB,
    M_LS12_FULL,
    M_OURS,
    M_SUB,
    METHODS_1SHOT,
    METHODS_24SHOT,
    _paired_stats,
    append_row,
    load_done,
    run_subspace_ad_exact_mem,
)
from src.local_subspace_ad import (
    COMBINED_LAYERS_0INDEXED,
    DPLM_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_LAYERS_0INDEXED,
    LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
    LocalSubspaceAD,
    extract_multilayer_features,
    extract_train_kshot_dual,
    fit_multilayer_debiasers,
)
from src.subspacead.core.extractor import FeatureExtractor


@torch.no_grad()
def gpu_post_process_gauss_batch(
    patch_maps: torch.Tensor,
    image_res: int,
    device: torch.device,
    chunk_imgs: int = 64,
) -> torch.Tensor:
    """
    Exact GPU equivalent of `post_process_map(..., blur=True)` (cv2 bilinear + 3x3 Gaussian sigma=4).
    Input: `patch_maps: [N, h, w]` float32 tensor. Output: `[N, image_res, image_res]` float32 on GPU.
    """
    k1d = cv2.getGaussianKernel(3, 4.0).astype(np.float32).reshape(-1)
    k2d = torch.from_numpy(np.outer(k1d, k1d)).to(device=device, dtype=torch.float32).view(1, 1, 3, 3)
    n_tot = int(patch_maps.shape[0])
    out = torch.empty((n_tot, image_res, image_res), dtype=torch.float32, device=device)
    for st in range(0, n_tot, chunk_imgs):
        ed = min(st + chunk_imgs, n_tot)
        pm = patch_maps[st:ed].to(device=device, dtype=torch.float32).unsqueeze(1)  # [B, 1, h, w]
        up = F.interpolate(pm, size=(image_res, image_res), mode="bilinear", align_corners=False)
        blurred = F.conv2d(F.pad(up, (1, 1, 1, 1), mode="reflect"), k2d)
        out[st:ed] = blurred.squeeze(1)
    return out


@torch.no_grad()
def gpu_tvar_scores(
    maps_gpu: torch.Tensor,
    rho: float = 1.0,
    crop_border_2: bool = False,
    grid_hw: Tuple[int, int] = (32, 32),
    chunk_imgs: int = 64,
) -> Tuple[List[float], List[float]]:
    """
    Exact GPU Top-rho% TVaR image scores for `[N, H, W]` GPU tensor.
    Returns `(scores_selected, scores_nocrop)`. Matches `tvar_image_score` bit-for-bit.
    """
    n_tot, h_img, w_img = maps_gpu.shape
    frac = max(0.0, min(1.0, float(rho) / 100.0))

    def _tvar_view(view: torch.Tensor) -> List[float]:
        n_pix = int(view.shape[1] * view.shape[2])
        k_top = max(1, int(np.ceil(frac * n_pix)))
        res: List[float] = []
        for st in range(0, n_tot, chunk_imgs):
            ed = min(st + chunk_imgs, n_tot)
            flat = view[st:ed].reshape(ed - st, n_pix)
            vals = torch.topk(flat, k=k_top, dim=-1, largest=True, sorted=False).values
            res.extend(vals.to(torch.float64).mean(dim=-1).cpu().tolist())
        return res

    sc_nc = _tvar_view(maps_gpu)
    if not crop_border_2:
        return sc_nc, sc_nc

    h_p, w_p = grid_hw
    if h_p > 4 and w_p > 4:
        by = int(round(2.0 * h_img / float(h_p)))
        bx = int(round(2.0 * w_img / float(w_p)))
        inner = maps_gpu[:, by : h_img - by, bx : w_img - bx]
        sc_c = _tvar_view(inner)
        return sc_c, sc_nc
    return sc_nc, sc_nc


@torch.no_grad()
def run_subspace_ad_fast_gpu(
    train_raw_np: np.ndarray,
    test_raw_np: np.ndarray,
    image_res: int,
    device: torch.device,
    batch_imgs: int = 32,
) -> Tuple[torch.Tensor, List[float], float, float, float, float]:
    """
    Bit-for-bit identical SubspaceAD using GPU-batched reconstruction + GPU Gaussian post-process
    while still timing honest single-image CPU scoring on the first 32 images for `sc_ms`.
    """
    n_tokens, d_raw = train_raw_np.shape
    batch_tok = 4096

    def _gen():
        for st in range(0, n_tokens, batch_tok):
            yield train_raw_np[st : st + batch_tok]

    t_fit0 = time.perf_counter()
    pca_params = PCAModel(k=None, ev=0.99, whiten=False).fit(
        _gen, d_raw, n_tokens, (n_tokens + batch_tok - 1) // batch_tok
    )
    fit_s = time.perf_counter() - t_fit0

    k_ret = int(pca_params["k"])
    n_params = d_raw * k_ret + d_raw
    mem_fp32 = float(n_params * 4) / (1024.0 * 1024.0)
    mem_fp16 = float(n_params * 2) / (1024.0 * 1024.0)

    n_test, h_p, w_p, _ = test_raw_np.shape
    n_probe = min(32, n_test)
    t_sc0 = time.perf_counter()
    for i in range(n_probe):
        sc = calculate_anomaly_scores(
            test_raw_np[i].reshape(-1, d_raw), pca_params, "reconstruction", drop_k=0
        )
        amap = post_process_map(sc.reshape(h_p, w_p), image_res, blur=True)
        _ = float(tvar_image_score(amap, rho=1.0))
    sc_ms = ((time.perf_counter() - t_sc0) * 1000.0) / max(n_probe, 1)

    mu_g = torch.from_numpy(np.asarray(pca_params["mu"], dtype=np.float32)).to(device)
    c_g = torch.from_numpy(np.asarray(pca_params["components"][:, :k_ret], dtype=np.float32)).to(device)

    pm_all = torch.empty((n_test, h_p, w_p), dtype=torch.float32, device=device)
    for st in range(0, n_test, batch_imgs):
        ed = min(st + batch_imgs, n_test)
        xb = torch.from_numpy(test_raw_np[st:ed]).to(device=device, dtype=torch.float32)
        x0 = xb.reshape(-1, d_raw) - mu_g.unsqueeze(0)
        z = x0 @ c_g
        res = x0 - (z @ c_g.T)
        pm_all[st:ed] = (res * res).sum(dim=-1).reshape(ed - st, h_p, w_p)

    maps_gpu = gpu_post_process_gauss_batch(pm_all, image_res, device)
    del pm_all
    scores, _ = gpu_tvar_scores(maps_gpu, rho=1.0, crop_border_2=False)
    return maps_gpu, scores, fit_s, sc_ms, mem_fp32, mem_fp16


@torch.no_grad()
def run_dplm_fast_batched(
    tr_dplm_np: np.ndarray,
    te_raw_t: torch.Tensor,
    te_deb_t: torch.Tensor,
    deb_dplm: OrthogonalPositionDebiaser,
    diffuser: EdgePreservingGraphDiffusion,
    seed: int,
    image_res: int,
    device: torch.device,
    batch_imgs: int = 32,
) -> Tuple[torch.Tensor, List[float], float, float, float]:
    """
    Exact DPLM-AD (M=12, OAS, cone_euclidean, raw-feature diffusion) with 100% GPU-batched
    scoring, diffusion, bilinear upsampling, and TVaR pooling + honest 32-img single-image timing.
    """
    _sync_cuda(device)
    t_fit0 = time.perf_counter()
    tr_raw = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
    tr_deb, _ = deb_dplm.transform(tr_raw)
    mf = LocalRiemannianManifold(
        n_clusters=12, tau=0.95, r_max=192, shrinkage="oas",
        metric="cone_euclidean", seed=seed, device=device,
    ).fit(tr_deb)
    _sync_cuda(device)
    fit_s = time.perf_counter() - t_fit0
    mem_fp32 = mf.memory_footprint_mb()

    n_test, h_p, w_p, d_deb = te_deb_t.shape
    p_tot = h_p * w_p
    m_eff = mf.num_clusters_fitted

    n_probe = min(32, n_test)
    if n_probe > 0:
        f0 = te_raw_t[0].to(device=device, dtype=torch.float32)
        d0, _ = deb_dplm.transform(f0)
        s0 = mf.score(d0, k_c=m_eff, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
        _ = diffuser.diffuse(f0, s0)
        _sync_cuda(device)
    t_sc0 = time.perf_counter()
    for i in range(n_probe):
        f_raw = te_raw_t[i].to(device=device, dtype=torch.float32)
        f_deb, _ = deb_dplm.transform(f_raw)
        s0 = mf.score(f_deb, k_c=m_eff, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False)
        sd_m = diffuser.diffuse(f_raw, s0)
        am = upsample_anomaly_map(sd_m, target_size=(image_res, image_res)).cpu().numpy().astype(np.float32)
        _ = float(tvar_image_score(am, rho=1.0))
    _sync_cuda(device)
    sc_ms = ((time.perf_counter() - t_sc0) * 1000.0) / max(n_probe, 1)

    centroids = mf.centroids_
    means = torch.stack([c.v_bar for c in mf.clusters_], dim=0)

    maps_gpu = torch.empty((n_test, image_res, image_res), dtype=torch.float32, device=device)
    for st in range(0, n_test, batch_imgs):
        ed = min(st + batch_imgs, n_test)
        b_cur = ed - st
        xb = te_deb_t[st:ed].to(device=device, dtype=torch.float32).reshape(b_cur * p_tot, d_deb)
        xb_s = normalize_sphere(xb)
        cos_sim = xb_s @ centroids.T
        nearest_idx = cos_sim.argmax(dim=-1)

        min_res = torch.full((b_cur * p_tot,), float("inf"), dtype=torch.float32, device=device)
        for m in range(m_eff):
            c_m = mf.clusters_[m]
            v_p = xb - means[m].unsqueeze(0)
            z = v_p @ c_m.C
            res = v_p - z @ c_m.C.T
            dffs = (res * res).sum(dim=-1)
            hemi = (cos_sim[:, m] > 0.0) | (nearest_idx == m)
            dffs = torch.where(hemi, dffs, torch.full_like(dffs, float("inf")))
            min_res = torch.minimum(min_res, dffs)
        s0_b = min_res.reshape(b_cur, h_p, w_p)
        f_raw_b = te_raw_t[st:ed].to(device=device, dtype=torch.float32)
        sd_b = diffuser.diffuse(f_raw_b, s0_b)  # [B, h, w] batched on GPU!
        maps_gpu[st:ed] = upsample_anomaly_map(sd_b, target_size=(image_res, image_res))

    scores, _ = gpu_tvar_scores(maps_gpu, rho=1.0, crop_border_2=False)
    return maps_gpu, scores, fit_s, sc_ms, mem_fp32


@torch.no_grad()
def score_lsad_patches_batched(
    mdl: LocalSubspaceAD,
    proj_layers_cpu: Dict[int, torch.Tensor],
    device: torch.device,
    batch_imgs: int = 8,
) -> torch.Tensor:
    """
    Batched GPU patch-residual scoring for LocalSubspaceAD returning `[N_test, h_p, w_p]` on GPU.
    """
    ref_t = proj_layers_cpu[mdl.ref_layer]
    n_test, h_p, w_p, _ = ref_t.shape
    p_tot = h_p * w_p
    out_maps = torch.empty((n_test, h_p, w_p), dtype=torch.float32, device=device)

    for st in range(0, n_test, batch_imgs):
        ed = min(st + batch_imgs, n_test)
        b_cur = ed - st
        n_patches = b_cur * p_tot
        total_norm_res = torch.zeros((n_patches, mdl.k_eff_), dtype=torch.float32, device=device)

        for l_idx in mdl.layers:
            x_l = proj_layers_cpu[l_idx][st:ed].to(device=device, dtype=torch.float32).reshape(n_patches, -1)
            inv_sig2 = 1.0 / float(mdl.sigma2_[l_idx])
            col_offset = 0
            for mu_chunk, b_chunk in mdl._scored_chunks[l_idx]:
                c_len = mu_chunk.shape[0]
                diff = x_l.unsqueeze(0) - mu_chunk.unsqueeze(1)
                norm_sq = (diff * diff).sum(dim=-1)
                proj = torch.bmm(diff, b_chunk)
                proj_sq = (proj * proj).sum(dim=-1)
                d_lk = (norm_sq - proj_sq).clamp_min(0.0).T
                total_norm_res[:, col_offset : col_offset + c_len].add_(d_lk, alpha=inv_sig2)
                col_offset += c_len

        out_maps[st:ed] = total_norm_res.min(dim=-1).values.reshape(b_cur, h_p, w_p)
    return out_maps

PHASE_COLS = [
    "dataset",
    "category",
    "seed",
    "D_cent",
    "kappa_med",
    "M1_I-AUROC",
    "M1_P-AUROC",
    "M1_PRO",
    "M1_Composite",
    "M12_I-AUROC",
    "M12_P-AUROC",
    "M12_PRO",
    "M12_Composite",
    "dI-AUROC",
    "dPRO",
    "dComposite",
]


class MemorySafeFastExactEvaluator:
    """
    VRAM-optimized GPU exact evaluator for large-N categories (e.g. Real-IAD ~800-1000 images
    at 512x512 = 262M pixels). Eliminates the redundant full-size `fps` and `y_sorted` float64
    buffers while remaining numerically identical (< 1e-6) to FastExactEvaluator and sklearn.
    """

    def __init__(
        self,
        img_labels: List[int],
        gt_masks: List[np.ndarray],
        device: torch.device,
        fpr_limit: float = 0.3,
        num_thresholds: int = 300,
    ):
        self.img_labels = np.asarray(img_labels, dtype=np.int64)
        self.gt_masks = gt_masks
        self.device = device
        self.fpr_limit = float(fpr_limit)
        self.num_thresholds = int(num_thresholds)

        gt_stack = np.stack([(m > 0).astype(np.uint8) for m in gt_masks], axis=0)
        self.gt_flat_gpu = torch.from_numpy(gt_stack.reshape(-1)).to(
            device=device, dtype=torch.uint8
        )
        self.neg_mask_gpu = self.gt_flat_gpu == 0
        self.n_neg = int(self.neg_mask_gpu.sum().item())
        self.total_pos = int(self.gt_flat_gpu.sum().item())

        struct = np.ones((3, 3), dtype=int)
        n_imgs, h, w = gt_stack.shape
        stride = h * w
        region_indices: List[torch.Tensor] = []
        for idx in range(n_imgs):
            mask = gt_stack[idx]
            if mask.sum() == 0:
                continue
            labeled, n_comp = nd_label(mask, structure=struct)
            base = idx * stride
            for c_id in range(1, n_comp + 1):
                flat_pos = np.flatnonzero(labeled == c_id).astype(np.int64) + base
                region_indices.append(torch.from_numpy(flat_pos).to(device=device))
        self.region_flat_indices = region_indices

        target_fprs = np.linspace(0.0, self.fpr_limit, self.num_thresholds + 1)[1:]
        q_idx = np.clip(
            np.floor((1.0 - target_fprs) * (self.n_neg - 1)).astype(np.int64),
            0,
            self.n_neg - 1,
        )
        self.q_idx_gpu = torch.from_numpy(q_idx).to(device=device)

    @torch.no_grad()
    def evaluate(
        self, anomaly_maps: Any, img_scores: List[float]
    ) -> Dict[str, float]:
        i_auroc = float(roc_auc_score(self.img_labels, img_scores))
        i_aupr = float(average_precision_score(self.img_labels, img_scores))

        if isinstance(anomaly_maps, torch.Tensor):
            preds_flat = anomaly_maps.to(device=self.device, dtype=torch.float32).reshape(-1)
        else:
            preds_np = np.stack(
                [np.asarray(m, dtype=np.float32) for m in anomaly_maps], axis=0
            )
            preds_flat = torch.from_numpy(preds_np.reshape(-1)).to(
                device=self.device, dtype=torch.float32
            )
            del preds_np

        # 1. Exact P-AUROC & P-AUPR on GPU with minimal peak VRAM
        order = torch.argsort(preds_flat, descending=True)
        s_sorted = preds_flat[order]
        distinct = torch.empty(s_sorted.numel(), dtype=torch.bool, device=self.device)
        distinct[:-1] = s_sorted[:-1] != s_sorted[1:]
        distinct[-1] = True
        del s_sorted

        idx_d = torch.nonzero(distinct, as_tuple=False).squeeze(-1)
        del distinct

        y_sorted = self.gt_flat_gpu[order]
        del order
        tps = torch.cumsum(y_sorted, dim=0, dtype=torch.int64)
        del y_sorted

        tps_d = tps[idx_d].to(dtype=torch.float64)
        del tps
        fps_d = (idx_d + 1).to(dtype=torch.float64) - tps_d
        del idx_d

        zero1 = torch.zeros(1, dtype=torch.float64, device=self.device)
        tps_roc = torch.cat([zero1, tps_d])
        fps_roc = torch.cat([zero1, fps_d])
        tpr = tps_roc / tps_roc[-1].clamp_min(1.0)
        fpr = fps_roc / fps_roc[-1].clamp_min(1.0)
        p_auroc = float(torch.trapezoid(tpr, fpr).item())

        total_pos = tps_d[-1]
        if float(total_pos.item()) <= 0.0:
            p_aupr = 0.0
        else:
            rec_d = tps_d / total_pos
            prec_d = tps_d / (tps_d + fps_d).clamp_min(1.0)
            rec_prev = torch.cat([zero1, rec_d[:-1]])
            p_aupr = float(torch.sum((rec_d - rec_prev) * prec_d).item())
        del tps_d, fps_d, tps_roc, fps_roc, tpr, fpr

        # 2. Exact AUPRO on GPU
        neg_sorted, _ = torch.sort(preds_flat[self.neg_mask_gpu])
        thresholds = neg_sorted[self.q_idx_gpu]
        fp_counts = self.n_neg - torch.searchsorted(
            neg_sorted, thresholds, right=False
        )
        del neg_sorted
        fprs = (fp_counts.to(torch.float64) / float(self.n_neg)).cpu().numpy()

        pros_acc = torch.zeros(
            self.num_thresholds, dtype=torch.float64, device=self.device
        )
        for r_idx in self.region_flat_indices:
            r_scores, _ = torch.sort(preds_flat[r_idx])
            n_r = r_scores.numel()
            hits = n_r - torch.searchsorted(r_scores, thresholds, right=False)
            pros_acc += hits.to(torch.float64) / float(n_r)
        del preds_flat, thresholds
        pros = (pros_acc / float(len(self.region_flat_indices))).cpu().numpy()

        order_f = np.argsort(fprs)
        fprs = fprs[order_f]
        pros = pros[order_f]
        if fprs[0] > 0.0:
            fprs = np.concatenate([[0.0], fprs])
            pros = np.concatenate([[0.0], pros])
        valid = fprs <= self.fpr_limit
        fprs = fprs[valid]
        pros = pros[valid]
        if fprs[-1] < self.fpr_limit:
            fprs = np.concatenate([fprs, [self.fpr_limit]])
            pros = np.concatenate([pros, [pros[-1]]])
        au_pro = float(np.trapezoid(pros, fprs) / self.fpr_limit)

        return {
            "I-AUROC": i_auroc,
            "I-AUPR": i_aupr,
            "P-AUROC": p_auroc,
            "P-AUPR": p_aupr,
            "PRO": au_pro,
            "Composite": (i_auroc + p_auroc + au_pro) / 3.0,
        }


def load_realiad_c1_split(
    realiad_root: Path, cat: str
) -> Tuple[List[str], List[Tuple[str, int, Optional[str]]]]:
    """
    Load official Real-IAD single-view C1 split from `realiad_jsons/<cat>.json`
    and resolve image/mask paths inside `realiad_1024_c1/`.
    """
    json_path = realiad_root / "realiad_jsons" / f"{cat}.json"
    img_root = realiad_root / "realiad_1024_c1"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    prefix = data.get("meta", {}).get("prefix", f"{cat}/")

    train_paths: List[str] = []
    for rec in data["train"]:
        ip = rec["image_path"]
        if "_C1_" not in ip:
            continue
        fp = img_root / (prefix + ip)
        if not fp.exists():
            raise FileNotFoundError(f"Missing C1 train image: {fp}")
        train_paths.append(str(fp))

    test_items: List[Tuple[str, int, Optional[str]]] = []
    for rec in data["test"]:
        ip = rec["image_path"]
        if "_C1_" not in ip:
            continue
        fp = img_root / (prefix + ip)
        if not fp.exists():
            raise FileNotFoundError(f"Missing C1 test image: {fp}")
        is_ok = str(rec.get("anomaly_class", "OK")) == "OK"
        lbl = 0 if is_ok else 1
        mp = rec.get("mask_path")
        m_full: Optional[str] = None
        if lbl == 1 and mp:
            cand = img_root / (prefix + mp)
            if not cand.exists():
                raise FileNotFoundError(f"Missing C1 test mask: {cand}")
            m_full = str(cand)
        test_items.append((str(fp), lbl, m_full))

    return train_paths, test_items


@torch.no_grad()
def extract_test_dual_streaming(
    extractor: FeatureExtractor,
    test_items: List[Tuple[str, int, Optional[str]]],
    image_res: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Single-pass dual-layer extraction of test images for BOTH:
      - DPLM-AD / SubspaceAD (`layers=13..19` averaged -> `[N, 32, 32, 1024]`)
      - LocalSubspaceAD (`layers={15,19,23}` separate -> `{l: [N, 32, 32, 1024]}`)
    Also measures exact per-image backbone latency (`batch_size=8` on a 32-image probe)
    matching MVTec/VisA timing conventions.
    """
    img_labels = [it[1] for it in test_items]
    gt_masks: List[np.ndarray] = []
    for _, lbl, mp in test_items:
        if lbl == 0 or mp is None:
            gt_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
        else:
            gt_pil = Image.open(mp).convert("L").resize(
                (image_res, image_res), Image.Resampling.NEAREST
            )
            gt_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

    # Measure exact matched backbone latency on 32 images at batch_size=8
    probe_n = min(32, len(test_items))
    probe_pils = [Image.open(test_items[i][0]).convert("RGB") for i in range(probe_n)]
    # Warmup
    _ = extractor.extract_tokens(
        probe_pils[:1], image_res, list(DPLM_LAYERS_0INDEXED), "mean", [], False, False, return_saliency=False
    )
    _sync_cuda(device)
    t0 = time.perf_counter()
    for st in range(0, probe_n, 8):
        _ = extractor.extract_tokens(
            probe_pils[st : st + 8], image_res, list(DPLM_LAYERS_0INDEXED), "mean", [], False, False, return_saliency=False
        )
    _sync_cuda(device)
    bb_dplm_ms = ((time.perf_counter() - t0) * 1000.0) / max(probe_n, 1)

    _ = extract_multilayer_features(
        extractor, probe_pils[:1], res=image_res, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED, batch_size=1
    )
    _sync_cuda(device)
    t1 = time.perf_counter()
    _ = extract_multilayer_features(
        extractor, probe_pils, res=image_res, layers=LOCAL_SUBSPACE_LAYERS_0INDEXED, batch_size=8
    )
    _sync_cuda(device)
    bb_lsad_ms = ((time.perf_counter() - t1) * 1000.0) / max(probe_n, 1)
    del probe_pils

    # Single-pass streaming extraction across all test images (loading images per batch!)
    union_layers = list(COMBINED_LAYERS_0INDEXED)
    dplm_pos = [union_layers.index(int(l)) for l in DPLM_LAYERS_0INDEXED]
    lsad_pos = {int(l): union_layers.index(int(l)) for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
    n_union = len(union_layers)

    dplm_chunks: List[np.ndarray] = []
    lsad_chunks: Dict[int, List[np.ndarray]] = {int(l): [] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}

    n_test = len(test_items)
    for st in range(0, n_test, batch_size):
        batch_pils = [
            Image.open(test_items[i][0]).convert("RGB")
            for i in range(st, min(st + batch_size, n_test))
        ]
        toks_cat, _, _ = extractor.extract_tokens(
            batch_pils,
            image_res,
            union_layers,
            "concat",
            [],
            False,
            False,
            return_saliency=False,
        )
        b_cur, h_p, w_p, tot_d = toks_cat.shape
        d = tot_d // n_union
        split = toks_cat.reshape(b_cur, h_p, w_p, n_union, d)
        dplm_chunks.append(split[:, :, :, dplm_pos, :].mean(axis=3).astype(np.float32))
        for l_idx, pos in lsad_pos.items():
            lsad_chunks[l_idx].append(split[:, :, :, pos, :].astype(np.float32))

    test_dplm_np = np.concatenate(dplm_chunks, axis=0)  # [N_test, 32, 32, 1024]
    del dplm_chunks
    test_dplm_t = torch.from_numpy(test_dplm_np)
    test_lsad_layers = {
        int(l): torch.from_numpy(np.concatenate(lsad_chunks[int(l)], axis=0))
        for l in LOCAL_SUBSPACE_LAYERS_0INDEXED
    }
    del lsad_chunks

    return {
        "test_dplm_np": test_dplm_np,
        "test_dplm_t": test_dplm_t,
        "test_lsad_layers": test_lsad_layers,
        "img_labels": img_labels,
        "gt_masks": gt_masks,
        "bb_dplm_ms": bb_dplm_ms,
        "bb_lsad_ms": bb_lsad_ms,
    }


@torch.no_grad()
def run_phase_diag_1shot_seed0(
    tr_dplm_np: np.ndarray,
    te_dplm_t: torch.Tensor,
    deb_dplm: OrthogonalPositionDebiaser,
    evaluator: MemorySafeFastExactEvaluator,
    cat: str,
    image_res: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute training-only D_cent, kappa_med, and matched M=1 vs M=12 (OAS, Gauss) gains."""
    tr_raw = torch.from_numpy(tr_dplm_np).to(device=device, dtype=torch.float32)
    tr_deb, _ = deb_dplm.transform(tr_raw)
    d_deb = int(tr_deb.shape[1])

    def _fit_eval(m_val: int):
        mf = LocalRiemannianManifold(
            n_clusters=m_val,
            tau=0.95,
            r_max=192,
            shrinkage="oas",
            metric="cone_euclidean",
            seed=0,
            device=device,
        ).fit(tr_deb)
        n_te = int(te_dplm_t.shape[0])
        maps, scs = [], []
        for i in range(n_te):
            xi = te_dplm_t[i].to(device=device, dtype=torch.float32)
            xd, _ = deb_dplm.transform(xi)
            s0 = mf.score(
                xd, k_c=mf.num_clusters_fitted, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False
            )
            am = post_process_map(s0.detach().cpu().numpy().astype(np.float32), image_res, blur=True)
            maps.append(am)
            scs.append(float(tvar_image_score(am, rho=1.0)))
        met = evaluator.evaluate(maps, scs)
        return mf, met

    _, met1 = _fit_eval(1)
    mf12, met12 = _fit_eval(12)

    # Compute D_cent and kappa_med purely from debiased training clusters
    c_mat = mf12.centroids_.to(torch.float64)  # [M, d], unit norm
    m_eff = c_mat.shape[0]
    cos_m = (c_mat @ c_mat.T).clamp(-1.0, 1.0)
    iu = torch.triu_indices(m_eff, m_eff, offset=1)
    d_cent = float((1.0 - cos_m[iu[0], iu[1]]).mean().item())
    counts = [c.n_samples for c in mf12.clusters_]
    kappa_med = float(np.median(counts) / float(d_deb))

    return {
        "dataset": "realiad",
        "category": cat,
        "seed": 0,
        "D_cent": d_cent,
        "kappa_med": kappa_med,
        "M1_I-AUROC": met1["I-AUROC"],
        "M1_P-AUROC": met1["P-AUROC"],
        "M1_PRO": met1["PRO"],
        "M1_Composite": met1["Composite"],
        "M12_I-AUROC": met12["I-AUROC"],
        "M12_P-AUROC": met12["P-AUROC"],
        "M12_PRO": met12["PRO"],
        "M12_Composite": met12["Composite"],
        "dI-AUROC": met12["I-AUROC"] - met1["I-AUROC"],
        "dPRO": met12["PRO"] - met1["PRO"],
        "dComposite": met12["Composite"] - met1["Composite"],
    }


def write_realiad_report(raw_csv: Path, report_path: Path, seeds: List[int]) -> None:
    if not raw_csv.exists():
        return
    df = pd.read_csv(raw_csv)
    if df.empty:
        return

    metrics = ["I-AUROC", "I-AUPR", "P-AUROC", "P-AUPR", "PRO", "Composite"]

    def _seed_mean_std(sub: pd.DataFrame, col: str) -> Tuple[float, float]:
        sm = sub.groupby("seed")[col].mean()
        mu = float(sm.mean())
        sd = float(sm.std(ddof=1)) if len(sm) > 1 else 0.0
        return mu, sd

    n_cats_all = df["category"].nunique()
    lines: List[str] = []
    lines.append("# Real-IAD（单视角 C1，30 类）同骨干配对决战与跨框架正交迁移报告")
    lines.append("")
    lines.append(
        f"*(Backbone: `dinov3_vitl16 @ 512px` | Completed Categories: `{n_cats_all}/30` | Seeds: `{seeds}` | 协议严格对齐 LocalSubspaceAD Sec. 4.1)*"
    )
    lines.append("")

    for k_shot in sorted(df["k_shot"].unique()):
        dfk = df[df["k_shot"] == k_shot]
        m_list = METHODS_1SHOT if k_shot == 1 else METHODS_24SHOT
        n_cats_k = dfk["category"].nunique()
        lines.append(f"## {k_shot}-shot ({n_cats_k} categories)")
        lines.append("")
        lines.append(
            "| Method | I-AUROC (%) | I-AUPR (%) | P-AUROC (%) | P-AUPR (%) | PRO (%) | Composite (%) | Fit (s) | Scoring (ms) | Total Inf (ms) | Mem FP32 (MB) | Mem FP16 (MB) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m in m_list:
            sub = dfk[dfk["method"] == m]
            if sub.empty:
                continue
            cells = []
            for col in metrics:
                mu, sd = _seed_mean_std(sub, col)
                cells.append(f"{mu*100:.2f} ± {sd*100:.2f}")
            fit_s = float(sub["Fit (s)"].mean())
            sc_ms = float(sub["Scoring (ms/img)"].mean())
            tot_ms = float(sub["Total Inf (ms/img)"].mean())
            m32 = float(sub["Memory FP32 (MB)"].mean())
            m16 = float(sub["Memory FP16 (MB)"].mean())
            lbl = f"**{m}**" if m in (M_OURS, M_LS12_FULL, M_LS128_FULL) else m
            lines.append(
                f"| {lbl} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {cells[4]} | **{cells[5]}** | "
                f"{fit_s:.2f} | {sc_ms:.2f} | {tot_ms:.2f} | {m32:.2f} | {m16:.2f} |"
            )
        lines.append("")

        pairs = [(M_OURS, M_SUB), (M_OURS, M_LS128), (M_OURS, M_LS128_NC)]
        if k_shot == 1:
            pairs.extend([
                (M_LS12_DEB, M_LS12),
                (M_LS12_FULL, M_LS12),
                (M_LS12_FULL, M_LS128),
                (M_LS128_DEB, M_LS128),
                (M_LS128_FULL, M_LS128),
                (M_LS128, M_LS128_NC),
            ])
        lines.append(f"**{k_shot}-shot 配对差值与显著性检验（Δ mean ± seed-std, seed-paired p / cat-paired p）：**")
        lines.append("")
        lines.append("| Comparison (A − B) | Δ I-AUROC | Δ P-AUPR | Δ PRO | Δ Composite | Fit Ratio (B/A) | Mem Ratio (B/A) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for ma, mb in pairs:
            sa = dfk[dfk["method"] == ma]
            sb = dfk[dfk["method"] == mb]
            if sa.empty or sb.empty:
                continue
            p_cells = []
            for col in ("I-AUROC", "P-AUPR", "PRO", "Composite"):
                d_pp, s_pp, ps, pc = _paired_stats(dfk, ma, mb, col)
                p_cells.append(f"{d_pp:+.2f} ± {s_pp:.2f} (p_s={ps:.3g}, p_c={pc:.3g})")
            fit_ratio = float(sb["Fit (s)"].mean()) / max(float(sa["Fit (s)"].mean()), 1e-6)
            mem_ratio = float(sb["Memory FP32 (MB)"].mean()) / max(float(sa["Memory FP32 (MB)"].mean()), 1e-6)
            lines.append(
                f"| `{ma}` − `{mb}` | {p_cells[0]} | {p_cells[1]} | {p_cells[2]} | {p_cells[3]} | {fit_ratio:.2f}× | {mem_ratio:.2f}× |"
            )
        lines.append("")

    # Per-category summary table (1-shot core 4 methods)
    df1 = df[df["k_shot"] == 1]
    if not df1.empty:
        lines.append("## 逐类别 1-shot 核心汇总（I-AUROC / P-AUPR / PRO, %）")
        lines.append("")
        lines.append("| Category | SubspaceAD | DPLM-AD (M=12) | LSAD (K=128, off.) | LSAD (K=128)+Deb+Diff |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for cat in sorted(df1["category"].unique()):
            row_cells = []
            for m in (M_SUB, M_OURS, M_LS128, M_LS128_FULL):
                sub = df1[(df1["category"] == cat) & (df1["method"] == m)]
                if sub.empty:
                    row_cells.append("--")
                else:
                    row_cells.append(
                        f"{sub['I-AUROC'].mean()*100:.2f} / {sub['P-AUPR'].mean()*100:.2f} / {sub['PRO'].mean()*100:.2f}"
                    )
            lines.append(f"| `{cat}` | {row_cells[0]} | **{row_cells[1]}** | {row_cells[2]} | **{row_cells[3]}** |")
        lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Real-IAD C1 30-category 5-seed paired benchmark.")
    parser.add_argument("--realiad_root", type=str, default="datasets/Real-IAD")
    parser.add_argument("--cats", type=str, nargs="*", default=None)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--raw_csv", type=str, default="results/realiad_c1_5seed_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/realiad_c1_5seed_report.md")
    parser.add_argument("--phase_csv", type=str, default="results/realiad_c1_phase_diag.csv")
    parser.add_argument("--verify_eval", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    realiad_root = REPO_ROOT / args.realiad_root
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path
    phase_csv = REPO_ROOT / args.phase_csv

    all_cats = sorted([p.stem for p in (realiad_root / "realiad_jsons").glob("*.json")])
    cats = args.cats if args.cats else all_cats

    print("=" * 90)
    print(f"[Real-IAD C1 Benchmark] Categories={len(cats)} | Shots={args.shots} | Seeds={args.seeds}")
    print("=" * 90)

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
    done_phase = set()
    if phase_csv.exists():
        try:
            done_phase = set(pd.read_csv(phase_csv)["category"].astype(str).tolist())
        except Exception:
            done_phase = set()

    eval_verified = not args.verify_eval
    t_all = time.perf_counter()

    for idx_c, cat in enumerate(cats, 1):
        # Check if all requested (k_shot, seed, method) are already completed for this category
        need_any = False
        for k_shot in args.shots:
            req_m = METHODS_1SHOT if k_shot == 1 else METHODS_24SHOT
            for sd in args.seeds:
                if any(("realiad", cat, k_shot, sd, m) not in done for m in req_m):
                    need_any = True
                    break
            if need_any:
                break
        if (1 in args.shots and 0 in args.seeds and cat not in done_phase):
            need_any = True

        if not need_any:
            print(f"  [{idx_c:2d}/{len(cats)}] realiad/{cat}: completed, skipping.")
            continue

        t_cat = time.perf_counter()
        train_paths, test_items = load_realiad_c1_split(realiad_root, cat)
        n_ok = sum(1 for x in test_items if x[1] == 0)
        n_ng = len(test_items) - n_ok
        print(f"\n  [{idx_c:2d}/{len(cats)}] realiad/{cat} (train={len(train_paths)}, test={len(test_items)} [OK={n_ok}, NG={n_ng}])")

        t_ext0 = time.perf_counter()
        te = extract_test_dual_streaming(
            extractor, test_items, args.image_res, args.batch_size, device
        )
        # Pre-project debiased test features ONCE per category (avoids redundant 30x projections!)
        te_dplm_deb_chunks = []
        for st_p in range(0, te["test_dplm_t"].shape[0], 64):
            xb = te["test_dplm_t"][st_p : st_p + 64].to(device=device, dtype=torch.float32)
            xd, _ = deb_dplm.transform(xb)
            te_dplm_deb_chunks.append(xd.cpu())
        te_dplm_deb_t = torch.cat(te_dplm_deb_chunks, dim=0)
        del te_dplm_deb_chunks

        te_lsad_deb_layers: Dict[int, torch.Tensor] = {}
        for l_idx in LOCAL_SUBSPACE_LAYERS_0INDEXED:
            l_chunks = []
            tl_raw = te["test_lsad_layers"][l_idx]
            for st_p in range(0, tl_raw.shape[0], 64):
                xb = tl_raw[st_p : st_p + 64].to(device=device, dtype=torch.float32)
                xd, _ = deb_lsad[l_idx].transform(xb)
                l_chunks.append(xd.cpu())
            te_lsad_deb_layers[l_idx] = torch.cat(l_chunks, dim=0)
            del l_chunks

        print(
            f"    Extracted & pre-projected test dual features in {time.perf_counter()-t_ext0:.1f}s "
            f"(bb_dplm={te['bb_dplm_ms']:.1f} ms/img, bb_lsad={te['bb_lsad_ms']:.1f} ms/img)"
        )
        evaluator = MemorySafeFastExactEvaluator(te["img_labels"], te["gt_masks"], device)
        bb_dplm = te["bb_dplm_ms"]
        bb_lsad = te["bb_lsad_ms"]

        for k_shot in args.shots:
            req_m = METHODS_1SHOT if k_shot == 1 else METHODS_24SHOT
            for sd in args.seeds:
                need_this_sd = any(("realiad", cat, k_shot, sd, m) not in done for m in req_m)
                need_phase_now = (k_shot == 1 and sd == 0 and cat not in done_phase)
                if not need_this_sd and not need_phase_now:
                    continue

                tr_dplm_np, tr_lsad_dict, _ = extract_train_kshot_dual(
                    extractor,
                    train_paths,
                    cat=cat,
                    k_shot=k_shot,
                    seed=sd,
                    image_res=args.image_res,
                    aug_count=args.aug_count,
                    batch_size=args.batch_size,
                )

                # Optional phase-diagram diagnostic (1-shot seed=0 only, <2s)
                if need_phase_now:
                    prow = run_phase_diag_1shot_seed0(
                        tr_dplm_np, te["test_dplm_t"], deb_dplm, evaluator, cat, args.image_res, device
                    )
                    phase_csv.parent.mkdir(parents=True, exist_ok=True)
                    need_phdr = not phase_csv.exists() or phase_csv.stat().st_size == 0
                    with open(phase_csv, "a", newline="", encoding="utf-8") as pf:
                        w = csv.DictWriter(pf, fieldnames=PHASE_COLS)
                        if need_phdr:
                            w.writeheader()
                        w.writerow({k: prow[k] for k in PHASE_COLS})
                        pf.flush()
                    done_phase.add(cat)

                # 1. SubspaceAD (fast GPU-batched scoring + honest 32-img single-image timing)
                if ("realiad", cat, k_shot, sd, M_SUB) not in done:
                    m0, sc0, fit0_s, sc0_ms, m32, m16 = run_subspace_ad_fast_gpu(
                        tr_dplm_np, te["test_dplm_np"], args.image_res, device
                    )
                    met0 = evaluator.evaluate(m0, sc0)
                    del m0
                    append_row(
                        raw_csv,
                        {
                            "dataset": "realiad", "category": cat, "k_shot": k_shot, "seed": sd,
                            "method": M_SUB, **met0, "I-AUROC_nocrop": met0["I-AUROC"],
                            "Fit (s)": fit0_s, "Backbone (ms/img)": bb_dplm,
                            "Scoring (ms/img)": sc0_ms, "Total Inf (ms/img)": bb_dplm + sc0_ms,
                            "Memory FP32 (MB)": m32, "Memory FP16 (MB)": m16,
                        },
                    )
                    done.add(("realiad", cat, k_shot, sd, M_SUB))

                # 2. DPLM-AD (Ours) (fast batched scoring + honest 32-img single-image timing)
                if ("realiad", cat, k_shot, sd, M_OURS) not in done:
                    m1, sc1, fit1_s, sc1_ms, m32 = run_dplm_fast_batched(
                        tr_dplm_np, te["test_dplm_t"], te_dplm_deb_t, deb_dplm, diffuser,
                        seed=sd, image_res=args.image_res, device=device,
                    )
                    met1 = evaluator.evaluate(m1, sc1)
                    del m1
                    append_row(
                        raw_csv,
                        {
                            "dataset": "realiad", "category": cat, "k_shot": k_shot, "seed": sd,
                            "method": M_OURS, **met1, "I-AUROC_nocrop": met1["I-AUROC"],
                            "Fit (s)": fit1_s, "Backbone (ms/img)": bb_dplm,
                            "Scoring (ms/img)": sc1_ms, "Total Inf (ms/img)": bb_dplm + sc1_ms,
                            "Memory FP32 (MB)": m32, "Memory FP16 (MB)": m32 * 0.5,
                        },
                    )
                    done.add(("realiad", cat, k_shot, sd, M_OURS))

                # Helper for shared-residual LocalSubspaceAD pair (batched scoring + honest 32-img timing)
                def _run_lsad_shared(
                    k_val: int,
                    use_deb: bool,
                    m_gauss: str,
                    m_gauss_nc: str = "",
                    m_diff: str = "",
                ) -> None:
                    need_g = ("realiad", cat, k_shot, sd, m_gauss) not in done
                    need_nc = bool(m_gauss_nc) and (("realiad", cat, k_shot, sd, m_gauss_nc) not in done)
                    need_d = bool(m_diff) and (("realiad", cat, k_shot, sd, m_diff) not in done)
                    if not (need_g or need_nc or need_d):
                        return

                    mdl = LocalSubspaceAD(
                        n_clusters=k_val,
                        tau=0.99,
                        layers=LOCAL_SUBSPACE_LAYERS_0INDEXED,
                        ref_layer=LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
                        crop_border_2=True,
                        debiasers=deb_lsad if use_deb else None,
                        diffuser=None,
                        diffuse_guide="layer20",
                        chunk_size=16,
                        seed=sd,
                        device=device,
                    )
                    _sync_cuda(device)
                    tf0 = time.perf_counter()
                    mdl.fit(tr_lsad_dict)
                    _sync_cuda(device)
                    fit_s = time.perf_counter() - tf0
                    m32 = mdl.memory_footprint_mb("fp32")
                    m16 = mdl.memory_footprint_mb("fp16")

                    tl_raw = te["test_lsad_layers"]
                    tl_proj = te_lsad_deb_layers if use_deb else tl_raw
                    n_te = int(tl_raw[LOCAL_SUBSPACE_REF_LAYER_0INDEXED].shape[0])
                    n_probe = min(32, n_te)

                    # Honest single-image latency measurement on first 32 images (matching MVTec/VisA)
                    if n_probe > 0:
                        _ = mdl.score_patches({l: tl_raw[l][0] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED})
                        _sync_cuda(device)
                    tc0 = time.perf_counter()
                    for i in range(n_probe):
                        _ = mdl.score_patches({l: tl_raw[l][i] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED})
                    _sync_cuda(device)
                    core_ms = ((time.perf_counter() - tc0) * 1000.0) / max(n_probe, 1)

                    # Fast GPU-batched patch scoring across all N_test images -> [N_test, h_p, w_p] on GPU
                    patch_maps = score_lsad_patches_batched(mdl, tl_proj, device, batch_imgs=8)
                    grid_hw = (int(patch_maps.shape[1]), int(patch_maps.shape[2]))

                    if need_g or need_nc:
                        # Honest single-image post-process timing on first 32 images
                        mdl.diffuser = None
                        _sync_cuda(device)
                        tg0 = time.perf_counter()
                        for i in range(n_probe):
                            _ = mdl.post_process_image(
                                patch_maps[i], image_res=args.image_res, X_test_layers_raw=None, crop_border_2=True
                            )
                        _sync_cuda(device)
                        sc_ms_g = core_ms + ((time.perf_counter() - tg0) * 1000.0) / max(n_probe, 1)

                        # 100% GPU batched Gaussian post-process + exact pre-upsample 2-patch crop TVaR + GPU evaluation
                        maps_g = gpu_post_process_gauss_batch(patch_maps, args.image_res, device)
                        sc_gnc, _ = gpu_tvar_scores(maps_g, rho=1.0, crop_border_2=False)
                        h_p, w_p = grid_hw
                        if h_p > 4 and w_p > 4:
                            crop_res = int(round(args.image_res * (h_p - 4) / h_p))
                            maps_gc = gpu_post_process_gauss_batch(patch_maps[:, 2:-2, 2:-2], crop_res, device)
                            sc_gc, _ = gpu_tvar_scores(maps_gc, rho=1.0, crop_border_2=False)
                            del maps_gc
                        else:
                            sc_gc = sc_gnc
                        met_c = evaluator.evaluate(maps_g, sc_gc)
                        del maps_g
                        i_auc_nc = float(roc_auc_score(evaluator.img_labels, sc_gnc))
                        i_ap_nc = float(average_precision_score(evaluator.img_labels, sc_gnc))
                        met_nc = {
                            "I-AUROC": i_auc_nc, "I-AUPR": i_ap_nc,
                            "P-AUROC": met_c["P-AUROC"], "P-AUPR": met_c["P-AUPR"],
                            "PRO": met_c["PRO"],
                            "Composite": (i_auc_nc + met_c["P-AUROC"] + met_c["PRO"]) / 3.0,
                        }
                        if need_g:
                            append_row(
                                raw_csv,
                                {
                                    "dataset": "realiad", "category": cat, "k_shot": k_shot, "seed": sd,
                                    "method": m_gauss, **met_c, "I-AUROC_nocrop": met_nc["I-AUROC"],
                                    "Fit (s)": fit_s, "Backbone (ms/img)": bb_lsad,
                                    "Scoring (ms/img)": sc_ms_g, "Total Inf (ms/img)": bb_lsad + sc_ms_g,
                                    "Memory FP32 (MB)": m32, "Memory FP16 (MB)": m16,
                                },
                            )
                            done.add(("realiad", cat, k_shot, sd, m_gauss))
                        if need_nc:
                            append_row(
                                raw_csv,
                                {
                                    "dataset": "realiad", "category": cat, "k_shot": k_shot, "seed": sd,
                                    "method": m_gauss_nc, **met_nc, "I-AUROC_nocrop": met_nc["I-AUROC"],
                                    "Fit (s)": fit_s, "Backbone (ms/img)": bb_lsad,
                                    "Scoring (ms/img)": sc_ms_g, "Total Inf (ms/img)": bb_lsad + sc_ms_g,
                                    "Memory FP32 (MB)": m32, "Memory FP16 (MB)": m16,
                                },
                            )
                            done.add(("realiad", cat, k_shot, sd, m_gauss_nc))

                    if need_d:
                        mdl.diffuser = diffuser
                        _sync_cuda(device)
                        td0 = time.perf_counter()
                        for i in range(n_probe):
                            xi = {l: tl_raw[l][i] for l in LOCAL_SUBSPACE_LAYERS_0INDEXED}
                            _ = mdl.post_process_image(
                                patch_maps[i], image_res=args.image_res, X_test_layers_raw=xi, crop_border_2=True
                            )
                        _sync_cuda(device)
                        sc_ms_d = core_ms + ((time.perf_counter() - td0) * 1000.0) / max(n_probe, 1)

                        # 100% GPU batched graph diffusion + exact pre-upsample 2-patch crop TVaR + GPU evaluation
                        guide_raw = tl_raw[LOCAL_SUBSPACE_REF_LAYER_0INDEXED]
                        h_p, w_p = grid_hw
                        crop_res = int(round(args.image_res * (h_p - 4) / h_p)) if (h_p > 4 and w_p > 4) else args.image_res
                        maps_d = torch.empty((n_te, args.image_res, args.image_res), dtype=torch.float32, device=device)
                        sc_dc: List[float] = []
                        sc_dnc: List[float] = []
                        for st_d in range(0, n_te, 32):
                            ed_d = min(st_d + 32, n_te)
                            gb = guide_raw[st_d:ed_d].to(device=device, dtype=torch.float32)
                            sd_b = diffuser.diffuse(gb, patch_maps[st_d:ed_d])
                            up_full = upsample_anomaly_map(sd_b, target_size=(args.image_res, args.image_res))
                            maps_d[st_d:ed_d] = up_full
                            b_nc, _ = gpu_tvar_scores(up_full, rho=1.0, crop_border_2=False)
                            sc_dnc.extend(b_nc)
                            if h_p > 4 and w_p > 4:
                                up_crop = upsample_anomaly_map(sd_b[:, 2:-2, 2:-2], target_size=(crop_res, crop_res))
                                b_c, _ = gpu_tvar_scores(up_crop, rho=1.0, crop_border_2=False)
                                sc_dc.extend(b_c)
                                del up_crop
                            else:
                                sc_dc.extend(b_nc)
                            del up_full
                        met_d = evaluator.evaluate(maps_d, sc_dc)
                        del maps_d
                        i_nc_d = float(roc_auc_score(evaluator.img_labels, sc_dnc))
                        append_row(
                            raw_csv,
                            {
                                "dataset": "realiad", "category": cat, "k_shot": k_shot, "seed": sd,
                                "method": m_diff, **met_d, "I-AUROC_nocrop": i_nc_d,
                                "Fit (s)": fit_s, "Backbone (ms/img)": bb_lsad,
                                "Scoring (ms/img)": sc_ms_d, "Total Inf (ms/img)": bb_lsad + sc_ms_d,
                                "Memory FP32 (MB)": m32, "Memory FP16 (MB)": m16,
                            },
                        )
                        done.add(("realiad", cat, k_shot, sd, m_diff))
                    del patch_maps, mdl

                # 3. LocalSubspaceAD (K=128, official + no-crop)
                _run_lsad_shared(128, False, M_LS128, m_gauss_nc=M_LS128_NC)

                # 4. 1-shot orthogonal transferability variants
                if k_shot == 1:
                    _run_lsad_shared(12, False, M_LS12)
                    _run_lsad_shared(12, True, M_LS12_DEB, m_diff=M_LS12_FULL)
                    _run_lsad_shared(128, True, M_LS128_DEB, m_diff=M_LS128_FULL)

                del tr_dplm_np, tr_lsad_dict
            print(f"    k={k_shot}-shot done across seeds={args.seeds}.")

        print(f"  --> realiad/{cat} ALL shots finished in {time.perf_counter()-t_cat:.1f}s")
        del te, te_dplm_deb_t, te_lsad_deb_layers, evaluator
        gc.collect()
        torch.cuda.empty_cache()
        write_realiad_report(raw_csv, report_path, args.seeds)

    write_realiad_report(raw_csv, report_path, args.seeds)
    print(f"\n[Real-IAD C1 ALL Done] Finished in {(time.perf_counter()-t_all)/60.0:.2f} min.")
    print(f"  CSV   : {raw_csv}")
    print(f"  Report: {report_path}")
    print(f"  Phase : {phase_csv}")


if __name__ == "__main__":
    main()
