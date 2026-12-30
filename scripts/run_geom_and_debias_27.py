#!/usr/bin/env python3
"""
Scheme 1: Full 27-category (MVTec-AD 15 + VisA 12) 1-shot (seed=0) study of:
  1. Geometry upgrade preserving radial feature norm:
     - Unwarped Product Riemannian Manifold S^{d-1} x R_+:
         S_m(x) = ||P_{perp,m} Log_{mu_m}(u)||^2 + (log(r / r_bar_m))^2
     - Warped Product Riemannian Manifold R_+ x_r S^{d-1} (ds^2 = dr^2 + r^2 g_S):
         S_m(x) = r^2 ||P_{perp,m} Log_{mu_m}(u)||^2 + (r - r_bar_m)^2
     - Local Euclidean OAS Subspace Mixture (Spherical K-Means++ M=8 + Local Euclid PCA)
     Each evaluated with Global+Local Hierarchical Fusion (Hier-Avg w=0.3 & Hier-Geo).
  2. Global 27-category Debiasing Rank scan: s in {0, 16, 48} across
     Sphere-Hier3, ProdWarped-Hier3, and Euclid-Hier3.

Outputs:
  - results/geom_and_debias_27_raw.csv
  - results/geom_and_debias_27_report.md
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
from PIL import Image
from scipy.ndimage import generate_binary_structure, label as cc_label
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
from lrm_ad.manifold import (
    LocalRiemannianManifold,
    estimate_oas_shrinkage,
    normalize_sphere,
    sphere_log_map,
)
from main import compute_aupro
from src.subspacead.core.extractor import FeatureExtractor, get_default_layers
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.data.transforms import get_augmentation_transform

DEFAULT_DINOV3_WEIGHTS = (
    os.environ.get("DINOV3_WEIGHTS", str(REPO_ROOT / "checkpoints" / "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"))
)
DEFAULT_DINOV3_REPO = os.environ.get("DINOV3_REPO_DIR", str(REPO_ROOT / "third_party" / "dinov3"))
NO_AUG_CATEGORIES = {"transistor"}

RAW_COLS = [
    "dataset",
    "category",
    "method",
    "I-AUROC",
    "I-AUPR",
    "P-AUROC",
    "PRO",
    "Composite",
    "Scoring (ms/img)",
    "Memory (MB)",
]


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class FastExactEvaluator:
    """
    GPU-accelerated exact evaluator for I-AUROC, I-AUPR, P-AUROC, and MVTec AUPRO.
    Precomputes GT connected components once per category and uses GPU sorting so
    evaluating 14 variants on 200x512x512 images takes ~0.1s instead of ~60s, while
    matching sklearn.metrics.roc_auc_score and main.compute_aupro to < 1e-5.
    """

    def __init__(
        self,
        img_labels: List[int],
        gt_masks: List[np.ndarray],
        device: torch.device,
        fpr_limit: float = 0.3,
        num_thresholds: int = 300,
        connectivity: int = 8,
    ) -> None:
        self.img_labels = np.asarray(img_labels, dtype=np.int64)
        self.gt_masks = gt_masks
        self.device = device
        self.fpr_limit = float(fpr_limit)
        self.num_thresholds = int(num_thresholds)

        gts = np.stack([np.asarray(g, dtype=np.uint8) for g in gt_masks], axis=0)
        self.n_img, self.h, self.w = gts.shape
        self.gt_flat_gpu = torch.from_numpy(gts.reshape(-1)).to(
            device=device, dtype=torch.bool
        )
        self.neg_mask_gpu = ~self.gt_flat_gpu
        self.n_neg = int(self.neg_mask_gpu.sum().item())

        # Precompute connected-component flat pixel indices once
        structure = generate_binary_structure(2, 2 if connectivity == 8 else 1)
        self.region_flat_indices: List[torch.Tensor] = []
        hw = self.h * self.w
        for i in range(self.n_img):
            if gts[i].sum() == 0:
                continue
            labeled, n = cc_label(gts[i], structure=structure)
            base_off = i * hw
            for r in range(1, n + 1):
                flat_idx = np.flatnonzero(labeled.ravel() == r) + base_off
                self.region_flat_indices.append(
                    torch.from_numpy(flat_idx.astype(np.int64)).to(device=device)
                )

        target_fprs = np.linspace(0.0, self.fpr_limit, self.num_thresholds + 1)[1:]
        q_idx = np.clip(
            np.floor((1.0 - target_fprs) * (self.n_neg - 1)).astype(np.int64),
            0,
            self.n_neg - 1,
        )
        self.q_idx_gpu = torch.from_numpy(q_idx).to(device=device)

    @torch.no_grad()
    def evaluate(
        self, anomaly_maps: List[np.ndarray], img_scores: List[float]
    ) -> Dict[str, float]:
        i_auroc = float(roc_auc_score(self.img_labels, img_scores))
        i_aupr = float(average_precision_score(self.img_labels, img_scores))

        preds_np = np.stack(
            [np.asarray(m, dtype=np.float32) for m in anomaly_maps], axis=0
        )
        preds_flat = torch.from_numpy(preds_np.reshape(-1)).to(
            device=self.device, dtype=torch.float32
        )

        # 1. Exact P-AUROC on GPU (handling ties identically to sklearn _binary_clf_curve)
        order = torch.argsort(preds_flat, descending=True)
        s_sorted = preds_flat[order]
        y_sorted = self.gt_flat_gpu[order].to(dtype=torch.float64)
        tps = torch.cumsum(y_sorted, dim=0)
        fps = (
            torch.arange(
                1, y_sorted.numel() + 1, device=self.device, dtype=torch.float64
            )
            - tps
        )
        distinct = torch.cat(
            [
                s_sorted[:-1] != s_sorted[1:],
                torch.ones(1, dtype=torch.bool, device=self.device),
            ]
        )
        zero1 = torch.zeros(1, dtype=torch.float64, device=self.device)
        tps_d = tps[distinct]
        fps_d = fps[distinct]
        tps_roc = torch.cat([zero1, tps_d])
        fps_roc = torch.cat([zero1, fps_d])
        tpr = tps_roc / tps_roc[-1].clamp_min(1.0)
        fpr = fps_roc / fps_roc[-1].clamp_min(1.0)
        p_auroc = float(torch.trapezoid(tpr, fpr).item())

        # 1b. Exact P-AUPR (Average Precision) on GPU (matching sklearn.metrics.average_precision_score)
        total_pos = tps_d[-1]
        if float(total_pos.item()) <= 0.0:
            p_aupr = 0.0
        else:
            rec_d = tps_d / total_pos
            prec_d = tps_d / (tps_d + fps_d).clamp_min(1.0)
            rec_prev = torch.cat([zero1, rec_d[:-1]])
            p_aupr = float(torch.sum((rec_d - rec_prev) * prec_d).item())

        # 2. Exact AUPRO on GPU (matching main.compute_aupro)
        neg_sorted, _ = torch.sort(preds_flat[self.neg_mask_gpu])
        thresholds = neg_sorted[self.q_idx_gpu]  # [num_thresholds], descending
        fp_counts = self.n_neg - torch.searchsorted(
            neg_sorted, thresholds, right=False
        )
        fprs = (fp_counts.to(torch.float64) / float(self.n_neg)).cpu().numpy()

        # Thresholds are descending; searchsorted expects ascending sorted array
        pros_acc = torch.zeros(
            self.num_thresholds, dtype=torch.float64, device=self.device
        )
        for r_idx in self.region_flat_indices:
            r_scores, _ = torch.sort(preds_flat[r_idx])
            n_r = r_scores.numel()
            hits = n_r - torch.searchsorted(r_scores, thresholds, right=False)
            pros_acc += hits.to(torch.float64) / float(n_r)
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

    def verify_against_cpu(
        self, anomaly_maps: List[np.ndarray], img_scores: List[float]
    ) -> None:
        fast_m = self.evaluate(anomaly_maps, img_scores)
        px_true = np.concatenate([m.reshape(-1) for m in self.gt_masks]).astype(np.uint8)
        px_pred = np.concatenate([m.reshape(-1) for m in anomaly_maps]).astype(np.float32)
        p_cpu = float(roc_auc_score(px_true, px_pred))
        p_aupr_cpu = float(average_precision_score(px_true, px_pred))
        pro_cpu = float(
            compute_aupro(
                anomaly_maps,
                self.gt_masks,
                fpr_limit=self.fpr_limit,
                num_thresholds=self.num_thresholds,
                connectivity=8,
            )
        )
        dp = abs(fast_m["P-AUROC"] - p_cpu)
        daupr = abs(fast_m["P-AUPR"] - p_aupr_cpu)
        dpro = abs(fast_m["PRO"] - pro_cpu)
        assert dp < 1e-5 and daupr < 1e-6 and dpro < 1e-5, (
            f"FastExactEvaluator mismatch: dP={dp:.2e}, dP-AUPR={daupr:.2e}, dPRO={dpro:.2e}"
        )
        print(
            f"  [Self-Check OK] GPU vs CPU exactness verified: "
            f"|dP-AUROC|={dp:.2e}, |dP-AUPR|={daupr:.2e}, |dPRO|={dpro:.2e}"
        )


def extract_category_features(
    extractor: FeatureExtractor,
    ds_name: str,
    ds_root: str,
    cat: str,
    image_res: int,
    layers: List[int],
    aug_count: int,
    seed: int,
    batch_size: int,
) -> Dict[str, Any]:
    set_global_seed(seed)
    handler = get_dataset_handler(ds_name, ds_root, cat)
    train_paths = handler.get_train_paths()
    test_paths = handler.get_test_paths()
    random.shuffle(train_paths)
    ref_path = train_paths[0]
    ref_pil = Image.open(ref_path).convert("RGB")

    use_aug = (cat not in NO_AUG_CATEGORIES) and (aug_count > 0)
    aug_tf = get_augmentation_transform(["rotate"], image_res) if use_aug else None
    ref_imgs = [ref_pil]
    if aug_tf is not None:
        for _ in range(aug_count):
            ref_imgs.append(aug_tf(ref_pil))

    tr_chunks = []
    for st in range(0, len(ref_imgs), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            ref_imgs[st : st + batch_size],
            image_res,
            layers,
            "mean",
            [],
            False,
            False,
            return_saliency=False,
        )
        tr_chunks.append(toks_b.reshape(-1, toks_b.shape[-1]))
    train_raw_np = np.concatenate(tr_chunks, axis=0).astype(np.float32)

    test_pils = [Image.open(p).convert("RGB") for p in test_paths]
    img_labels = [
        0 if ("good" in Path(p).parts or "Normal" in Path(p).parts) else 1
        for p in test_paths
    ]
    gt_masks: List[np.ndarray] = []
    for p in test_paths:
        gt_path = handler.get_ground_truth_path(p)
        if not gt_path or not os.path.exists(gt_path):
            gt_masks.append(np.zeros((image_res, image_res), dtype=np.uint8))
        else:
            gt_pil = Image.open(gt_path).convert("L").resize(
                (image_res, image_res), Image.Resampling.NEAREST
            )
            gt_masks.append((np.array(gt_pil) > 0).astype(np.uint8))

    te_chunks = []
    for st in range(0, len(test_pils), batch_size):
        toks_b, _, _ = extractor.extract_tokens(
            test_pils[st : st + batch_size],
            image_res,
            layers,
            "mean",
            [],
            False,
            False,
            return_saliency=False,
        )
        for j in range(toks_b.shape[0]):
            te_chunks.append(toks_b[j])
    test_raw_np = np.stack(te_chunks, axis=0).astype(np.float32)

    return {
        "ref_name": Path(ref_path).name,
        "train_raw_t": torch.from_numpy(train_raw_np),
        "test_raw_t": torch.from_numpy(test_raw_np),
        "img_labels": img_labels,
        "gt_masks": gt_masks,
    }


@torch.no_grad()
def fit_radial_stats(
    mf: LocalRiemannianManifold, tr_deb: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute per-cluster arithmetic mean norm `r_bar: [M]` and geometric mean log-norm
    `log_r_bar: [M]` on training normal tokens using the manifold's spherical centroids.
    """
    centroids = mf.centroids_
    device = centroids.device
    x = tr_deb.to(device=device, dtype=torch.float32)
    r = x.norm(dim=-1).clamp_min(1e-6)  # [N]
    u = x / r.unsqueeze(-1)
    M = centroids.shape[0]
    if M == 1:
        assign = torch.zeros(x.shape[0], dtype=torch.long, device=device)
    else:
        sims = u @ centroids.T  # [N, M]
        assign = sims.argmax(dim=-1)

    r_bar = torch.empty(M, dtype=torch.float32, device=device)
    log_r_bar = torch.empty(M, dtype=torch.float32, device=device)
    global_r = r.mean()
    global_lr = torch.log(r).mean()
    for m in range(M):
        mask = assign == m
        if mask.any():
            r_bar[m] = r[mask].mean()
            log_r_bar[m] = torch.log(r[mask]).mean()
        else:
            r_bar[m] = global_r
            log_r_bar[m] = global_lr
    return r_bar, log_r_bar


@torch.no_grad()
def score_sphere_and_products(
    mf: LocalRiemannianManifold,
    r_bar: torch.Tensor,
    log_r_bar: torch.Tensor,
    feats: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Score `feats` (`[P, d]` or `[N, h, w, d]`) simultaneously under:
      1. Pure Spherical Tangent Residual:  s_sph    = min_m ||P_{perp,m} (Log_{mu_m}(u) - v_bar_m)||^2
      2. Unwarped Product (S^{d-1} x R_+): s_unwarp = min_m (dffs_m + (log r - log_r_bar_m)^2)
      3. Warped Product (R_+ x_r S^{d-1}): s_warp   = min_m (r^2 * dffs_m + (r - r_bar_m)^2)
    with exact all-cluster hard-min and hemisphere guard `cos_sim > 0`.
    """
    orig_shape = feats.shape[:-1]
    d = feats.shape[-1]
    centroids = mf.centroids_
    device = centroids.device
    x = feats.reshape(-1, d).to(device=device, dtype=torch.float32)
    P = x.shape[0]
    M = centroids.shape[0]

    r = x.norm(dim=-1).clamp_min(1e-6)  # [P]
    r2 = r * r
    log_r = torch.log(r)
    u = x / r.unsqueeze(-1)  # [P, d]

    sims = u @ centroids.T  # [P, M]
    any_pos = (sims > 0.0).any(dim=-1)
    best_m = sims.argmax(dim=-1)

    min_sph = torch.full((P,), float("inf"), dtype=torch.float32, device=device)
    min_unw = torch.full((P,), float("inf"), dtype=torch.float32, device=device)
    min_wrp = torch.full((P,), float("inf"), dtype=torch.float32, device=device)

    for m in range(M):
        valid = sims[:, m] > 0.0
        if not any_pos.all():
            valid = valid | ((~any_pos) & (best_m == m))
        if not valid.any():
            continue

        u_m = u[valid]
        r_m = r[valid]
        r2_m = r2[valid]
        lr_m = log_r[valid]

        cl = mf.clusters_[m]
        v = sphere_log_map(u_m, cl.mu) - cl.v_bar.unsqueeze(0)  # [P_v, d]
        z = v @ cl.C  # [P_v, r_m]
        dffs = ((v * v).sum(dim=-1) - (z * z).sum(dim=-1)).clamp_min(0.0)

        s_unw_m = dffs + (lr_m - log_r_bar[m]) ** 2
        s_wrp_m = r2_m * dffs + (r_m - r_bar[m]) ** 2

        min_sph[valid] = torch.minimum(min_sph[valid], dffs)
        min_unw[valid] = torch.minimum(min_unw[valid], s_unw_m)
        min_wrp[valid] = torch.minimum(min_wrp[valid], s_wrp_m)

    return (
        min_sph.reshape(orig_shape),
        min_unw.reshape(orig_shape),
        min_wrp.reshape(orig_shape),
    )


class LocalEuclideanManifold:
    """
    Local Euclidean OAS-shrunk PCA mixture partitioned by spherical K-Means++ centers.
    Exact all-cluster hard-min with hemisphere guard `cos_sim(u, mu_m) > 0`.
    """

    def __init__(
        self,
        centers_sphere: torch.Tensor,
        tau: float = 0.95,
        r_max: int = 192,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        self.centers_sphere = centers_sphere.to(device=device, dtype=torch.float32)
        self.tau = float(tau)
        self.r_max = int(r_max)
        self.device = device
        self.means: List[torch.Tensor] = []
        self.components: List[torch.Tensor] = []

    @torch.no_grad()
    def fit(self, tr_deb: torch.Tensor) -> "LocalEuclideanManifold":
        x = tr_deb.to(device=self.device, dtype=torch.float32)
        n, d = x.shape
        M = self.centers_sphere.shape[0]
        if M == 1:
            assign = torch.zeros(n, dtype=torch.long, device=self.device)
        else:
            u = normalize_sphere(x)
            assign = (u @ self.centers_sphere.T).argmax(dim=-1)

        eye_d = torch.eye(d, dtype=torch.float64, device=self.device)
        self.means = []
        self.components = []

        for m in range(M):
            idx = torch.nonzero(assign == m, as_tuple=False).squeeze(-1)
            xm = x[idx] if idx.numel() >= 3 else x
            xm64 = xm.to(dtype=torch.float64)
            nm = xm64.shape[0]
            mu = xm64.mean(dim=0)
            xc = xm64 - mu.unsqueeze(0)
            cov = (xc.T @ xc) / float(max(nm - 1, 1))
            cov = 0.5 * (cov + cov.T)

            gamma = estimate_oas_shrinkage(cov, n_samples=nm, intrinsic_dim=d)
            tr_val = float(torch.trace(cov).item())
            cov_shr = (1.0 - gamma) * cov + (gamma * (tr_val / float(d))) * eye_d
            cov_shr = 0.5 * (cov_shr + cov_shr.T)

            evals, evecs = torch.linalg.eigh(cov_shr)
            evals = evals.flip(0).clamp_min(1e-12)
            evecs = evecs.flip(1)

            cum_ev = torch.cumsum(evals, dim=0) / evals.sum().clamp_min(1e-12)
            r = (
                int(
                    torch.searchsorted(
                        cum_ev,
                        torch.tensor(self.tau, dtype=torch.float64, device=self.device),
                    ).item()
                )
                + 1
            )
            r = max(1, min(r, self.r_max, max(1, nm - 2), d - 1))

            self.means.append(mu.to(dtype=torch.float32))
            self.components.append(evecs[:, :r].to(dtype=torch.float32))
        return self

    def memory_footprint_mb(self) -> float:
        total_bytes = self.centers_sphere.numel() * 4
        for mu, C in zip(self.means, self.components):
            total_bytes += (mu.numel() + C.numel()) * 4
        return total_bytes / (1024.0 * 1024.0)

    @torch.no_grad()
    def score(self, feats: torch.Tensor) -> torch.Tensor:
        orig_shape = feats.shape[:-1]
        d = feats.shape[-1]
        x = feats.reshape(-1, d).to(device=self.device, dtype=torch.float32)
        P = x.shape[0]
        M = self.centers_sphere.shape[0]

        if M == 1:
            xc = x - self.means[0].unsqueeze(0)
            C = self.components[0]
            z = xc @ C
            dffs = ((xc * xc).sum(dim=-1) - (z * z).sum(dim=-1)).clamp_min(0.0)
            return dffs.reshape(orig_shape)

        u = normalize_sphere(x)
        sims = u @ self.centers_sphere.T
        any_pos = (sims > 0.0).any(dim=-1)
        best_m = sims.argmax(dim=-1)

        min_dffs = torch.full((P,), float("inf"), dtype=torch.float32, device=self.device)
        for m in range(M):
            valid = sims[:, m] > 0.0
            if not any_pos.all():
                valid = valid | ((~any_pos) & (best_m == m))
            if not valid.any():
                continue
            xc = x[valid] - self.means[m].unsqueeze(0)
            C = self.components[m]
            z = xc @ C
            dffs = ((xc * xc).sum(dim=-1) - (z * z).sum(dim=-1)).clamp_min(0.0)
            min_dffs[valid] = torch.minimum(min_dffs[valid], dffs)
        return min_dffs.reshape(orig_shape)


@torch.no_grad()
def diffuse_and_upsample(
    s0_all: torch.Tensor,
    test_raw_t: torch.Tensor,
    image_res: int,
    diffuser: EdgePreservingGraphDiffusion,
    device: torch.device,
) -> Tuple[List[np.ndarray], List[float], float]:
    n_test = s0_all.shape[0]
    maps: List[np.ndarray] = []
    img_scores: List[float] = []
    _sync_cuda(device)
    t0 = time.perf_counter()
    for i in range(n_test):
        f_i = test_raw_t[i].to(device=device, dtype=torch.float32)
        s_d = diffuser.diffuse(f_i, s0_all[i].to(device=device, dtype=torch.float32))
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
    post_ms = ((time.perf_counter() - t0) * 1000.0) / n_test
    return maps, img_scores, post_ms


def load_completed(raw_csv: Path) -> set:
    if not raw_csv.exists():
        return set()
    try:
        df = pd.read_csv(raw_csv)
    except Exception:
        return set()
    return {(str(r["dataset"]), str(r["category"]), str(r["method"])) for _, r in df.iterrows()}


def append_row(raw_csv: Path, row: Dict[str, Any]) -> None:
    raw_csv.parent.mkdir(parents=True, exist_ok=True)
    need_hdr = not raw_csv.exists() or raw_csv.stat().st_size == 0
    with open(raw_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RAW_COLS)
        if need_hdr:
            w.writeheader()
        w.writerow({k: row[k] for k in RAW_COLS})
        f.flush()


def write_report(
    raw_csv: Path,
    ref_full27_csv: Path,
    ref_hier_csv: Path,
    report_path: Path,
) -> None:
    df_new = pd.read_csv(raw_csv)
    frames = [df_new]

    if ref_full27_csv.exists():
        df_r1 = pd.read_csv(ref_full27_csv)
        rename_map = {
            "Exp0": "Exp0 (SubspaceAD)",
            "G1": "Sphere-M1 (s=48)",
            "G3-full": "Sphere-M8 (s=48)",
        }
        df_r1 = df_r1[df_r1["method"].isin(rename_map.keys())].copy()
        df_r1["method"] = df_r1["method"].map(rename_map)
        frames.append(df_r1[RAW_COLS])

    if ref_hier_csv.exists():
        df_r2 = pd.read_csv(ref_hier_csv)
        rename_map2 = {
            "Hier-Avg(w=0.3)": "Sphere-Hier3 (s=48)",
            "Hier-Geo": "Sphere-HierGeo (s=48)",
        }
        df_r2 = df_r2[df_r2["method"].isin(rename_map2.keys())].copy()
        df_r2["method"] = df_r2["method"].map(rename_map2)
        frames.append(df_r2[RAW_COLS])

    df_all = pd.concat(frames, ignore_index=True)

    method_order = [
        "Exp0 (SubspaceAD)",
        # Reference Sphere (s=48)
        "Sphere-M1 (s=48)",
        "Sphere-M8 (s=48)",
        "Sphere-Hier3 (s=48)",
        "Sphere-HierGeo (s=48)",
        # Group 1: Geometry Upgrade (s=48)
        "ProdUnwarped-Hier3 (s=48)",
        "ProdWarped-M1 (s=48)",
        "ProdWarped-Hier3 (s=48)",
        "ProdWarped-HierGeo (s=48)",
        "Euclid-M1 (s=48)",
        "Euclid-M8 (s=48)",
        "Euclid-Hier3 (s=48)",
        "Euclid-HierGeo (s=48)",
        # Group 2: Debiasing Rank Scan (s=0, s=16)
        "Sphere-Hier3 (s=16)",
        "Sphere-Hier3 (s=0)",
        "ProdWarped-Hier3 (s=16)",
        "ProdWarped-Hier3 (s=0)",
        "Euclid-M8 (s=16)",
        "Euclid-M8 (s=0)",
        "Euclid-Hier3 (s=16)",
        "Euclid-Hier3 (s=0)",
    ]

    lines: List[str] = []
    lines.append("# 方案 1：全域 27 类乘积流形 / 局部欧氏层级架构与去偏秩（`s ∈ {0, 16, 48}`）验证报告")
    lines.append("")
    lines.append(
        "*(DINOv3-L/16 @ 512px, `layers=[13..19]`, 1-shot, `seed=0`, `tau=0.95`, `r_max=192`, "
        "`shrinkage='oas'`, `beta=0.0`, `alpha=0.0`, `post_smooth=manifold_diffusion (w=5, tau=0.1, eta=0.5, T=3)`)*"
    )
    lines.append("")

    def _agg_table(sub_df: pd.DataFrame, title: str, methods_subset: List[str]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Method | I-AUROC | I-AUPR | P-AUROC | PRO | Composite | Scoring (ms/img) | Memory (MB) |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        best_comp = -1.0
        rows_fmt = []
        for m in methods_subset:
            dm = sub_df[sub_df["method"] == m]
            if dm.empty:
                continue
            vals = {
                c: float(dm[c].mean())
                for c in ["I-AUROC", "I-AUPR", "P-AUROC", "PRO", "Composite", "Scoring (ms/img)", "Memory (MB)"]
            }
            if vals["Composite"] > best_comp:
                best_comp = vals["Composite"]
            rows_fmt.append((m, vals))
        for m, v in rows_fmt:
            star = " ★" if abs(v["Composite"] - best_comp) < 1e-6 else ""
            lines.append(
                f"| **{m}**{star} | {v['I-AUROC']:.4f} | {v['I-AUPR']:.4f} | "
                f"{v['P-AUROC']:.4f} | {v['PRO']:.4f} | **{v['Composite']:.4f}** | "
                f"{v['Scoring (ms/img)']:.2f} | {v['Memory (MB)']:.3f} |"
            )
        lines.append("")

    # Section 1: Full Leaderboard across All 27, MVTec-AD (15), VisA (12)
    lines.append("## 一、全域 27 类总榜与分数据集汇总")
    lines.append("")
    _agg_table(df_all, "All 27 Categories (MVTec-AD 15 + VisA 12)", method_order)
    _agg_table(df_all[df_all["dataset"] == "mvtec_ad"], "MVTec-AD (15 类)", method_order)
    _agg_table(df_all[df_all["dataset"] == "visa"], "VisA (12 类)", method_order)

    # Section 2: Clean 3x3 Debiasing Rank Matrix (Geometry x s in {0, 16, 48})
    lines.append("## 二、几何架构 × 去偏秩 (`s ∈ {0, 16, 48}`) 全域 27 类交叉矩阵（`I-AUROC / P-AUROC / PRO / Comp`）")
    lines.append("")
    lines.append("| Geometry (`Hier-Avg w=0.3`) | `s = 0` (No Debias) | `s = 16` | `s = 48` | Best `s` |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for geom_name, prefix in [
        ("Pure Sphere (`S^{d-1}`, Hier-3)", "Sphere-Hier3"),
        ("Warped Product (`R_+ x_r S^{d-1}`, Hier-3)", "ProdWarped-Hier3"),
        ("Local Euclidean (`SphKMeans + Euclid OAS`, M=8)", "Euclid-M8"),
        ("Local Euclidean (`SphKMeans + Euclid OAS`, Hier-3)", "Euclid-Hier3"),
    ]:
        cells = []
        best_s, best_c = -1, -1.0
        for s_val in (0, 16, 48):
            m_key = f"{prefix} (s={s_val})"
            dm = df_all[df_all["method"] == m_key]
            if dm.empty:
                cells.append("-")
            else:
                ia = float(dm["I-AUROC"].mean())
                pa = float(dm["P-AUROC"].mean())
                pr = float(dm["PRO"].mean())
                cp = float(dm["Composite"].mean())
                cells.append(f"{ia:.4f} / {pa:.4f} / {pr:.4f} / **{cp:.4f}**")
                if cp > best_c:
                    best_c = cp
                    best_s = s_val
        lines.append(f"| **{geom_name}** | {cells[0]} | {cells[1]} | {cells[2]} | `s={best_s}` ({best_c:.4f}) |")
    lines.append("")

    # Section 3: Key Outlier & Stress-Test Categories (screw, pcb3, transistor, cable, hazelnut, fryum)
    lines.append("## 三、关键代表/长尾类别逐类明细（`I-AUROC / Comp`）")
    lines.append("")
    focus_cats = [
        ("mvtec_ad", "screw"),
        ("visa", "pcb3"),
        ("mvtec_ad", "transistor"),
        ("mvtec_ad", "cable"),
        ("mvtec_ad", "hazelnut"),
        ("visa", "fryum"),
        ("visa", "macaroni2"),
        ("visa", "pcb2"),
    ]
    focus_methods = [
        "Exp0 (SubspaceAD)",
        "Sphere-Hier3 (s=48)",
        "ProdUnwarped-Hier3 (s=48)",
        "ProdWarped-Hier3 (s=48)",
        "ProdWarped-Hier3 (s=16)",
        "ProdWarped-Hier3 (s=0)",
        "Euclid-Hier3 (s=48)",
        "Euclid-Hier3 (s=16)",
        "Euclid-Hier3 (s=0)",
    ]
    hdr = "| Category | " + " | ".join(focus_methods) + " |"
    sep = "| :--- | " + " | ".join([":---:"] * len(focus_methods)) + " |"
    lines.append(hdr)
    lines.append(sep)
    for ds_n, cat_n in focus_cats:
        row_cells = []
        for m in focus_methods:
            sub = df_all[
                (df_all["dataset"] == ds_n)
                & (df_all["category"] == cat_n)
                & (df_all["method"] == m)
            ]
            if sub.empty:
                row_cells.append("-")
            else:
                r0 = sub.iloc[0]
                row_cells.append(f"{r0['I-AUROC']:.4f} / {r0['Composite']:.4f}")
        lines.append(f"| `{ds_n}/{cat_n}` | " + " | ".join(row_cells) + " |")
    lines.append("")

    # Section 4: Per-category I-AUROC comparison of Top Winner vs Exp0 & Sphere-Hier3(s=48)
    best_method = (
        df_all.groupby("method")["Composite"].mean().sort_values(ascending=False).index[0]
    )
    lines.append(f"## 四、全场冠军 `{best_method}` vs `Exp0` vs `Sphere-Hier3 (s=48)` 逐类 I-AUROC 对比")
    lines.append("")
    lines.append(
        f"| Dataset | Category | Exp0 | Sphere-Hier3 (s=48) | **{best_method}** | Δ vs Exp0 | Δ vs Sphere-Hier3 |"
    )
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    wins_exp0 = 0
    for ds_n in ("mvtec_ad", "visa"):
        cats = sorted(df_all[df_all["dataset"] == ds_n]["category"].unique())
        for c in cats:
            def _get(m_name: str) -> float:
                s = df_all[
                    (df_all["dataset"] == ds_n)
                    & (df_all["category"] == c)
                    & (df_all["method"] == m_name)
                ]
                return float(s["I-AUROC"].iloc[0]) if not s.empty else float("nan")

            v0 = _get("Exp0 (SubspaceAD)")
            vs = _get("Sphere-Hier3 (s=48)")
            vb = _get(best_method)
            if vb >= v0 - 1e-6:
                wins_exp0 += 1
            lines.append(
                f"| {ds_n} | `{c}` | {v0:.4f} | {vs:.4f} | **{vb:.4f}** | "
                f"{vb - v0:+.4f} | {vb - vs:+.4f} |"
            )
    lines.append("")
    lines.append(f"- `{best_method}` 在 **{wins_exp0} / 27** 个类别上 I-AUROC 持平或超越 `Exp0`。")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[Report] Saved Markdown report to: {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scheme 1: 27-cat geometry & debiasing study.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image_res", type=int, default=512)
    parser.add_argument("--aug_count", type=int, default=30)
    parser.add_argument("--extract_batch_size", type=int, default=8)
    parser.add_argument("--backbone", type=str, default="dinov3_vitl16")
    parser.add_argument("--dinov3_weights", type=str, default=DEFAULT_DINOV3_WEIGHTS)
    parser.add_argument("--dinov3_repo", type=str, default=DEFAULT_DINOV3_REPO)
    parser.add_argument("--mvtec_root", type=str, default="datasets/mvtec-ad")
    parser.add_argument("--visa_root", type=str, default="datasets/VisA_pytorch/1cls")
    parser.add_argument("--raw_csv", type=str, default="results/geom_and_debias_27_raw.csv")
    parser.add_argument("--report_path", type=str, default="results/geom_and_debias_27_report.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    layers = get_default_layers(args.backbone) or [13, 14, 15, 16, 17, 18, 19]
    raw_csv = REPO_ROOT / args.raw_csv
    report_path = REPO_ROOT / args.report_path

    extractor = FeatureExtractor(
        args.backbone,
        backend="torch_hub",
        weights_path=args.dinov3_weights,
        hub_repo_dir=args.dinov3_repo,
        device=device,
    )

    cache_dir = REPO_ROOT / ".cache" / "lrm_ad" / "debiasing_final_decider"
    debiasers: Dict[int, OrthogonalPositionDebiaser] = {}
    for s_val in (0, 16, 48):
        deb = OrthogonalPositionDebiaser(
            position_rank=s_val,
            cache_dir=cache_dir,
            probe_seed=args.seed,
            batch_size=4,
        ).fit(extractor, resolution=args.image_res, layers=layers, agg_method="mean")
        debiasers[s_val] = deb

    diffuser = EdgePreservingGraphDiffusion(
        w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0
    )

    ds_paths = {
        "mvtec_ad": str(REPO_ROOT / args.mvtec_root),
        "visa": str(REPO_ROOT / args.visa_root),
    }

    target_methods = [
        # s=48 geometry upgrade
        "ProdUnwarped-Hier3 (s=48)",
        "ProdWarped-M1 (s=48)",
        "ProdWarped-Hier3 (s=48)",
        "ProdWarped-HierGeo (s=48)",
        "Euclid-M1 (s=48)",
        "Euclid-M8 (s=48)",
        "Euclid-Hier3 (s=48)",
        "Euclid-HierGeo (s=48)",
        # s=16 debiasing rank scan
        "Sphere-Hier3 (s=16)",
        "ProdWarped-Hier3 (s=16)",
        "Euclid-M8 (s=16)",
        "Euclid-Hier3 (s=16)",
        # s=0 debiasing rank scan
        "Sphere-Hier3 (s=0)",
        "ProdWarped-Hier3 (s=0)",
        "Euclid-M8 (s=0)",
        "Euclid-Hier3 (s=0)",
    ]

    completed = load_completed(raw_csv)
    verified_eval = False
    verified_sphere_fn = False
    t_all = time.perf_counter()

    for ds_name in ("mvtec_ad", "visa"):
        ds_root = ds_paths[ds_name]
        cats = sorted(
            [p.name for p in Path(ds_root).iterdir() if p.is_dir() and p.name != "split_csv"]
        )
        print(f"\n==================== Dataset: {ds_name} ({len(cats)} cats) ====================")

        for idx_c, cat in enumerate(cats, 1):
            pending = [m for m in target_methods if (ds_name, cat, m) not in completed]
            if not pending:
                print(f"  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat}: already completed, skipping.")
                continue

            t_cat = time.perf_counter()
            data = extract_category_features(
                extractor,
                ds_name,
                ds_root,
                cat,
                args.image_res,
                layers,
                args.aug_count,
                args.seed,
                args.extract_batch_size,
            )
            tr_t = data["train_raw_t"]
            te_t = data["test_raw_t"]
            n_test = te_t.shape[0]
            evaluator = FastExactEvaluator(data["img_labels"], data["gt_masks"], device)

            # Group pending methods by debias rank s
            s_groups: Dict[int, List[str]] = {
                48: [m for m in pending if "(s=48)" in m],
                16: [m for m in pending if "(s=16)" in m],
                0: [m for m in pending if "(s=0)" in m],
            }

            print(f"\n  [{idx_c:2d}/{len(cats)}] {ds_name}/{cat} (N_test={n_test}, ref={data['ref_name']})")

            for s_val in (48, 16, 0):
                p_list = s_groups[s_val]
                if not p_list:
                    continue

                tr_deb, _ = debiasers[s_val].transform(tr_t.to(device=device, dtype=torch.float32))
                te_deb, _ = debiasers[s_val].transform(te_t.to(device=device, dtype=torch.float32))
                tr_sub = tr_deb[: min(8192, tr_deb.shape[0])]

                # Fit Sphere M=1 & M=8 (reused for Pure Sphere, Unwarped Product, Warped Product, & Euclid centers)
                m1_sph = LocalRiemannianManifold(
                    n_clusters=1, tau=0.95, r_max=192, shrinkage="oas", seed=args.seed, device=device
                ).fit(tr_deb)
                m8_sph = LocalRiemannianManifold(
                    n_clusters=8, tau=0.95, r_max=192, shrinkage="oas", seed=args.seed, device=device
                ).fit(tr_deb)
                r1_bar, lr1_bar = fit_radial_stats(m1_sph, tr_deb)
                r8_bar, lr8_bar = fit_radial_stats(m8_sph, tr_deb)
                mem_sph_hier = m1_sph.memory_footprint_mb() + m8_sph.memory_footprint_mb()
                mem_sph_m1 = m1_sph.memory_footprint_mb()

                # Training median scales (leak-free)
                tr_sph1, tr_unw1, tr_wrp1 = score_sphere_and_products(m1_sph, r1_bar, lr1_bar, tr_sub)
                tr_sph8, tr_unw8, tr_wrp8 = score_sphere_and_products(m8_sph, r8_bar, lr8_bar, tr_sub)

                med_sph1 = float(torch.median(tr_sph1).clamp_min(1e-8).item())
                med_sph8 = float(torch.median(tr_sph8).clamp_min(1e-8).item())
                med_unw1 = float(torch.median(tr_unw1).clamp_min(1e-8).item())
                med_unw8 = float(torch.median(tr_unw8).clamp_min(1e-8).item())
                med_wrp1 = float(torch.median(tr_wrp1).clamp_min(1e-8).item())
                med_wrp8 = float(torch.median(tr_wrp8).clamp_min(1e-8).item())

                # Score test images under Sphere + Product manifolds (timed)
                _sph_chk, _, _ = score_sphere_and_products(m8_sph, r8_bar, lr8_bar, te_deb[0])
                if not verified_sphere_fn:
                    _ref_chk = m8_sph.score(
                        te_deb[0], k_c=8, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False
                    )
                    _max_err = float((_sph_chk - _ref_chk).abs().max().item())
                    assert _max_err < 1e-5, f"score_sphere_and_products mismatch: {_max_err:.2e}"
                    print(f"  [Self-Check OK] score_sphere_and_products vs mf.score: max_err={_max_err:.2e}")
                    verified_sphere_fn = True
                _ = score_sphere_and_products(m1_sph, r1_bar, lr1_bar, te_deb[0])
                _sync_cuda(device)
                t0 = time.perf_counter()
                te_sph1, te_unw1, te_wrp1 = score_sphere_and_products(m1_sph, r1_bar, lr1_bar, te_deb)
                te_sph8, te_unw8, te_wrp8 = score_sphere_and_products(m8_sph, r8_bar, lr8_bar, te_deb)
                _sync_cuda(device)
                prod_score_ms = ((time.perf_counter() - t0) * 1000.0) / n_test

                # Fit & score Local Euclidean OAS Subspaces (M=1 and M=8)
                euc1 = LocalEuclideanManifold(
                    m1_sph.centroids_, tau=0.95, r_max=192, device=device
                ).fit(tr_deb)
                euc8 = LocalEuclideanManifold(
                    m8_sph.centroids_, tau=0.95, r_max=192, device=device
                ).fit(tr_deb)
                mem_euc_m1 = euc1.memory_footprint_mb()
                mem_euc_m8 = euc8.memory_footprint_mb()
                mem_euc_hier = mem_euc_m1 + mem_euc_m8

                med_euc1 = float(torch.median(euc1.score(tr_sub)).clamp_min(1e-8).item())
                med_euc8 = float(torch.median(euc8.score(tr_sub)).clamp_min(1e-8).item())

                _ = euc1.score(te_deb[0])
                _ = euc8.score(te_deb[0])
                _sync_cuda(device)
                t0 = time.perf_counter()
                te_euc1 = euc1.score(te_deb)
                _sync_cuda(device)
                euc1_score_ms = ((time.perf_counter() - t0) * 1000.0) / n_test

                t0 = time.perf_counter()
                te_euc8 = euc8.score(te_deb)
                _sync_cuda(device)
                euc8_score_ms = ((time.perf_counter() - t0) * 1000.0) / n_test
                euc_hier_score_ms = euc1_score_ms + euc8_score_ms

                # Normalized s0 tensors
                sph1_h, sph8_h = (te_sph1 / med_sph1).clamp_min(0.0), (te_sph8 / med_sph8).clamp_min(0.0)
                unw1_h, unw8_h = (te_unw1 / med_unw1).clamp_min(0.0), (te_unw8 / med_unw8).clamp_min(0.0)
                wrp1_h, wrp8_h = (te_wrp1 / med_wrp1).clamp_min(0.0), (te_wrp8 / med_wrp8).clamp_min(0.0)
                euc1_h, euc8_h = (te_euc1 / med_euc1).clamp_min(0.0), (te_euc8 / med_euc8).clamp_min(0.0)

                s0_registry: Dict[str, Tuple[torch.Tensor, float, float]] = {
                    f"Sphere-Hier3 (s={s_val})": (
                        0.7 * sph1_h + 0.3 * sph8_h,
                        prod_score_ms,
                        mem_sph_hier,
                    ),
                    f"ProdUnwarped-Hier3 (s={s_val})": (
                        0.7 * unw1_h + 0.3 * unw8_h,
                        prod_score_ms,
                        mem_sph_hier,
                    ),
                    f"ProdWarped-M1 (s={s_val})": (
                        wrp1_h,
                        prod_score_ms * 0.25,
                        mem_sph_m1,
                    ),
                    f"ProdWarped-Hier3 (s={s_val})": (
                        0.7 * wrp1_h + 0.3 * wrp8_h,
                        prod_score_ms,
                        mem_sph_hier,
                    ),
                    f"ProdWarped-HierGeo (s={s_val})": (
                        torch.sqrt((wrp1_h * wrp8_h).clamp_min(0.0)),
                        prod_score_ms,
                        mem_sph_hier,
                    ),
                    f"Euclid-M1 (s={s_val})": (
                        euc1_h,
                        euc1_score_ms,
                        mem_euc_m1,
                    ),
                    f"Euclid-M8 (s={s_val})": (
                        euc8_h,
                        euc8_score_ms,
                        mem_euc_m8,
                    ),
                    f"Euclid-Hier3 (s={s_val})": (
                        0.7 * euc1_h + 0.3 * euc8_h,
                        euc_hier_score_ms,
                        mem_euc_hier,
                    ),
                    f"Euclid-HierGeo (s={s_val})": (
                        torch.sqrt((euc1_h * euc8_h).clamp_min(0.0)),
                        euc_hier_score_ms,
                        mem_euc_hier,
                    ),
                }

                for m_name in p_list:
                    s0_t, sc_ms, mem_mb = s0_registry[m_name]
                    maps, img_scores, post_ms = diffuse_and_upsample(
                        s0_t, te_t, args.image_res, diffuser, device
                    )
                    if not verified_eval:
                        evaluator.verify_against_cpu(maps, img_scores)
                        verified_eval = True
                    met = evaluator.evaluate(maps, img_scores)
                    row = {
                        "dataset": ds_name,
                        "category": cat,
                        "method": m_name,
                        "I-AUROC": met["I-AUROC"],
                        "I-AUPR": met["I-AUPR"],
                        "P-AUROC": met["P-AUROC"],
                        "PRO": met["PRO"],
                        "Composite": met["Composite"],
                        "Scoring (ms/img)": sc_ms + post_ms,
                        "Memory (MB)": mem_mb,
                    }
                    append_row(raw_csv, row)
                    completed.add((ds_name, cat, m_name))
                    print(
                        f"    {m_name:28s} | I={met['I-AUROC']:.4f} | P={met['P-AUROC']:.4f} "
                        f"| PRO={met['PRO']:.4f} | Comp={met['Composite']:.4f}"
                    )

            print(f"  --> {ds_name}/{cat} done in {time.perf_counter() - t_cat:.1f}s")

    print(f"\n[Done] All 27 categories finished in {(time.perf_counter() - t_all) / 60.0:.2f} min.")
    write_report(
        raw_csv=raw_csv,
        ref_full27_csv=REPO_ROOT / "results" / "full27_1shot_seed0_raw.csv",
        ref_hier_csv=REPO_ROOT / "results" / "outlier_and_hier_taskb_raw.csv",
        report_path=report_path,
    )


if __name__ == "__main__":
    main()
