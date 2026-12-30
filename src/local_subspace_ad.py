"""
Faithful reproduction of LocalSubspaceAD (Pröll & Hegenbart, arXiv:2611.32424v1)
for DINOv3-L/16, with optional offline multi-probe orthogonal debiasing and
raw-feature-guided edge-preserving graph diffusion hooks.

Layer indexing verification for `dinov3_vitl16` (24 Transformer blocks):
  - `extractor.py` and `dinov3.hub.backbones` enumerate blocks 0..23 (0-indexed).
  - LocalSubspaceAD official DINOv3-L layers {16, 20, 24} (1-indexed) correspond
    strictly to 0-indexed block indices `[15, 19, 23]`.
  - Features from the 3 layers are kept strictly separate (NO layer averaging),
    each having shape `[N, D]` (`D=1024`, per-image grid `32x32` -> `P=1024`).
"""

import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.data.datasets import get_dataset_handler
from src.subspacead.data.transforms import get_augmentation_transform
from src.subspacead.post_process.scoring import post_process_map

# 1-indexed {16, 20, 24} -> 0-indexed (15, 19, 23) for 24-block DINOv3-L/16
LOCAL_SUBSPACE_LAYERS_1INDEXED: Tuple[int, ...] = (16, 20, 24)
LOCAL_SUBSPACE_LAYERS_0INDEXED: Tuple[int, ...] = (15, 19, 23)
LOCAL_SUBSPACE_REF_LAYER_0INDEXED: int = 19  # 1-indexed Layer 20
DPLM_LAYERS_0INDEXED: Tuple[int, ...] = (13, 14, 15, 16, 17, 18, 19)
COMBINED_LAYERS_0INDEXED: Tuple[int, ...] = (13, 14, 15, 16, 17, 18, 19, 23)

NO_AUG_CATEGORIES = {"transistor"}


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_multilayer_features(
    extractor: FeatureExtractor,
    pil_imgs: Sequence[Image.Image],
    res: int = 512,
    layers: Sequence[int] = LOCAL_SUBSPACE_LAYERS_0INDEXED,
    batch_size: int = 8,
) -> Tuple[Dict[int, torch.Tensor], Tuple[int, int]]:
    """
    Extract separate per-layer patch features in a single backbone forward per batch.

    Returns:
        layer_feats: Dict[layer_idx -> FloatTensor of shape `[B_total, h_p, w_p, D]`] on CPU.
        grid_size: `(h_p, w_p)` (e.g., `(32, 32)` for 512px with patch_size=16).
    """
    layer_list = [int(l) for l in layers]
    n_layers = len(layer_list)
    chunks: Dict[int, List[np.ndarray]] = {l: [] for l in layer_list}
    grid_size: Tuple[int, int] = (0, 0)

    for st in range(0, len(pil_imgs), batch_size):
        batch = list(pil_imgs[st : st + batch_size])
        # Single forward pass with agg_method="concat" -> [B, h_p, w_p, L * D]
        toks_cat, grid_size, _ = extractor.extract_tokens(
            batch,
            res,
            layer_list,
            "concat",
            [],
            False,
            False,
            return_saliency=False,
        )
        b_cur, h_p, w_p, total_d = toks_cat.shape
        assert total_d % n_layers == 0, (
            f"Expected concat dim divisible by {n_layers}, got {total_d}"
        )
        d = total_d // n_layers
        toks_split = toks_cat.reshape(b_cur, h_p, w_p, n_layers, d)
        for li_pos, l_idx in enumerate(layer_list):
            chunks[l_idx].append(toks_split[:, :, :, li_pos, :].astype(np.float32))

    out: Dict[int, torch.Tensor] = {}
    for l_idx in layer_list:
        arr = np.concatenate(chunks[l_idx], axis=0)  # [B_total, h_p, w_p, D]
        out[l_idx] = torch.from_numpy(arr)
    return out, grid_size


@torch.no_grad()
def extract_train_kshot_dual(
    extractor: FeatureExtractor,
    all_train_paths: List[str],
    cat: str,
    k_shot: int,
    seed: int,
    image_res: int = 512,
    dplm_layers: Sequence[int] = DPLM_LAYERS_0INDEXED,
    lsad_layers: Sequence[int] = LOCAL_SUBSPACE_LAYERS_0INDEXED,
    aug_count: int = 30,
    batch_size: int = 8,
) -> Tuple[np.ndarray, Dict[int, torch.Tensor], float]:
    """
    Strictly aligned k-shot sampling + rotation augmentation (transistor disables aug),
    extracting BOTH:
      1. `train_dplm_np`: `[N, D]` layer-averaged features for DPLM-AD / SubspaceAD (`layers=13..19`)
      2. `train_lsad_dict`: `{l: FloatTensor[N, D]}` separate per-layer features for LocalSubspaceAD (`{15, 19, 23}`)
    in a single backbone pass so support images & random rotations are 100% identical.
    """
    _set_seed(seed)
    paths = list(all_train_paths)
    random.shuffle(paths)
    chosen = paths[:k_shot]

    use_aug = (cat not in NO_AUG_CATEGORIES) and (aug_count > 0)
    aug_tf = get_augmentation_transform(["rotate"], image_res) if use_aug else None

    ref_imgs: List[Image.Image] = []
    for p in chosen:
        pil = Image.open(p).convert("RGB")
        ref_imgs.append(pil)
        if aug_tf is not None:
            for _ in range(aug_count):
                ref_imgs.append(aug_tf(pil))

    union_layers = sorted(set(int(l) for l in dplm_layers) | set(int(l) for l in lsad_layers))
    t0 = time.perf_counter()
    layer_feats, _ = extract_multilayer_features(
        extractor, ref_imgs, res=image_res, layers=union_layers, batch_size=batch_size
    )
    extract_ms = (time.perf_counter() - t0) * 1000.0

    # DPLM-AD mean across dplm_layers -> [N, D]
    dplm_stack = torch.stack([layer_feats[int(l)] for l in dplm_layers], dim=0)  # [L_d, B, h, w, D]
    dplm_mean = dplm_stack.mean(dim=0)  # [B, h, w, D]
    d = dplm_mean.shape[-1]
    train_dplm_np = dplm_mean.reshape(-1, d).numpy().astype(np.float32)

    # LocalSubspaceAD separate per-layer -> {l: [N, D]}
    train_lsad_dict: Dict[int, torch.Tensor] = {
        int(l): layer_feats[int(l)].reshape(-1, d).contiguous() for l in lsad_layers
    }
    return train_dplm_np, train_lsad_dict, extract_ms


@torch.no_grad()
def load_or_extract_test_multilayer(
    extractor: Optional[FeatureExtractor],
    ds_name: str,
    ds_root: str,
    cat: str,
    image_res: int = 512,
    layers: Sequence[int] = LOCAL_SUBSPACE_LAYERS_0INDEXED,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Extract and disk-cache separate per-layer test features `{l: [N_test, h_p, w_p, D]}`
    for LocalSubspaceAD along with exact backbone latency (`backbone_ms` ms/img).
    """
    layer_list = [int(l) for l in layers]
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{ds_name}__{cat}.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            test_layers = {
                int(l): payload["test_layers"][int(l)].to(dtype=torch.float32)
                for l in layer_list
            }
            return {
                "test_layers": test_layers,
                "img_labels": payload["img_labels"],
                "gt_masks": payload["gt_masks"],
                "backbone_ms": float(payload["backbone_ms"]),
                "grid_size": tuple(payload["grid_size"]),
                "from_cache": True,
            }

    assert extractor is not None, f"Cache miss at {cache_path} and no extractor provided."
    handler = get_dataset_handler(ds_name, ds_root, cat)
    test_paths = handler.get_test_paths()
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

    # Warmup 1st image before measuring exact per-image backbone latency
    _ = extract_multilayer_features(
        extractor, test_pils[:1], res=image_res, layers=layer_list, batch_size=1
    )
    _sync_cuda(dev)
    t0 = time.perf_counter()
    test_layers, grid_size = extract_multilayer_features(
        extractor, test_pils, res=image_res, layers=layer_list, batch_size=batch_size
    )
    _sync_cuda(dev)
    backbone_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_pils), 1)

    if cache_path is not None:
        tmp_path = cache_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "test_layers": test_layers,
                "img_labels": img_labels,
                "gt_masks": gt_masks,
                "backbone_ms": backbone_ms,
                "grid_size": grid_size,
            },
            tmp_path,
        )
        tmp_path.replace(cache_path)

    return {
        "test_layers": test_layers,
        "img_labels": img_labels,
        "gt_masks": gt_masks,
        "backbone_ms": backbone_ms,
        "grid_size": grid_size,
        "from_cache": False,
    }


@torch.no_grad()
def fit_multilayer_debiasers(
    extractor: FeatureExtractor,
    resolution: int = 512,
    layers: Sequence[int] = LOCAL_SUBSPACE_LAYERS_0INDEXED,
    position_rank: int = 32,
    cache_dir: Optional[Union[str, Path]] = None,
    probe_seed: int = 0,
    batch_size: int = 4,
) -> Dict[int, OrthogonalPositionDebiaser]:
    """
    Fit independent offline low-frequency multi-probe orthogonal debiasers
    `{B_{perp,l} in R^{D x (D - s)}}` for each layer `l` using ONLY the 12 synthetic
    low-frequency probes (zero test/train data leakage).
    """
    debiasers: Dict[int, OrthogonalPositionDebiaser] = {}
    for l_idx in layers:
        deb = OrthogonalPositionDebiaser(
            position_rank=int(position_rank),
            cache_dir=cache_dir,
            probe_seed=int(probe_seed),
            batch_size=int(batch_size),
        ).fit(
            extractor,
            resolution=resolution,
            layers=[int(l_idx)],
            agg_method="mean",
        )
        debiasers[int(l_idx)] = deb
    return debiasers


@torch.no_grad()
def euclidean_kmeans_gpu(
    X: torch.Tensor,
    n_clusters: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    min_cluster_size: int = 2,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fast GPU Euclidean k-means++ with empty/tiny cluster protection (`n_k >= min_cluster_size`).

    Args:
        X: Reference patch embeddings `[N, D]` on target device (float32).
        n_clusters: Target cluster count `K_eff`.
        max_iter: Maximum Lloyd iterations.
        tol: Relative/absolute centroid movement tolerance.
        min_cluster_size: Minimum patches required per cluster (default 2 to avoid
            division by zero in sample covariance `(n_k - 1)`).
        seed: Random seed for reproducible k-means++ initialization.

    Returns:
        centroids: `[K_final, D]` float32 cluster centers.
        labels: `[N]` int64 cluster assignments in `[0, K_final - 1]`.
    """
    assert X.ndim == 2, f"Expected [N, D], got {tuple(X.shape)}"
    n_samples, dim = X.shape
    device = X.device
    x = X.to(dtype=torch.float32)

    k_init = max(1, min(int(n_clusters), n_samples // max(1, int(min_cluster_size))))
    if k_init == 1 or n_samples < 2 * min_cluster_size:
        centroid = x.mean(dim=0, keepdim=True)  # [1, D]
        labels = torch.zeros(n_samples, dtype=torch.long, device=device)
        return centroid, labels

    # Precompute squared norms ||x||^2: [N]
    x_norm2 = (x * x).sum(dim=-1)  # [N]

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # --- Euclidean k-means++ initialization ---
    centroids = torch.empty((k_init, dim), dtype=torch.float32, device=device)
    chosen = set()
    first_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
    chosen.add(first_idx)
    centroids[0] = x[first_idx]

    c0 = centroids[0]
    min_d2 = (x_norm2 + float((c0 * c0).sum().item()) - 2.0 * (x @ c0)).clamp_min(0.0)
    min_d2[first_idx] = 0.0

    for c in range(1, k_init):
        w_cpu = min_d2.detach().cpu().to(dtype=torch.float64)
        tot = float(w_cpu.sum().item())
        if tot <= 1e-12 or not np.isfinite(tot):
            cand = [i for i in range(n_samples) if i not in chosen]
            pick = int(torch.randint(0, len(cand), (1,), generator=gen).item())
            next_idx = cand[pick]
        else:
            probs = w_cpu / tot
            next_idx = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        chosen.add(next_idx)
        centroids[c] = x[next_idx]

        cc = centroids[c]
        d2_new = (x_norm2 + float((cc * cc).sum().item()) - 2.0 * (x @ cc)).clamp_min(0.0)
        min_d2 = torch.minimum(min_d2, d2_new)
        min_d2[next_idx] = 0.0

    def _assign(cent: torch.Tensor) -> torch.Tensor:
        # dist^2(x, c) = ||x||^2 + ||c||^2 - 2 x @ c^T -> argmin over c is argmin(||c||^2 - 2 x @ c^T)
        c_norm2 = (cent * cent).sum(dim=-1)  # [K]
        scores = c_norm2.unsqueeze(0) - 2.0 * (x @ cent.T)  # [N, K]
        return scores.argmin(dim=-1)

    labels = _assign(centroids)

    # --- Vectorized Lloyd iterations ---
    for _ in range(max_iter):
        prev_centroids = centroids.clone()
        counts = torch.bincount(labels, minlength=k_init)

        # Recover empty/tiny clusters by splitting the largest cluster at its farthest point
        did_split = False
        if bool((counts < min_cluster_size).any().item()):
            for c in range(k_init):
                if int(counts[c].item()) < min_cluster_size:
                    largest_idx = int(counts.argmax().item())
                    if int(counts[largest_idx].item()) < 2 * min_cluster_size:
                        break
                    mem_idx = torch.nonzero(labels == largest_idx, as_tuple=False).squeeze(-1)
                    mem = x[mem_idx]
                    diff = mem - centroids[largest_idx].unsqueeze(0)
                    far_pos = int((diff * diff).sum(dim=-1).argmax().item())
                    centroids[c] = mem[far_pos]
                    labels = _assign(centroids)
                    counts = torch.bincount(labels, minlength=k_init)
                    did_split = True

        # Vectorized centroid accumulation via index_add_
        sums = torch.zeros((k_init, dim), dtype=torch.float32, device=device)
        sums.index_add_(0, labels, x)
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty].unsqueeze(-1).to(torch.float32)

        labels = _assign(centroids)
        if not did_split:
            shift = float(((centroids - prev_centroids).pow(2).sum(dim=-1).sqrt()).max().item())
            if shift < tol:
                break

    # Final safety guard: merge any persistently tiny cluster (< min_cluster_size)
    counts = torch.bincount(labels, minlength=k_init)
    if bool((counts < min_cluster_size).any().item()):
        valid_mask = counts >= min_cluster_size
        if not bool(valid_mask.any().item()):
            return x.mean(dim=0, keepdim=True), torch.zeros(n_samples, dtype=torch.long, device=device)
        centroids = centroids[valid_mask].contiguous()
        # Refine valid centroids briefly
        for _ in range(10):
            prev_c = centroids.clone()
            labels = _assign(centroids)
            k_cur = centroids.shape[0]
            counts = torch.bincount(labels, minlength=k_cur)
            sums = torch.zeros((k_cur, dim), dtype=torch.float32, device=device)
            sums.index_add_(0, labels, x)
            nz = counts > 0
            centroids[nz] = sums[nz] / counts[nz].unsqueeze(-1).to(torch.float32)
            shift = float(((centroids - prev_c).pow(2).sum(dim=-1).sqrt()).max().item())
            if shift < tol:
                break
        labels = _assign(centroids)
        # Drop any cluster that became < min_cluster_size after reassignment
        counts = torch.bincount(labels, minlength=centroids.shape[0])
        if bool((counts < min_cluster_size).any().item()):
            keep = counts >= min_cluster_size
            if bool(keep.any().item()):
                centroids = centroids[keep].contiguous()
                labels = _assign(centroids)

    return centroids, labels


class LocalSubspaceAD:
    """
    LocalSubspaceAD (DINOv3 multi-layer variant, arXiv:2611.32424v1).

    Mathematical pipeline:
      1. Optional per-layer offline orthogonal debiasing:
           X_hat^(l) = X^(l) @ B_{perp,l},   shape [N, D] -> [N, D - s]
      2. Shared Euclidean k-means on reference layer l_ref = 19 (1-indexed 20):
           K_eff = min(K, N // 20),  c_i in {0, ..., K_eff - 1}
      3. Per-layer, per-cluster sample PCA (Eq. 4):
           For each l in {15, 19, 23}, k in {0, ..., K_eff - 1}:
             X_{l,k}^c = X_{l,k} - mu_{l,k} in R^{n_k x D_l}
             When n_k < D_l: thin SVD -> lam_j = s_j^2 / (n_k - 1)
             When n_k >= D_l: sample covariance eigendecomposition
             Retain minimal r_{l,k} with cumulative variance >= tau (default 0.99)
             Store orthonormal basis B_{l,k} in R^{D_l x r_{l,k}} and mean mu_{l,k} in R^{D_l}
      4. Per-layer pooled noise variance (Eq. 5):
           R_{l,k} = min(n_k - 1, D_l)
           sigma_l^2 = sum_k (n_k * sum_{j > r_{l,k}} lam_{l,k,j})
                       / sum_k (n_k * max(R_{l,k} - r_{l,k}, 1))  + eps
      5. Multi-subspace residual scoring (Eq. 7 & Eq. 8):
           d_{l,k}(x_p^(l)) = clamp_min(||x_p^(l) - mu_{l,k}||_2^2
                                        - ||B_{l,k}^T (x_p^(l) - mu_{l,k})||_2^2, 0.0)
           s(x_p) = min_k sum_{l in {15, 19, 23}} d_{l,k}(x_p^(l)) / sigma_l^2
      6. Post-processing (Sec. 3.5) or optional DPLM-AD graph diffusion:
           - Full-FOV pixel map for P-AUROC / P-AUPR / PRO.
           - Image score: Top-1% pixel mean, with `crop_border_2=True` (excluding 2
             outermost patch rows & cols) and/or `crop_border_2=False` (full FOV).
    """

    def __init__(
        self,
        n_clusters: int = 128,
        tau: float = 0.99,
        layers: Sequence[int] = LOCAL_SUBSPACE_LAYERS_0INDEXED,
        ref_layer: int = LOCAL_SUBSPACE_REF_LAYER_0INDEXED,
        crop_border_2: bool = True,
        debiasers: Optional[Dict[int, OrthogonalPositionDebiaser]] = None,
        diffuser: Optional[EdgePreservingGraphDiffusion] = None,
        diffuse_guide: str = "layer20",
        chunk_size: int = 16,
        eps: float = 1e-12,
        seed: int = 0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.n_clusters = int(n_clusters)
        self.tau = float(tau)
        self.layers = tuple(int(l) for l in layers)
        self.ref_layer = int(ref_layer)
        assert self.ref_layer in self.layers, (
            f"ref_layer={self.ref_layer} must be in layers={self.layers}"
        )
        self.crop_border_2 = bool(crop_border_2)
        self.debiasers = debiasers
        self.diffuser = diffuser
        self.diffuse_guide = str(diffuse_guide)
        self.chunk_size = max(1, int(chunk_size))
        self.eps = float(eps)
        self.seed = int(seed)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Fitted attributes
        self.k_eff_: int = 0
        self.layer_dims_: Dict[int, int] = {}
        self.centroids_ref_: Optional[torch.Tensor] = None  # [K_eff, D_ref]
        self.labels_ref_: Optional[torch.Tensor] = None     # [N]
        self.cluster_counts_: Optional[torch.Tensor] = None # [K_eff]
        self.sigma2_: Dict[int, float] = {}                 # {l: sigma_l^2}
        self.means_: Dict[int, torch.Tensor] = {}           # {l: [K_eff, D_l]}
        self.bases_: Dict[int, List[torch.Tensor]] = {}     # {l: [B_{l,0}..B_{l,K-1}]}
        self.ranks_: Dict[int, List[int]] = {}              # {l: [r_{l,0}..r_{l,K-1}]}
        # Chunked padded tensors for fast cuBLAS scoring: {l: List[(mu_c, B_c)]}
        self._scored_chunks: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
        self.is_fitted_: bool = False

    def _project_layer(self, l_idx: int, x: torch.Tensor) -> torch.Tensor:
        """Apply optional offline orthogonal debiasing B_{perp,l} to `[..., D]` -> `[..., D_l]`."""
        x_dev = x.to(device=self.device, dtype=torch.float32)
        if self.debiasers is None or l_idx not in self.debiasers:
            return x_dev
        deb = self.debiasers[l_idx]
        if deb.position_rank == 0:
            return x_dev
        x_deb, _ = deb.transform(x_dev)
        return x_deb

    @torch.no_grad()
    def fit(
        self,
        X_ref_layers: Dict[int, torch.Tensor],
        external_labels: Optional[torch.Tensor] = None,
    ) -> "LocalSubspaceAD":
        """
        Fit shared Layer-20 k-means (or use `external_labels` for decoupled clustering/PCA
        studies), per-layer per-cluster PCA (Eq. 4), and per-layer pooled noise variance
        sigma_l^2 (Eq. 5).

        Args:
            X_ref_layers: Dict mapping each 0-indexed layer `l in self.layers` to
                a tensor of shape `[N, D]` (all augmented normal reference patches).
            external_labels: Optional `[N]` int64 cluster assignments in `{0, ..., K_eff - 1}`
                with every cluster having `>= 2` samples. When provided, skips internal
                Layer-20 k-means and fits per-layer PCA strictly on these external partitions.
        """
        for l_idx in self.layers:
            if l_idx not in X_ref_layers:
                raise KeyError(f"Missing layer {l_idx} in X_ref_layers.")

        # 1. Project reference patches per layer (if debiasing is active)
        proj_layers: Dict[int, torch.Tensor] = {}
        n_samples: Optional[int] = None
        for l_idx in self.layers:
            x_l = X_ref_layers[l_idx]
            if x_l.ndim != 2:
                x_l = x_l.reshape(-1, x_l.shape[-1])
            x_proj = self._project_layer(l_idx, x_l)  # [N, D_l]
            if n_samples is None:
                n_samples = int(x_proj.shape[0])
            else:
                assert int(x_proj.shape[0]) == n_samples, (
                    f"Patch count mismatch across layers: {x_proj.shape[0]} vs {n_samples}"
                )
            proj_layers[l_idx] = x_proj
            self.layer_dims_[l_idx] = int(x_proj.shape[1])

        assert n_samples is not None and n_samples >= 2, (
            f"Need at least 2 reference patches, got {n_samples}"
        )

        # 2. Shared Euclidean k-means on reference layer l_ref = 19 (Layer 20), or external labels
        if external_labels is not None:
            labels = external_labels.to(device=self.device, dtype=torch.long).reshape(-1)
            assert int(labels.shape[0]) == n_samples
            uniq = torch.unique(labels, sorted=True)
            # Re-index contiguously if needed
            if int(uniq.numel()) != int(uniq[-1].item()) + 1 or int(uniq[0].item()) != 0:
                remap = torch.zeros(int(uniq[-1].item()) + 1, dtype=torch.long, device=self.device)
                remap[uniq] = torch.arange(uniq.numel(), dtype=torch.long, device=self.device)
                labels = remap[labels]
            k_eff = int(labels.max().item()) + 1
            ref_x = proj_layers[self.ref_layer]
            centroids_ref = torch.zeros((k_eff, ref_x.shape[1]), dtype=torch.float32, device=self.device)
            counts_ext = torch.bincount(labels, minlength=k_eff)
            centroids_ref.index_add_(0, labels, ref_x)
            centroids_ref = centroids_ref / counts_ext.clamp_min(1).unsqueeze(-1).to(torch.float32)
        else:
            # Official cap: K_eff = min(K, floor(N / 20))
            k_cap = max(1, min(self.n_clusters, n_samples // 20))
            centroids_ref, labels = euclidean_kmeans_gpu(
                proj_layers[self.ref_layer],
                n_clusters=k_cap,
                max_iter=100,
                tol=1e-4,
                min_cluster_size=2,
                seed=self.seed,
            )
            k_eff = int(centroids_ref.shape[0])
        self.k_eff_ = k_eff
        self.centroids_ref_ = centroids_ref  # [K_eff, D_ref]
        self.labels_ref_ = labels            # [N]
        self.cluster_counts_ = torch.bincount(labels, minlength=k_eff)

        # Pre-gather index lists per cluster once (shared across all layers!)
        cluster_indices: List[torch.Tensor] = [
            torch.nonzero(labels == k, as_tuple=False).squeeze(-1)
            for k in range(k_eff)
        ]

        # 3. Per-layer, per-cluster sample PCA (Eq. 4) & pooled noise variance (Eq. 5)
        self.sigma2_.clear()
        self.means_.clear()
        self.bases_.clear()
        self.ranks_.clear()
        self._scored_chunks.clear()

        for l_idx in self.layers:
            x_all = proj_layers[l_idx]  # [N, D_l]
            d_l = self.layer_dims_[l_idx]
            means_l = torch.empty((k_eff, d_l), dtype=torch.float32, device=self.device)
            bases_l: List[torch.Tensor] = []
            ranks_l: List[int] = []

            num_sigma = 0.0
            den_sigma = 0.0

            for k in range(k_eff):
                idx_k = cluster_indices[k]
                x_k = x_all[idx_k]  # [n_k, D_l]
                n_k = int(x_k.shape[0])
                assert n_k >= 2, f"Cluster {k} has only {n_k} samples (< 2)."

                mu_k = x_k.mean(dim=0)  # [D_l]
                means_l[k] = mu_k
                x_c = x_k - mu_k.unsqueeze(0)  # [n_k, D_l]
                r_max_k = min(n_k - 1, d_l)    # R_{l,k} = min(n_k - 1, D_l)

                if n_k < d_l:
                    # Fast thin SVD path: avoids D_l x D_l eigendecomposition
                    # X_c = U diag(S) Vh -> non-zero eigenvalues lambda_j = S_j^2 / (n_k - 1)
                    _, s_vals, vh = torch.linalg.svd(x_c, full_matrices=False)
                    lam = (s_vals.to(torch.float64).pow(2)) / float(n_k - 1)
                    v_mat = vh.T  # [D_l, n_k]
                else:
                    # Sample covariance path when n_k >= D_l
                    cov = (x_c.T @ x_c).to(torch.float64) / float(n_k - 1)
                    cov = 0.5 * (cov + cov.T)
                    evals, evecs = torch.linalg.eigh(cov)
                    lam = evals.flip(0).clamp_min(0.0)
                    v_mat = evecs.flip(1).to(torch.float32)

                # Maximal rank R_{l,k} eigenvalues
                lam_eff = lam[:r_max_k].clamp_min(0.0)
                total_var = float(lam_eff.sum().item())

                if total_var <= self.eps or r_max_k <= 0:
                    r_k = 0
                    b_k = torch.empty((d_l, 0), dtype=torch.float32, device=self.device)
                    tail_sum = 0.0
                else:
                    cum_ratio = torch.cumsum(lam_eff, dim=0) / total_var
                    # Smallest r in {1..R_{l,k}} with cum_ratio[r-1] >= tau
                    hits = torch.nonzero(cum_ratio >= self.tau, as_tuple=False)
                    if hits.numel() > 0:
                        r_k = int(hits[0].item()) + 1
                    else:
                        r_k = r_max_k
                    r_k = max(1, min(r_k, r_max_k))
                    b_k = v_mat[:, :r_k].contiguous().to(dtype=torch.float32)  # [D_l, r_k]
                    tail_sum = float(lam_eff[r_k:].sum().item()) if r_k < r_max_k else 0.0

                bases_l.append(b_k)
                ranks_l.append(r_k)

                num_sigma += float(n_k) * tail_sum
                den_sigma += float(n_k) * float(max(r_max_k - r_k, 1))

            sigma2_l = (num_sigma / max(den_sigma, 1.0)) + self.eps
            self.sigma2_[l_idx] = float(sigma2_l)
            self.means_[l_idx] = means_l
            self.bases_[l_idx] = bases_l
            self.ranks_[l_idx] = ranks_l

            # Pre-pack chunked padded bases for fast cuBLAS batched scoring
            chunks_l: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for st in range(0, k_eff, self.chunk_size):
                ed = min(st + self.chunk_size, k_eff)
                c_len = ed - st
                mu_chunk = means_l[st:ed]  # [C, D_l]
                max_r = max(ranks_l[st:ed]) if c_len > 0 else 0
                b_chunk = torch.zeros(
                    (c_len, d_l, max(max_r, 1)), dtype=torch.float32, device=self.device
                )
                for offset in range(c_len):
                    r_cur = ranks_l[st + offset]
                    if r_cur > 0:
                        b_chunk[offset, :, :r_cur] = bases_l[st + offset]
                chunks_l.append((mu_chunk, b_chunk))
            self._scored_chunks[l_idx] = chunks_l

        self.is_fitted_ = True
        return self

    @torch.no_grad()
    def assign_clusters(self, X_ref_test: torch.Tensor) -> np.ndarray:
        """
        Assign test patches to their nearest Layer-20 Euclidean k-means centroid.
        Used for spatial-entanglement / pose-counterfactual cluster consistency audits.

        Args:
            X_ref_test: `[..., D]` raw test patch features from `self.ref_layer`.
        Returns:
            cluster_ids: `np.ndarray[...]` int64 in `{0, ..., K_eff - 1}`.
        """
        assert self.is_fitted_ and self.centroids_ref_ is not None
        lead = X_ref_test.shape[:-1]
        x_proj = self._project_layer(self.ref_layer, X_ref_test.reshape(-1, X_ref_test.shape[-1]))
        c_norm2 = (self.centroids_ref_ * self.centroids_ref_).sum(dim=-1)  # [K_eff]
        dist_proxy = c_norm2.unsqueeze(0) - 2.0 * (x_proj @ self.centroids_ref_.T)  # [P, K_eff]
        cid = dist_proxy.argmin(dim=-1).reshape(lead).cpu().numpy()
        return cid

    @torch.no_grad()
    def score_patches(
        self,
        X_test_layers: Dict[int, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute patch-level anomaly map `s(x_p) = min_k sum_l d_{l,k}(x_p^(l)) / sigma_l^2`
        (Eq. 7 & Eq. 8) using chunked batched GEMMs to avoid OOM at K=128.

        Args:
            X_test_layers: `{l: Tensor[h_p, w_p, D] or Tensor[P, D]}`.
        Returns:
            patch_scores: FloatTensor of shape `[h_p, w_p]` (or `[P]`) on `self.device`.
        """
        assert self.is_fitted_, "Call fit() before score_patches()."
        first_t = X_test_layers[self.ref_layer]
        lead_shape = first_t.shape[:-1]
        n_patches = int(np.prod(lead_shape))

        # Accumulate sum_l d_{l,k} / sigma_l^2 over K_eff clusters: [P, K_eff]
        total_norm_res = torch.zeros(
            (n_patches, self.k_eff_), dtype=torch.float32, device=self.device
        )

        for l_idx in self.layers:
            x_raw = X_test_layers[l_idx].reshape(n_patches, -1)
            x_l = self._project_layer(l_idx, x_raw)  # [P, D_l]
            inv_sig2 = 1.0 / float(self.sigma2_[l_idx])

            col_offset = 0
            for mu_chunk, b_chunk in self._scored_chunks[l_idx]:
                # mu_chunk: [C, D_l], b_chunk: [C, D_l, R_max]
                c_len = mu_chunk.shape[0]
                # diff: [C, P, D_l] (small: e.g., 16 * 1024 * 1024 * 4B = 64 MB)
                diff = x_l.unsqueeze(0) - mu_chunk.unsqueeze(1)
                norm_sq = (diff * diff).sum(dim=-1)  # [C, P]
                # Batched GEMM: [C, P, D_l] @ [C, D_l, R_max] -> [C, P, R_max]
                proj = torch.bmm(diff, b_chunk)
                proj_sq = (proj * proj).sum(dim=-1)  # [C, P]
                # Eq. 8 residual clamped >= 0
                d_lk = (norm_sq - proj_sq).clamp_min(0.0).T  # [P, C]
                total_norm_res[:, col_offset : col_offset + c_len].add_(d_lk, alpha=inv_sig2)
                col_offset += c_len

        patch_scores = total_norm_res.min(dim=-1).values  # [P]
        return patch_scores.reshape(lead_shape)

    @torch.no_grad()
    def post_process_image(
        self,
        patch_scores: torch.Tensor,
        image_res: int = 512,
        X_test_layers_raw: Optional[Dict[int, torch.Tensor]] = None,
        crop_border_2: Optional[bool] = None,
    ) -> Tuple[np.ndarray, float, float]:
        """
        Post-process `[h_p, w_p]` patch score map into:
          - `pixel_map`: Full-FOV `[image_res, image_res]` float32 map (for P-AUROC / P-AUPR / PRO).
          - `img_score_selected`: Image-level Top-1% score using `crop_border_2` (or `self.crop_border_2`).
          - `img_score_nocrop`: Image-level Top-1% score strictly without border cropping.
        """
        use_crop = self.crop_border_2 if crop_border_2 is None else bool(crop_border_2)
        h_p, w_p = int(patch_scores.shape[0]), int(patch_scores.shape[1])

        if self.diffuser is not None and X_test_layers_raw is not None:
            # Dual-space raw-feature-guided edge-preserving graph diffusion
            if self.diffuse_guide == "mean":
                guide = torch.stack(
                    [X_test_layers_raw[l].to(self.device, dtype=torch.float32) for l in self.layers],
                    dim=0,
                ).mean(dim=0)
            else:
                guide = X_test_layers_raw[self.ref_layer].to(self.device, dtype=torch.float32)

            s_diff = self.diffuser.diffuse(guide, patch_scores)  # [h_p, w_p]
            pixel_map = (
                upsample_anomaly_map(s_diff, target_size=(image_res, image_res))
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            img_score_nocrop = float(tvar_image_score(pixel_map, rho=1.0))
            if use_crop and h_p > 4 and w_p > 4:
                s_crop = s_diff[2:-2, 2:-2]
                crop_h = int(round(image_res * (h_p - 4) / h_p))
                crop_w = int(round(image_res * (w_p - 4) / w_p))
                map_crop = (
                    upsample_anomaly_map(s_crop, target_size=(crop_h, crop_w))
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
                img_score_selected = float(tvar_image_score(map_crop, rho=1.0))
            else:
                img_score_selected = img_score_nocrop
            return pixel_map, img_score_selected, img_score_nocrop

        # Official LocalSubspaceAD Sec. 3.5 post-processing:
        # bilinear upsample + 3x3 Gaussian blur (sigma=4) + Top-1% pixel mean
        ps_np = patch_scores.detach().cpu().numpy().astype(np.float32)
        pixel_map = post_process_map(ps_np, image_res, blur=True)
        img_score_nocrop = float(tvar_image_score(pixel_map, rho=1.0))

        if use_crop and h_p > 4 and w_p > 4:
            # Exclude outermost 2 rows and 2 columns of patch embeddings (Sec. 3.5 DINOv3)
            ps_crop = ps_np[2:-2, 2:-2]
            crop_h = int(round(image_res * (h_p - 4) / h_p))
            crop_w = int(round(image_res * (w_p - 4) / w_p))
            map_crop = post_process_map(ps_crop, (crop_h, crop_w), blur=True)
            img_score_selected = float(tvar_image_score(map_crop, rho=1.0))
        else:
            img_score_selected = img_score_nocrop

        return pixel_map, img_score_selected, img_score_nocrop

    @torch.no_grad()
    def score_dataset(
        self,
        test_layers: Dict[int, torch.Tensor],
        image_res: int = 512,
        crop_border_2: Optional[bool] = None,
        warmup: bool = True,
    ) -> Tuple[List[np.ndarray], List[float], List[float], float]:
        """
        Score all test images and measure exact CUDA-synchronized per-image scoring latency.

        Args:
            test_layers: `{l: FloatTensor[N_test, h_p, w_p, D]}`.
        Returns:
            `(pixel_maps, img_scores_selected, img_scores_nocrop, scoring_ms_per_img)`.
        """
        n_test = int(test_layers[self.ref_layer].shape[0])
        if warmup and n_test > 0:
            x0 = {l: test_layers[l][0] for l in self.layers}
            _ = self.score_patches(x0)
            _sync_cuda(self.device)

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        maps: List[np.ndarray] = []
        scores_sel: List[float] = []
        scores_nc: List[float] = []

        for i in range(n_test):
            xi = {l: test_layers[l][i] for l in self.layers}
            pm = self.score_patches(xi)
            amap, sc_sel, sc_nc = self.post_process_image(
                pm, image_res=image_res, X_test_layers_raw=xi, crop_border_2=crop_border_2
            )
            maps.append(amap)
            scores_sel.append(sc_sel)
            scores_nc.append(sc_nc)

        _sync_cuda(self.device)
        scoring_ms = ((time.perf_counter() - t0) * 1000.0) / max(n_test, 1)
        return maps, scores_sel, scores_nc, scoring_ms

    def num_stored_params(self) -> int:
        """Exact scalar parameter count of stored `{B_{l,k}}`, `{mu_{l,k}}`, and `{sigma_l^2}`."""
        if not self.is_fitted_:
            return 0
        total = 0
        for l_idx in self.layers:
            d_l = self.layer_dims_[l_idx]
            # mu_{l,k}: K_eff * D_l
            total += self.k_eff_ * d_l
            # B_{l,k}: sum_k (D_l * r_{l,k})
            total += sum(d_l * r_k for r_k in self.ranks_[l_idx])
            # sigma_l^2: 1 scalar
            total += 1
        return total

    def memory_footprint_mb(self, precision: str = "fp32") -> float:
        """
        Exact memory footprint (MB) of stored inference parameters `{B_{l,k}, mu_{l,k}, sigma_l^2}`
        excluding any chunk zero-padding overhead.
        """
        bpe = 4 if precision.lower() == "fp32" else 2
        return float(self.num_stored_params() * bpe) / (1024.0 * 1024.0)

    def summary_stats(self) -> Dict[str, Any]:
        """Diagnostic summary of cluster counts, retained ranks, sigma_l^2, and memory."""
        if not self.is_fitted_:
            return {}
        return {
            "k_eff": self.k_eff_,
            "min_cluster_n": int(self.cluster_counts_.min().item()),
            "median_cluster_n": float(self.cluster_counts_.float().median().item()),
            "max_cluster_n": int(self.cluster_counts_.max().item()),
            "median_ranks": {l: float(np.median(self.ranks_[l])) for l in self.layers},
            "mean_ranks": {l: float(np.mean(self.ranks_[l])) for l in self.layers},
            "sigma2": dict(self.sigma2_),
            "mem_fp32_mb": self.memory_footprint_mb("fp32"),
            "mem_fp16_mb": self.memory_footprint_mb("fp16"),
        }
