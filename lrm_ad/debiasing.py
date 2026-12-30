"""
Offline low-frequency probe generation and full-rank orthogonal position debiasing
(dual-space decoupling) for LRM-AD.
"""

import hashlib
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
NUM_PROBES: int = 12


def _normalize_resolution(res: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(res, int):
        h, w = res, res
    elif isinstance(res, (tuple, list)) and len(res) == 2:
        h, w = int(res[0]), int(res[1])
    else:
        raise ValueError(f"Expected int or (H, W) tuple for resolution, got: {res!r}")
    if h <= 0 or w <= 0:
        raise ValueError(f"Resolution must be positive, got: {(h, w)}")
    return h, w


def _separable_gaussian_blur(
    img_2d: torch.Tensor, sigma: float
) -> torch.Tensor:
    """Apply large-kernel separable 2D Gaussian blur to a [1, 1, H, W] tensor."""
    _, _, h, w = img_2d.shape
    radius = max(1, int(round(3.0 * sigma)))
    # Ensure reflect padding stays strictly smaller than spatial dimensions;
    # fall back to replicate padding for very small synthetic test resolutions.
    pad_mode = "reflect" if radius < min(h, w) else "replicate"

    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=img_2d.device)
    kernel_1d = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    kernel_x = kernel_1d.view(1, 1, 1, -1)
    kernel_y = kernel_1d.view(1, 1, -1, 1)

    x = F.pad(img_2d, (radius, radius, 0, 0), mode=pad_mode)
    x = F.conv2d(x, kernel_x)
    x = F.pad(x, (0, 0, radius, radius), mode=pad_mode)
    x = F.conv2d(x, kernel_y)
    return x


def generate_probe_images(
    resolution: Union[int, Tuple[int, int]],
    seed: int = 42,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
    normalize: bool = True,
    return_pil: bool = False,
) -> Union[torch.Tensor, List[Image.Image]]:
    """
    Generate N_pr = 12 semantic-free low-frequency probe images.

    Probe composition (12 images total, each grayscale replicated to 3 RGB channels):
      - 3 solid gray images (low=0.2, mid=0.5, high=0.8)
      - 4 linear grayscale gradients (horizontal, vertical, main diagonal, anti-diagonal)
      - 2 radial gradients (center-bright, edge-bright)
      - 3 low-amplitude Gaussian-smoothed noise images (white noise + large-kernel Gaussian blur)

    Args:
        resolution: Target image size as int or `(H, W)`.
        seed: Fixed random seed for deterministic noise probes.
        mean: Per-channel normalization mean (default ImageNet mean).
        std: Per-channel normalization std (default ImageNet std).
        normalize: If True (and `return_pil=False`), normalize probes via `(x - mean) / std`
            to match the exact preprocessing distribution of normal images.
        return_pil: If True, return a list of 12 RGB `PIL.Image` objects in [0, 255].

    Returns:
        `torch.Tensor` of shape `[12, 3, H, W]` (`float32`), or `List[PIL.Image.Image]`
        of length 12 when `return_pil=True`.
    """
    h, w = _normalize_resolution(resolution)
    gray_probes: List[torch.Tensor] = []

    # 1. 3 solid gray images (low / mid / high)
    for level in (0.2, 0.5, 0.8):
        gray_probes.append(torch.full((h, w), fill_value=level, dtype=torch.float32))

    # Normalized coordinate grids
    u = torch.linspace(0.0, 1.0, steps=w, dtype=torch.float32).view(1, w).expand(h, w)
    v = torch.linspace(0.0, 1.0, steps=h, dtype=torch.float32).view(h, 1).expand(h, w)

    # 2. 4 linear grayscale gradients: horizontal, vertical, main diag, anti-diag
    gray_probes.append(u.clone())
    gray_probes.append(v.clone())
    gray_probes.append(0.5 * (u + v))
    gray_probes.append(0.5 * ((1.0 - u) + v))

    # 3. 2 radial gradients: center-bright & edge-bright
    xx = torch.linspace(-1.0, 1.0, steps=w, dtype=torch.float32).view(1, w).expand(h, w)
    yy = torch.linspace(-1.0, 1.0, steps=h, dtype=torch.float32).view(h, 1).expand(h, w)
    radius_norm = torch.sqrt(xx * xx + yy * yy) / math.sqrt(2.0)
    radius_norm = radius_norm.clamp(0.0, 1.0)
    gray_probes.append(1.0 - radius_norm)  # center-bright
    gray_probes.append(radius_norm)        # edge-bright

    # 4. 3 low-amplitude Gaussian-smoothed noise images
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    sigma = max(12.0, min(h, w) / 16.0)
    low_amp_std = 0.06

    for _ in range(3):
        white = torch.randn((1, 1, h, w), generator=gen, dtype=torch.float32)
        smooth = _separable_gaussian_blur(white, sigma=sigma).squeeze(0).squeeze(0)
        smooth = smooth - smooth.mean()
        denom = smooth.std().clamp_min(1e-6)
        smooth = (0.5 + low_amp_std * (smooth / denom)).clamp(0.0, 1.0)
        gray_probes.append(smooth)

    assert len(gray_probes) == NUM_PROBES

    # Stack to [12, 3, H, W] in [0, 1]
    probes_rgb = torch.stack(gray_probes, dim=0).unsqueeze(1).repeat(1, 3, 1, 1)

    if return_pil:
        pil_list: List[Image.Image] = []
        arr_u8 = (probes_rgb.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(
            np.uint8
        )
        for i in range(NUM_PROBES):
            pil_list.append(Image.fromarray(arr_u8[i], mode="RGB"))
        return pil_list

    if normalize:
        mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
        probes_rgb = (probes_rgb - mean_t) / std_t

    return probes_rgb


class OrthogonalPositionDebiaser:
    """
    Full-rank orthogonal complement position debiaser (dual-space decoupling).

    Given probe patch features `F_probe: [N_pr * P, D]` extracted from the exact same
    backbone, resolution, and intermediate layers as the main task:
      1. Center across samples: `F_centered = F_probe - mean(F_probe, dim=0)`.
      2. Compute float64 SVD: `_, S, Vh = svd(F_centered, full_matrices=False)`, `V = Vh.T`.
      3. Partition right singular vectors by position rank `s`:
         - Position subspace basis: `B = V[:, :s]` (`[D, s]`)
         - Full-rank orthogonal complement basis: `B_perp = V[:, s:]` (`[D, D - s]`)
         When `s == 0`, degenerates strictly to the identity (`B_perp = I_D`, `B = [D, 0]`).
      4. `transform(F_raw)` returns `(F_debiased, F_raw)` where `F_debiased = F_raw @ B_perp`.
    """

    def __init__(
        self,
        position_rank: int = 0,
        cache_dir: Optional[Union[str, Path]] = None,
        probe_seed: int = 42,
        batch_size: int = 4,
    ):
        if position_rank < 0:
            raise ValueError(f"position_rank `s` must be >= 0, got {position_rank}")
        self.position_rank: int = int(position_rank)
        self.cache_dir: Optional[Path] = Path(cache_dir) if cache_dir is not None else None
        self.probe_seed: int = int(probe_seed)
        self.batch_size: int = max(1, int(batch_size))

        self.B: Optional[torch.Tensor] = None
        self.B_perp: Optional[torch.Tensor] = None
        self.singular_values: Optional[torch.Tensor] = None
        self.probe_mean: Optional[torch.Tensor] = None
        self.feature_dim: Optional[int] = None
        self.debiased_dim: Optional[int] = None
        self.metadata: Dict[str, Any] = {}

        # Per-device cache of B_perp (float64) to avoid repeated H2D copies
        self._device_b_perp_cache: Dict[torch.device, torch.Tensor] = {}

    @property
    def s(self) -> int:
        return self.position_rank

    @property
    def is_fitted(self) -> bool:
        return self.B_perp is not None and self.B is not None

    @staticmethod
    def build_cache_key(
        backbone: str,
        resolution: Union[int, Tuple[int, int]],
        layers: Sequence[int],
        position_rank: int,
        agg_method: str = "mean",
        probe_seed: int = 42,
    ) -> str:
        h, w = _normalize_resolution(resolution)
        payload = {
            "backbone": str(backbone),
            "resolution": [h, w],
            "layers": [int(x) for x in layers],
            "s": int(position_rank),
            "agg_method": str(agg_method),
            "probe_seed": int(probe_seed),
            "n_probes": NUM_PROBES,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        safe_backbone = (
            str(backbone).replace("/", "_").replace(":", "_").replace(" ", "_")
        )
        # Keep filename concise and filesystem-safe
        safe_backbone = safe_backbone[-48:]
        return f"debias_{safe_backbone}_r{h}x{w}_s{int(position_rank)}_{digest}.pt"

    def get_cache_path(
        self,
        backbone: str,
        resolution: Union[int, Tuple[int, int]],
        layers: Sequence[int],
        position_rank: Optional[int] = None,
        agg_method: str = "mean",
    ) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        s_val = self.position_rank if position_rank is None else int(position_rank)
        fname = self.build_cache_key(
            backbone=backbone,
            resolution=resolution,
            layers=layers,
            position_rank=s_val,
            agg_method=agg_method,
            probe_seed=self.probe_seed,
        )
        return self.cache_dir / fname

    def fit_from_features(
        self,
        F_probe: Union[torch.Tensor, np.ndarray],
        position_rank: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "OrthogonalPositionDebiaser":
        """
        Estimate `B` and `B_perp` directly from extracted probe features `F_probe`.

        Args:
            F_probe: Probe patch features of shape `[N, D]` (or `[N_pr, P, D]` /
                `[N_pr, h_p, w_p, D]`, which are flattened to `[N_pr * P, D]`).
            position_rank: Optional override for truncation rank `s`.
            metadata: Optional metadata dictionary stored alongside the basis.
        """
        if position_rank is not None:
            if position_rank < 0:
                raise ValueError(f"position_rank `s` must be >= 0, got {position_rank}")
            self.position_rank = int(position_rank)

        if isinstance(F_probe, np.ndarray):
            f_tensor = torch.from_numpy(F_probe)
        elif isinstance(F_probe, torch.Tensor):
            f_tensor = F_probe
        else:
            raise TypeError(f"F_probe must be Tensor or ndarray, got {type(F_probe)}")

        if f_tensor.ndim < 2:
            raise ValueError(
                f"F_probe must have at least 2 dimensions [N, D], got {tuple(f_tensor.shape)}"
            )

        D = int(f_tensor.shape[-1])
        f_2d = f_tensor.reshape(-1, D).to(dtype=torch.float64)
        N = int(f_2d.shape[0])

        if not torch.isfinite(f_2d).all():
            raise ValueError("F_probe contains NaN or Inf values.")

        s = self.position_rank
        if s >= D:
            raise ValueError(
                f"position_rank s={s} must be strictly smaller than feature_dim D={D}."
            )

        self._device_b_perp_cache.clear()
        self.feature_dim = D
        self.debiased_dim = D - s
        self.probe_mean = f_2d.mean(dim=0).detach().cpu()

        if s == 0:
            self.B = torch.empty((D, 0), dtype=torch.float64)
            self.B_perp = torch.eye(D, dtype=torch.float64)
            self.singular_values = None
        else:
            f_centered = f_2d - f_2d.mean(dim=0, keepdim=True)
            # Use full_matrices=False whenever N >= D (standard case: N_pr * P >> D);
            # fall back to full_matrices=True only if N < D so V is always [D, D] orthonormal.
            full_matrices = N < D
            _, singular_values, vh = torch.linalg.svd(
                f_centered, full_matrices=full_matrices
            )
            v = vh.T  # [D, D]
            self.B = v[:, :s].contiguous().detach().cpu()
            self.B_perp = v[:, s:].contiguous().detach().cpu()
            self.singular_values = singular_values.detach().cpu()

        self.metadata = dict(metadata) if metadata is not None else {}
        self.metadata.update({"D": D, "d": D - s, "s": s, "n_probe_tokens": N})
        return self

    @torch.no_grad()
    def fit(
        self,
        extractor: Any,
        resolution: Union[int, Tuple[int, int]],
        layers: Optional[Sequence[int]] = None,
        agg_method: str = "mean",
        grouped_layers: Optional[Sequence[Sequence[int]]] = None,
        docrop: bool = False,
        use_clahe: bool = False,
        position_rank: Optional[int] = None,
        force_recompute: bool = False,
    ) -> "OrthogonalPositionDebiaser":
        """
        Estimate `B` and `B_perp` using offline low-frequency probes passed through the
        exact same backbone, resolution, and layer configuration as the main task.
        Supports disk caching keyed by `(backbone, resolution, layers, s)`.
        """
        if position_rank is not None:
            if position_rank < 0:
                raise ValueError(f"position_rank `s` must be >= 0, got {position_rank}")
            self.position_rank = int(position_rank)

        h, w = _normalize_resolution(resolution)
        resolved_layers = (
            list(layers)
            if layers is not None
            else list(getattr(extractor, "default_layers", None) or [])
        )
        backbone = getattr(
            extractor,
            "backbone_id",
            getattr(extractor, "model_ckpt", type(extractor).__name__),
        )

        cache_path = self.get_cache_path(
            backbone=backbone,
            resolution=(h, w),
            layers=resolved_layers,
            position_rank=self.position_rank,
            agg_method=agg_method,
        )

        if cache_path is not None and not force_recompute and cache_path.exists():
            logging.info(f"Loading cached OrthogonalPositionDebiaser from {cache_path}")
            self.load(cache_path)
            return self

        mean = getattr(extractor, "image_mean", IMAGENET_MEAN)
        std = getattr(extractor, "image_std", IMAGENET_STD)
        probes = generate_probe_images(
            resolution=(h, w),
            seed=self.probe_seed,
            mean=mean,
            std=std,
            normalize=True,
            return_pil=False,
        )  # [12, 3, H, W]

        probe_feats_list: List[torch.Tensor] = []
        for start in range(0, probes.shape[0], self.batch_size):
            batch = probes[start : start + self.batch_size]
            feats = extractor.extract_patch_features(
                batch,
                res=(h, w),
                layers=resolved_layers if resolved_layers else None,
                agg_method=agg_method,
                grouped_layers=grouped_layers,
                docrop=docrop,
                use_clahe=use_clahe,
                is_normalized=True,
            )  # [B_curr, P, D]
            if feats.ndim == 2:
                feats = feats.unsqueeze(0)
            probe_feats_list.append(feats.reshape(-1, feats.shape[-1]).cpu())

        f_probe = torch.cat(probe_feats_list, dim=0)  # [N_pr * P, D]
        meta = {
            "backbone": str(backbone),
            "resolution": [h, w],
            "layers": [int(x) for x in resolved_layers],
            "agg_method": str(agg_method),
            "probe_seed": self.probe_seed,
            "n_probes": NUM_PROBES,
        }
        self.fit_from_features(f_probe, position_rank=self.position_rank, metadata=meta)

        if cache_path is not None:
            self.save(cache_path)
            logging.info(f"Saved OrthogonalPositionDebiaser cache to {cache_path}")

        return self

    def transform(
        self, F_raw: Union[torch.Tensor, np.ndarray]
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[torch.Tensor, np.ndarray]]:
        """
        Project raw features into the full-rank debiased complement space while
        preserving the raw features for dual-space decoupling.

        Args:
            F_raw: Raw patch features of shape `[..., D]` (e.g. `[P, D]` or `[B, P, D]`).

        Returns:
            Tuple `(F_debiased, F_raw)` where `F_debiased = F_raw @ B_perp` (`[..., d]`,
            `d = D - s`). When `s == 0`, `F_debiased` is identical to `F_raw`.
        """
        if not self.is_fitted:
            raise RuntimeError(
                "OrthogonalPositionDebiaser must be fitted before calling transform()."
            )

        is_numpy = isinstance(F_raw, np.ndarray)
        if not is_numpy and not isinstance(F_raw, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(F_raw)}")

        if F_raw.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected D={self.feature_dim}, "
                f"got {F_raw.shape[-1]}."
            )

        if self.position_rank == 0:
            if is_numpy:
                return F_raw.copy(), F_raw
            return F_raw.clone(), F_raw

        if is_numpy:
            orig_dtype = F_raw.dtype
            b_perp_np = self.B_perp.numpy()
            f_debiased_np = (F_raw.astype(np.float64) @ b_perp_np).astype(orig_dtype)
            return f_debiased_np, F_raw

        orig_dtype = F_raw.dtype
        dev = F_raw.device
        if dev not in self._device_b_perp_cache:
            self._device_b_perp_cache[dev] = self.B_perp.to(
                device=dev, dtype=torch.float64
            )
        b_perp_dev = self._device_b_perp_cache[dev]
        f_debiased = torch.matmul(F_raw.to(dtype=torch.float64), b_perp_dev).to(
            dtype=orig_dtype
        )
        return f_debiased, F_raw

    def save(self, path: Union[str, Path]) -> Path:
        """Persist `B`, `B_perp`, and metadata to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted OrthogonalPositionDebiaser.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "position_rank": self.position_rank,
            "feature_dim": self.feature_dim,
            "debiased_dim": self.debiased_dim,
            "B": self.B.cpu(),
            "B_perp": self.B_perp.cpu(),
            "singular_values": (
                self.singular_values.cpu() if self.singular_values is not None else None
            ),
            "probe_mean": self.probe_mean.cpu() if self.probe_mean is not None else None,
            "metadata": self.metadata,
        }
        torch.save(payload, str(out_path))
        return out_path

    def load(self, path: Union[str, Path]) -> "OrthogonalPositionDebiaser":
        """Load cached `B`, `B_perp`, and metadata from disk."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Debiaser cache file not found: {in_path}")
        try:
            payload = torch.load(str(in_path), map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(in_path), map_location="cpu")

        self._device_b_perp_cache.clear()
        self.position_rank = int(payload["position_rank"])
        self.feature_dim = int(payload["feature_dim"])
        self.debiased_dim = int(payload["debiased_dim"])
        self.B = payload["B"].to(dtype=torch.float64, device="cpu")
        self.B_perp = payload["B_perp"].to(dtype=torch.float64, device="cpu")
        self.singular_values = payload.get("singular_values", None)
        self.probe_mean = payload.get("probe_mean", None)
        self.metadata = dict(payload.get("metadata", {}))
        return self
