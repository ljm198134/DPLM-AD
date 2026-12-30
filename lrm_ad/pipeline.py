"""
End-to-end LRM-AD detector pipeline integrating:
  - Offline low-frequency probe orthogonal position debiasing (`OrthogonalPositionDebiaser`)
  - Local spherical tangent-space PPCA manifold (`LocalRiemannianManifold`)
  - Raw-feature-guided edge-preserving graph diffusion (`EdgePreservingGraphDiffusion`)
  - Timing breakdown (Fit / Backbone / LRM-AD Scoring) and parameter memory reporting.
"""

import logging
import time
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from lrm_ad.manifold import LocalRiemannianManifold
from src.subspacead.post_process.scoring import post_process_map
from src.subspacead.post_process.specular import (
    filter_specular_anomalies,
    specular_mask_torch,
)


def parse_shrinkage_arg(shrinkage_arg: str) -> Tuple[str, float]:
    """Parse `--shrinkage` CLI value ('oas' or float string such as '0.05')."""
    raw = str(shrinkage_arg).strip().lower()
    if raw == "oas":
        return "oas", 0.05
    try:
        gamma = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --shrinkage value '{shrinkage_arg}'. Expected 'oas' or float in [0, 1]."
        ) from exc
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"--shrinkage float must be in [0, 1], got {gamma}")
    return "fixed", gamma


def estimate_pca_params_memory_mb(pca_params: dict) -> float:
    """Estimate memory footprint (MB) of stored SubspaceAD PCA / KernelPCA parameters."""
    total_bytes = 0
    for val in pca_params.values():
        if isinstance(val, np.ndarray):
            total_bytes += val.nbytes
        elif isinstance(val, torch.Tensor):
            total_bytes += val.numel() * val.element_size()
        else:
            # Handle sklearn KernelPCA / StandardScaler internal numpy arrays
            for attr in (
                "eigenvectors_",
                "eigenvalues_",
                "X_fit_",
                "mean_",
                "scale_",
                "var_",
            ):
                arr = getattr(val, attr, None)
                if isinstance(arr, np.ndarray):
                    total_bytes += arr.nbytes
    return float(total_bytes) / (1024.0 * 1024.0)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _extract_foreground_mask_from_saliency(
    saliency_map: np.ndarray,
    threshold_method: str,
    percentile_threshold: float,
) -> np.ndarray:
    """Return boolean foreground mask `[h_p, w_p]` from a DINO saliency map."""
    if threshold_method == "percentile":
        thr = np.percentile(saliency_map, percentile_threshold * 100.0)
        return saliency_map >= thr
    norm_mask = cv2.normalize(
        saliency_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )
    _, binary_mask = cv2.threshold(
        norm_mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary_mask > 0


class LRMADPipeline:
    """
    Category-level LRM-AD fitter and inference engine designed to plug cleanly
    into `main.py` while reusing the exact same dataset splits, augmentations,
    backbone extractor, and evaluation metrics as SubspaceAD.
    """

    def __init__(
        self,
        args: Any,
        extractor: Any,
        layers: Sequence[int],
        grouped_layers: Sequence[Sequence[int]],
        device: torch.device,
    ):
        self.args = args
        self.extractor = extractor
        self.layers = list(layers)
        self.grouped_layers = [list(g) for g in grouped_layers] if grouped_layers else []
        self.device = torch.device(device)

        self.shrinkage_mode, self.shrinkage_gamma = parse_shrinkage_arg(args.shrinkage)

        cache_dir = args.debias_cache_dir
        if cache_dir is not None and str(cache_dir).strip().lower() in ("", "none"):
            cache_dir = None

        self.debiaser = OrthogonalPositionDebiaser(
            position_rank=args.debias_rank,
            cache_dir=cache_dir,
            probe_seed=args.seed,
            batch_size=max(1, min(4, args.batch_size if args.batch_size > 1 else 4)),
        )
        self.diffuser = EdgePreservingGraphDiffusion(
            w_g=args.diff_window,
            tau_g=args.diff_tau,
            num_steps=args.diff_steps,
            eta=args.diff_eta,
            rho=args.tvar_rho,
        )
        self.manifold: Optional[LocalRiemannianManifold] = None
        self._debiaser_ready: bool = False

    def ensure_debiaser_fitted(self) -> None:
        """Fit or load cached offline orthogonal position debiaser once per run."""
        if self._debiaser_ready:
            return
        t0 = time.perf_counter()
        self.debiaser.fit(
            extractor=self.extractor,
            resolution=self.args.image_res,
            layers=self.layers,
            agg_method=self.args.agg_method,
            grouped_layers=self.grouped_layers if self.grouped_layers else None,
            docrop=self.args.docrop,
            use_clahe=self.args.use_clahe,
            position_rank=self.args.debias_rank,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logging.info(
            f"[LRM-AD] Debiaser ready (s={self.debiaser.position_rank}, "
            f"D={self.debiaser.feature_dim} -> d={self.debiaser.debiased_dim}) "
            f"in {elapsed_ms:.1f} ms."
        )
        self._debiaser_ready = True

    @torch.no_grad()
    def fit_category(
        self,
        train_paths: Sequence[str],
        aug_transform: Any = None,
    ) -> Tuple[float, float]:
        """
        Extract normal reference features in a single pass, apply orthogonal position
        debiasing, and fit the LocalRiemannianManifold for the current category.

        Returns:
            (fit_time_ms, memory_footprint_mb)
        """
        self.ensure_debiaser_fitted()

        _sync_cuda(self.device)
        t_start = time.perf_counter()

        # 1. Build reference image pool (original + k-shot augmentations)
        all_imgs: List[Image.Image] = []
        for path in train_paths:
            pil_img = Image.open(path).convert("RGB")
            all_imgs.append(pil_img)
            if aug_transform is not None:
                for _ in range(self.args.aug_count):
                    all_imgs.append(aug_transform(pil_img))

        # 2. Single-pass feature extraction & orthogonal debiasing
        debiased_chunks: List[torch.Tensor] = []
        need_saliency = self.args.bg_mask_method == "dino_saliency"
        h_p, w_p = 0, 0
        raw_dim = 0

        for start in range(0, len(all_imgs), self.args.batch_size):
            img_batch = all_imgs[start : start + self.args.batch_size]
            tokens_np, (h_p, w_p), saliency_batch = self.extractor.extract_tokens(
                img_batch,
                self.args.image_res,
                self.layers,
                self.args.agg_method,
                self.grouped_layers,
                self.args.docrop,
                use_clahe=self.args.use_clahe,
                dino_saliency_layer=self.args.dino_saliency_layer,
                return_saliency=need_saliency,
            )  # [B, h_p, w_p, D]
            raw_dim = tokens_np.shape[-1]
            tokens_flat = tokens_np.reshape(-1, raw_dim)

            if need_saliency and saliency_batch is not None:
                fg_masks = []
                for j in range(tokens_np.shape[0]):
                    try:
                        fg_masks.append(
                            _extract_foreground_mask_from_saliency(
                                saliency_batch[j],
                                self.args.mask_threshold_method,
                                self.args.percentile_threshold,
                            ).reshape(-1)
                        )
                    except Exception:
                        fg_masks.append(np.ones(h_p * w_p, dtype=bool))
                fg_flat = np.concatenate(fg_masks, axis=0)
                if fg_flat.any():
                    tokens_flat = tokens_flat[fg_flat]

            tokens_t = torch.from_numpy(tokens_flat).to(
                device=self.device, dtype=torch.float32
            )
            f_deb, _ = self.debiaser.transform(tokens_t)  # [N_curr, d]
            debiased_chunks.append(f_deb)

        x_train = torch.cat(debiased_chunks, dim=0)  # [N_ref, d]
        logging.info(
            f"[LRM-AD] Feature dim: D={raw_dim} -> d={x_train.shape[-1]}, "
            f"Grid: ({h_p}, {w_p}), Base train images: {len(train_paths)}, "
            f"Total train images (w/ aug): {len(all_imgs)}, "
            f"Total debiased tokens: {x_train.shape[0]}"
        )

        # 3. Fit LocalRiemannianManifold on GPU
        self.manifold = LocalRiemannianManifold(
            n_clusters=self.args.num_clusters,
            tau=self.args.pca_tau,
            r_max=self.args.r_max,
            shrinkage=self.shrinkage_mode,
            gamma=self.shrinkage_gamma,
            metric=getattr(self.args, "manifold_metric", "cone_euclidean"),
            seed=self.args.seed,
            device=self.device,
        ).fit(x_train)

        _sync_cuda(self.device)
        fit_time_ms = (time.perf_counter() - t_start) * 1000.0
        mem_mb = self.manifold.memory_footprint_mb()

        ranks = [c.rank for c in self.manifold.clusters_]
        logging.info(
            f"[LRM-AD] Fitted {self.manifold.num_clusters_fitted} spherical clusters "
            f"(ranks={ranks}, shrinkage={self.args.shrinkage}) in {fit_time_ms:.1f} ms "
            f"| Model memory: {mem_mb:.3f} MB"
        )
        return fit_time_ms, mem_mb

    @torch.no_grad()
    def predict_batch(
        self, pil_imgs: List[Image.Image]
    ) -> Tuple[List[np.ndarray], Optional[np.ndarray], float, float]:
        """
        Run full LRM-AD inference on a batch of PIL images with separated timing.

        Returns:
            - final_maps: List of `[res, res]` float32 pixel-level anomaly maps
            - saliency_maps_for_viz: Optional `[B, h_p, w_p]` saliency array
            - backbone_ms: Backbone extraction latency for this batch (ms)
            - scoring_ms: Debiasing + manifold scoring + smoothing latency for this batch (ms)
        """
        if self.manifold is None or not self.manifold.is_fitted:
            raise RuntimeError("LRMADPipeline must call fit_category() before predict_batch().")

        need_saliency = self.args.bg_mask_method == "dino_saliency"

        # --- Stage 1: Backbone feature extraction ---
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        tokens_np, (h_p, w_p), saliency_batch = self.extractor.extract_tokens(
            pil_imgs,
            self.args.image_res,
            self.layers,
            self.args.agg_method,
            self.grouped_layers,
            self.args.docrop,
            use_clahe=self.args.use_clahe,
            dino_saliency_layer=self.args.dino_saliency_layer,
            return_saliency=need_saliency,
        )  # [B, h_p, w_p, D]

        _sync_cuda(self.device)
        t1 = time.perf_counter()

        # --- Stage 2: Dual-space debiasing + Local Riemannian scoring + Post-smoothing ---
        b, _, _, _ = tokens_np.shape
        f_raw_t = torch.from_numpy(tokens_np).to(device=self.device, dtype=torch.float32)
        f_debiased_t, f_raw_t = self.debiaser.transform(f_raw_t)  # [B, h_p, w_p, d]

        s0_maps = self.manifold.score(
            f_debiased_t,
            k_c=self.args.top_k_clusters,
            alpha=self.args.difs_alpha,
            beta=self.args.softmin_beta,
            sigma_min2=self.args.sigma_min2,
            sigma_power=getattr(self.args, "sigma_power", 1.0),
            dof_norm=getattr(self.args, "dof_norm", True),
            use_sigma_norm=(not self.args.no_sigma_norm),
        )  # [B, h_p, w_p]

        # Optional background masking (shared protocol with SubspaceAD)
        mask_for_viz = None
        if need_saliency and saliency_batch is not None:
            mask_for_viz = saliency_batch
            bg_mask = np.zeros((b, h_p, w_p), dtype=bool)
            for j in range(b):
                try:
                    fg = _extract_foreground_mask_from_saliency(
                        saliency_batch[j],
                        self.args.mask_threshold_method,
                        self.args.percentile_threshold,
                    )
                    bg_mask[j] = ~fg
                except Exception as exc:
                    logging.warning(f"Saliency mask failed for image {j}: {exc}")
            s0_maps = s0_maps.masked_fill(
                torch.from_numpy(bg_mask).to(device=self.device), 0.0
            )

        # Post-smoothing & bilinear upsampling to (image_res, image_res)
        smooth_mode = self.args.post_smooth
        final_maps: List[np.ndarray] = []

        if smooth_mode == "manifold_diffusion":
            s_diff = self.diffuser.diffuse(f_raw_t, s0_maps)  # [B, h_p, w_p]
            up_maps = upsample_anomaly_map(
                s_diff, target_size=(self.args.image_res, self.args.image_res)
            )  # [B, res, res]
            up_maps_np = up_maps.detach().cpu().numpy().astype(np.float32)
            for j in range(b):
                final_maps.append(up_maps_np[j])
        elif smooth_mode == "gaussian":
            s0_np = s0_maps.detach().cpu().numpy().astype(np.float32)
            for j in range(b):
                final_maps.append(
                    post_process_map(s0_np[j], self.args.image_res, blur=True)
                )
        elif smooth_mode == "none":
            up_maps = upsample_anomaly_map(
                s0_maps, target_size=(self.args.image_res, self.args.image_res)
            )
            up_maps_np = up_maps.detach().cpu().numpy().astype(np.float32)
            for j in range(b):
                final_maps.append(up_maps_np[j])
        else:
            raise ValueError(f"Unsupported --post_smooth mode: {smooth_mode!r}")

        # Optional specular reflection suppression
        if self.args.use_specular_filter:
            for j in range(b):
                img_tensor = TF.to_tensor(pil_imgs[j]).unsqueeze(0).to(self.device)
                _, _, conf = specular_mask_torch(img_tensor, tau=self.args.specular_tau)
                conf = torch.nn.functional.interpolate(
                    conf,
                    size=final_maps[j].shape,
                    mode="bilinear",
                    align_corners=False,
                )
                conf_map = conf.squeeze().cpu().numpy()
                final_maps[j] = (
                    filter_specular_anomalies(final_maps[j], conf_map).cpu().numpy()
                )

        _sync_cuda(self.device)
        t2 = time.perf_counter()

        backbone_ms = (t1 - t0) * 1000.0
        scoring_ms = (t2 - t1) * 1000.0
        return final_maps, mask_for_viz, backbone_ms, scoring_ms

    def aggregate_image_score(self, anomaly_map: np.ndarray) -> float:
        """Compute image-level score using Top-rho% TVaR (default) or CLI agg method."""
        agg = self.args.img_score_agg
        if agg == "mtop1p":
            return float(tvar_image_score(anomaly_map, rho=self.args.tvar_rho))
        if agg == "max":
            return float(np.max(anomaly_map))
        if agg == "p99":
            return float(np.percentile(anomaly_map, 99))
        if agg == "mtop5":
            return float(np.mean(np.sort(anomaly_map.flatten())[-5:]))
        return float(np.mean(anomaly_map))
