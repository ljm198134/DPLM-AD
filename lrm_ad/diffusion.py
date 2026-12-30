"""
Raw-feature-guided edge-preserving graph manifold diffusion, bilinear upsampling,
and Top-rho% TVaR image-level anomaly aggregation for LRM-AD.

Uses local window unfolding (`torch.nn.functional.unfold` with replicate padding)
to avoid ever materializing a dense P x P affinity matrix.
"""

from typing import Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


def _normalize_target_size(target_size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(target_size, int):
        h, w = target_size, target_size
    elif isinstance(target_size, (tuple, list)) and len(target_size) == 2:
        h, w = int(target_size[0]), int(target_size[1])
    else:
        raise ValueError(
            f"target_size must be an int or (H, W) tuple, got {target_size!r}"
        )
    if h <= 0 or w <= 0:
        raise ValueError(f"target_size must be positive, got {(h, w)}")
    return h, w


@torch.no_grad()
def edge_preserving_diffusion(
    F_raw: Union[torch.Tensor, np.ndarray],
    s0: Union[torch.Tensor, np.ndarray],
    w_g: int = 5,
    tau_g: float = 0.1,
    num_steps: int = 3,
    eta: float = 0.5,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Raw-feature-guided edge-preserving graph manifold diffusion via local window unfold.

    Args:
        F_raw: Raw (spatially coherent) test image features of shape `[h, w, D]`
            or batched `[B, h, w, D]`.
        s0: Initial patch-level anomaly map of shape `[h, w]` or batched `[B, h, w]`.
        w_g: Odd local neighborhood window size (default 5 -> 5x5 neighborhood).
        tau_g: Temperature for local cosine affinity `exp((cos_sim - 1) / tau_g)`.
        num_steps: Number of random-walk diffusion iterations `T` (default 3).
            When `num_steps == 0`, returns `s0` unchanged.
        eta: Mixing weight in `[0, 1]` between initial map `s0` and diffused map:
            `s_next = (1 - eta) * s0 + eta * (P_local * unfold(s_curr)).sum(dim=1)`.

    Returns:
        Diffused patch-level anomaly map of the same shape (`[h, w]` or `[B, h, w]`)
        and container type (`torch.Tensor` or `np.ndarray`) as `s0`.
    """
    if w_g < 1 or w_g % 2 == 0:
        raise ValueError(f"Window size w_g must be a positive odd integer, got {w_g}")
    if tau_g <= 0.0:
        raise ValueError(f"Temperature tau_g must be > 0, got {tau_g}")
    if num_steps < 0:
        raise ValueError(f"num_steps T must be >= 0, got {num_steps}")
    if not (0.0 <= eta <= 1.0):
        raise ValueError(f"eta must be in [0, 1], got {eta}")

    return_numpy = isinstance(s0, np.ndarray)
    s0_t = torch.from_numpy(s0) if isinstance(s0, np.ndarray) else s0
    f_t = torch.from_numpy(F_raw) if isinstance(F_raw, np.ndarray) else F_raw

    orig_dtype = s0_t.dtype
    device = s0_t.device
    f_t = f_t.to(device=device, dtype=torch.float32)
    s0_f = s0_t.to(device=device, dtype=torch.float32)

    single_input = s0_f.ndim == 2
    if single_input:
        if f_t.ndim != 3:
            raise ValueError(
                f"For 2D s0 [h, w], expected 3D F_raw [h, w, D], got {tuple(f_t.shape)}"
            )
        f_b = f_t.unsqueeze(0)   # [1, h, w, D]
        s0_b = s0_f.unsqueeze(0)  # [1, h, w]
    elif s0_f.ndim == 3:
        if f_t.ndim != 4:
            raise ValueError(
                f"For 3D s0 [B, h, w], expected 4D F_raw [B, h, w, D], got {tuple(f_t.shape)}"
            )
        f_b = f_t
        s0_b = s0_f
    else:
        raise ValueError(f"s0 must be 2D [h, w] or 3D [B, h, w], got {tuple(s0_f.shape)}")

    b, h, w, d = f_b.shape
    if s0_b.shape != (b, h, w):
        raise ValueError(
            f"Spatial shape mismatch: F_raw has {(b, h, w)}, s0 has {tuple(s0_b.shape)}"
        )

    if num_steps == 0 or eta == 0.0:
        out = s0_b.squeeze(0) if single_input else s0_b
        out = out.to(dtype=orig_dtype)
        return out.cpu().numpy() if return_numpy else out

    # 1. L2-normalize raw features to F_bar: [B, D, h, w]
    f_nchw = f_b.permute(0, 3, 1, 2).contiguous()  # [B, D, h, w]
    f_bar = f_nchw / (f_nchw.norm(dim=1, keepdim=True) + 1e-8)

    # 2. Extract w_g x w_g local neighborhoods with replicate padding
    pad = w_g // 2
    k_win = w_g * w_g
    f_padded = F.pad(f_bar, (pad, pad, pad, pad), mode="replicate")
    f_nbr = F.unfold(f_padded, kernel_size=w_g, stride=1)  # [B, D * K, h * w]
    f_nbr = f_nbr.view(b, d, k_win, h * w)
    f_center = f_bar.view(b, d, 1, h * w)

    # 3. Local cosine affinity weights & row-stochastic transition matrix P_local
    cos_sim = (f_center * f_nbr).sum(dim=1).clamp(-1.0, 1.0)  # [B, K, h * w]
    w_local = torch.exp((cos_sim - 1.0) / float(tau_g))       # [B, K, h * w]
    p_local = w_local / (w_local.sum(dim=1, keepdim=True) + 1e-8)

    # 4. T-step edge-preserving random walk iterations
    s0_flat = s0_b.reshape(b, h * w)
    s_curr = s0_b.unsqueeze(1)  # [B, 1, h, w]
    one_minus_eta = 1.0 - float(eta)
    eta_f = float(eta)

    for _ in range(int(num_steps)):
        s_padded = F.pad(s_curr, (pad, pad, pad, pad), mode="replicate")
        s_unfolded = F.unfold(s_padded, kernel_size=w_g, stride=1)  # [B, K, h * w]
        s_diffused = (p_local * s_unfolded).sum(dim=1)              # [B, h * w]
        s_next = one_minus_eta * s0_flat + eta_f * s_diffused
        s_curr = s_next.view(b, 1, h, w)

    out = s_curr.squeeze(1)  # [B, h, w]
    if single_input:
        out = out.squeeze(0)  # [h, w]
    out = out.to(dtype=orig_dtype)
    return out.cpu().numpy() if return_numpy else out


@torch.no_grad()
def upsample_anomaly_map(
    anomaly_map: Union[torch.Tensor, np.ndarray],
    target_size: Union[int, Tuple[int, int]],
    align_corners: bool = False,
) -> Union[torch.Tensor, np.ndarray]:
    """
    Bilinearly upsample a patch-level anomaly map `[h, w]` (or `[B, h, w]`)
    to original image resolution `(H, W)`.
    """
    target_h, target_w = _normalize_target_size(target_size)
    return_numpy = isinstance(anomaly_map, np.ndarray)
    am_t = (
        torch.from_numpy(anomaly_map) if isinstance(anomaly_map, np.ndarray) else anomaly_map
    )
    orig_dtype = am_t.dtype

    if am_t.ndim == 2:
        am_4d = am_t.unsqueeze(0).unsqueeze(0).to(dtype=torch.float32)
        up = F.interpolate(
            am_4d,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=align_corners,
        )
        out = up.squeeze(0).squeeze(0).to(dtype=orig_dtype)
    elif am_t.ndim == 3:
        am_4d = am_t.unsqueeze(1).to(dtype=torch.float32)
        up = F.interpolate(
            am_4d,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=align_corners,
        )
        out = up.squeeze(1).to(dtype=orig_dtype)
    else:
        raise ValueError(
            f"anomaly_map must be 2D [h, w] or 3D [B, h, w], got {tuple(am_t.shape)}"
        )

    return out.cpu().numpy() if return_numpy else out


@torch.no_grad()
def tvar_image_score(
    anomaly_map: Union[torch.Tensor, np.ndarray],
    rho: float = 1.0,
) -> Union[float, torch.Tensor, np.ndarray]:
    """
    Top-rho% Tail Value-at-Risk (TVaR) image-level anomaly score aggregation.

    Args:
        anomaly_map: Pixel-level (or patch-level) anomaly map `[H, W]` or `[B, H, W]`.
        rho: Tail percentage in `(0, 100]` (default `1.0`, i.e., top 1.0% pixels).

    Returns:
        Scalar `float` for 2D `[H, W]` input, or 1D `[B]` tensor/ndarray for 3D input.
    """
    if not (0.0 < rho <= 100.0):
        raise ValueError(f"rho must be in (0, 100], got {rho}")

    return_numpy = isinstance(anomaly_map, np.ndarray)
    am_t = (
        torch.from_numpy(anomaly_map) if isinstance(anomaly_map, np.ndarray) else anomaly_map
    )
    am_f = am_t.to(dtype=torch.float32)

    if am_f.ndim == 2:
        flat = am_f.reshape(-1)
        k = max(1, int(flat.numel() * (float(rho) / 100.0)))
        top_vals = torch.topk(flat, k=k, largest=True, sorted=False).values
        return float(top_vals.mean().item())
    if am_f.ndim == 3:
        b = am_f.shape[0]
        flat = am_f.reshape(b, -1)
        k = max(1, int(flat.shape[1] * (float(rho) / 100.0)))
        top_vals = torch.topk(flat, k=k, dim=-1, largest=True, sorted=False).values
        scores = top_vals.mean(dim=-1)
        return scores.cpu().numpy() if return_numpy else scores

    raise ValueError(
        f"anomaly_map must be 2D [H, W] or 3D [B, H, W], got {tuple(am_f.shape)}"
    )


class EdgePreservingGraphDiffusion:
    """
    Convenience wrapper combining raw-feature-guided edge-preserving diffusion,
    bilinear pixel-level upsampling, and Top-rho% TVaR image-level aggregation.
    """

    def __init__(
        self,
        w_g: int = 5,
        tau_g: float = 0.1,
        num_steps: int = 3,
        eta: float = 0.5,
        rho: float = 1.0,
    ):
        self.w_g = int(w_g)
        self.tau_g = float(tau_g)
        self.num_steps = int(num_steps)
        self.eta = float(eta)
        self.rho = float(rho)

    def diffuse(
        self,
        F_raw: Union[torch.Tensor, np.ndarray],
        s0: Union[torch.Tensor, np.ndarray],
    ) -> Union[torch.Tensor, np.ndarray]:
        return edge_preserving_diffusion(
            F_raw=F_raw,
            s0=s0,
            w_g=self.w_g,
            tau_g=self.tau_g,
            num_steps=self.num_steps,
            eta=self.eta,
        )

    def post_process(
        self,
        F_raw: Union[torch.Tensor, np.ndarray],
        s0: Union[torch.Tensor, np.ndarray],
        target_size: Union[int, Tuple[int, int]],
    ) -> Tuple[Union[torch.Tensor, np.ndarray], Union[float, torch.Tensor, np.ndarray]]:
        """Run diffusion -> bilinear upsampling to `(H, W)` -> Top-rho% TVaR score."""
        s_diff = self.diffuse(F_raw, s0)
        pixel_map = upsample_anomaly_map(s_diff, target_size=target_size)
        img_score = tvar_image_score(pixel_map, rho=self.rho)
        return pixel_map, img_score
