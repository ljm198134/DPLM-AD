"""Unit tests for LRM-AD tangent-space dual-metric scoring (`LocalRiemannianManifold.score`)
and raw-feature-guided edge-preserving graph diffusion (`lrm_ad/diffusion.py`).
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    edge_preserving_diffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from lrm_ad.manifold import LocalRiemannianManifold


def _build_fitted_manifold(n_clusters: int = 4, dim: int = 64, seed: int = 42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw_c = torch.randn((n_clusters, dim), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw_c.T)
    centers = q.T

    parts = []
    for m in range(n_clusters):
        mu = centers[m]
        rand_b = torch.randn((dim, 6), generator=gen, dtype=torch.float64)
        rand_b = rand_b - torch.outer(mu, mu @ rand_b)
        basis, _ = torch.linalg.qr(rand_b)
        v = (torch.randn((80, 6), generator=gen, dtype=torch.float64) @ basis.T) * 0.08
        v_noise = torch.randn((80, dim), generator=gen, dtype=torch.float64)
        v_noise = (v_noise - torch.outer(v_noise @ mu, mu)) * 0.005
        v_tot = v + v_noise
        vn = v_tot.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        x_m = torch.cos(vn) * mu.unsqueeze(0) + torch.sin(vn) * (v_tot / vn)
        parts.append(x_m)

    X_train = torch.cat(parts, dim=0).to(dtype=torch.float32)
    manifold = LocalRiemannianManifold(
        n_clusters=n_clusters, tau=0.95, r_max=32, shrinkage="fixed", gamma=0.05, seed=seed
    ).fit(X_train)
    return manifold, X_train


@pytest.mark.parametrize("k_c", [1, 2, 4])
@pytest.mark.parametrize("alpha", [0.0, 0.1, 0.5])
@pytest.mark.parametrize("beta", [0.0, 1.0, 1e3])
@pytest.mark.parametrize("use_sigma_norm", [True, False])
def test_dual_metric_score_shapes_finiteness_and_softmin_limit(
    k_c: int, alpha: float, beta: float, use_sigma_norm: bool
):
    """
    Assertion 1:
      - score() returns exact shape [P] (and [h, w] with grid_size) across all (k_c, alpha, beta)
      - No NaN / Inf
      - At beta = 1e3, soft-min tightly approximates exact hard-min (beta <= 0)
    """
    manifold, _ = _build_fitted_manifold(n_clusters=4, dim=64, seed=42)
    torch.manual_seed(123)
    h, w = 8, 8
    P = h * w
    X_test = torch.randn(P, 64, dtype=torch.float32)

    s_flat = manifold.score(
        X_test,
        k_c=k_c,
        alpha=alpha,
        beta=beta,
        use_sigma_norm=use_sigma_norm,
    )
    assert s_flat.shape == (P,)
    assert torch.isfinite(s_flat).all()

    s_grid = manifold.score(
        X_test,
        k_c=k_c,
        alpha=alpha,
        beta=beta,
        use_sigma_norm=use_sigma_norm,
        grid_size=(h, w),
    )
    assert s_grid.shape == (h, w)
    assert torch.allclose(s_grid.reshape(-1), s_flat)

    # Verify soft-min convergence to hard-min when beta = 1e3
    if beta >= 1e3:
        s_hard = manifold.score(
            X_test,
            k_c=k_c,
            alpha=alpha,
            beta=0.0,
            use_sigma_norm=use_sigma_norm,
        )
        # Theoretical upper bound: 0 <= softmin - hardmin <= log(k_c) / beta
        # plus 1-2 float32 ULPs at the magnitude of s_hard (e.g. ~1e4 when sigma2 ~ 1e-4).
        f32_ulp_margin = 2.0 * torch.finfo(torch.float32).eps * float(
            s_hard.abs().max().item()
        )
        theoretical_bound = math.log(max(1, k_c)) / beta + f32_ulp_margin + 1e-5
        max_diff = torch.max(torch.abs(s_flat - s_hard)).item()
        assert max_diff <= theoretical_bound, (
            f"Soft-min (beta={beta}) deviated from hard-min by {max_diff:.6f} "
            f"(bound={theoretical_bound:.6f})"
        )

        # Also verify exact float64 bound without float32 ULP rounding
        comp = manifold.score(
            X_test,
            k_c=k_c,
            alpha=alpha,
            beta=beta,
            use_sigma_norm=use_sigma_norm,
            return_components=True,
        )
        s_topk_64 = comp["s_topk"].to(dtype=torch.float64)
        soft_64 = manifold._softmin_aggregate(s_topk_64, beta=beta)
        hard_64 = manifold._softmin_aggregate(s_topk_64, beta=0.0)
        assert torch.max(torch.abs(soft_64 - hard_64)).item() <= (
            math.log(max(1, k_c)) / beta + 1e-12
        )


@pytest.mark.parametrize("w_g", [3, 5, 7])
@pytest.mark.parametrize("num_steps", [1, 3, 5])
def test_diffusion_constant_preservation_row_stochastic(w_g: int, num_steps: int):
    """
    Assertion 2:
      Constant preservation (row-stochastic property): when s0 = ones(h, w),
      diffusing T steps preserves all-ones with max absolute error < 1e-5.
    """
    torch.manual_seed(77)
    h, w, d = 24, 28, 64
    device = "cuda" if torch.cuda.is_available() else "cpu"
    F_raw = torch.randn(h, w, d, device=device, dtype=torch.float32)
    s0 = torch.ones(h, w, device=device, dtype=torch.float32)

    s_out = edge_preserving_diffusion(
        F_raw, s0, w_g=w_g, tau_g=0.1, num_steps=num_steps, eta=0.5
    )
    assert s_out.shape == (h, w)
    assert torch.isfinite(s_out).all()
    max_err = torch.max(torch.abs(s_out - 1.0)).item()
    assert max_err < 1e-5, f"Constant preservation error too large: {max_err}"


def test_diffusion_edge_preservation_vs_gaussian_blur():
    """
    Assertion 3:
      Construct a synthetic feature map where the left half and right half have
      strictly orthogonal features. Inject a bright anomaly spike adjacent to the
      boundary in the left half only. Verify:
        - Leakage into the right half after edge-preserving diffusion is ~0
        - Right-half leakage is dramatically lower than standard Gaussian blur.
    """
    h, w, d = 32, 32, 64
    mid = w // 2
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Two strictly orthogonal unit feature vectors (cos_sim == 0 across the boundary)
    feat_left = torch.zeros(d, device=device, dtype=torch.float32)
    feat_right = torch.zeros(d, device=device, dtype=torch.float32)
    feat_left[0] = 1.0
    feat_right[1] = 1.0

    F_raw = torch.empty((h, w, d), device=device, dtype=torch.float32)
    F_raw[:, :mid, :] = feat_left
    F_raw[:, mid:, :] = feat_right

    # Place bright anomaly in the left half right up against the vertical boundary (col mid-1)
    s0 = torch.zeros((h, w), device=device, dtype=torch.float32)
    s0[12:20, mid - 2 : mid] = 10.0

    # Edge-preserving diffusion (tau_g=0.1 -> exp((0 - 1)/0.1) = exp(-10) ~= 4.5e-5)
    s_diff = edge_preserving_diffusion(
        F_raw, s0, w_g=5, tau_g=0.1, num_steps=3, eta=0.5
    )
    right_leak_diff_max = float(s_diff[:, mid:].max().item())
    right_leak_diff_mean = float(s_diff[:, mid:].mean().item())
    left_peak_diff = float(s_diff[:, :mid].max().item())

    # Compare against Gaussian blur (5x5, sigma=1.5)
    s0_np = s0.detach().cpu().numpy()
    s_gauss = cv2.GaussianBlur(s0_np, (5, 5), sigmaX=1.5)
    right_leak_gauss_max = float(s_gauss[:, mid:].max())
    right_leak_gauss_mean = float(s_gauss[:, mid:].mean())

    # Edge-preserving diffusion keeps left anomaly strong while nearly eliminating cross-edge leakage
    assert left_peak_diff > 5.0
    assert right_leak_diff_max < 1e-3, f"Unexpected cross-edge leakage: {right_leak_diff_max}"
    assert right_leak_diff_max < 0.01 * right_leak_gauss_max, (
        f"Diffusion leakage ({right_leak_diff_max:.6f}) not dramatically smaller than "
        f"Gaussian blur leakage ({right_leak_gauss_max:.6f})"
    )
    assert right_leak_diff_mean < 0.01 * right_leak_gauss_mean


def test_upsampling_and_tvar_wrapper():
    """Verify bilinear upsampling to (H, W) and Top-rho% TVaR image aggregation."""
    h, w, d = 16, 16, 32
    H, W = 128, 160
    torch.manual_seed(5)
    F_raw = torch.randn(h, w, d)
    s0 = torch.zeros(h, w)
    s0[7:9, 7:9] = 5.0

    diffuser = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    pixel_map, img_score = diffuser.post_process(F_raw, s0, target_size=(H, W))

    assert pixel_map.shape == (H, W)
    assert torch.isfinite(pixel_map).all()
    assert isinstance(img_score, float) and math.isfinite(img_score) and img_score > 0.0

    # Verify TVaR exactness on known array: top 10% of [0..99] is [90..99], mean = 94.5
    known = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    assert abs(tvar_image_score(known, rho=10.0) - 94.5) < 1e-5

    # Verify numpy round-trip on upsample_anomaly_map
    up_np = upsample_anomaly_map(s0.numpy(), target_size=(H, W))
    assert isinstance(up_np, np.ndarray) and up_np.shape == (H, W)


@pytest.mark.parametrize("sigma_power", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("dof_norm", [True, False])
def test_dof_norm_and_sigma_power_modes(sigma_power: float, dof_norm: bool):
    """Verify DOF-normalized dual-metric scoring and sigma_power in {0.0, 0.5, 1.0}."""
    manifold, X_train = _build_fitted_manifold(n_clusters=4, dim=64, seed=42)
    comp = manifold.score(
        X_train[:32],
        k_c=2,
        alpha=0.25,
        beta=1.0,
        sigma_min2=1e-6,
        sigma_power=sigma_power,
        dof_norm=dof_norm,
        return_components=True,
    )
    assert comp["score"].shape == (32,)
    assert comp["dffs_term"].shape == (32,)
    assert comp["difs_term"].shape == (32,)
    assert torch.isfinite(comp["score"]).all()
    assert torch.isfinite(comp["dffs_term"]).all()
    assert torch.isfinite(comp["difs_term"]).all()

    # Check r_m upper bound respects min(r_max, n_m - 2, d_prime - 1)
    small_manifold = LocalRiemannianManifold(
        n_clusters=1, tau=0.99, r_max=192, seed=0
    ).fit(X_train[:20])
    assert small_manifold.clusters_[0].rank <= 18

    # Verify scale-invariant soft-min stays close to min (not arithmetic mean) even when S ~ 1e-5
    s_tiny = torch.tensor([[1e-5, 1e-3], [2e-5, 5e-4]], dtype=torch.float32)
    s_avg_degen = LocalRiemannianManifold._softmin_aggregate(
        s_tiny, beta=1.0, scale_invariant=False
    )
    s_scale_inv = LocalRiemannianManifold._softmin_aggregate(
        s_tiny, beta=5.0, scale_invariant=True
    )
    assert s_scale_inv[0].item() < 0.25 * s_avg_degen[0].item()


def test_all_cluster_scoring_with_hemisphere_guard():
    """Verify k_c=-1 and k_c>=M evaluate all hemisphere clusters (cos_sim > 0) and mask opposite hemisphere to +inf."""
    manifold, X_train = _build_fitted_manifold(n_clusters=4, dim=64, seed=42)
    # Include both normal samples and antipodal (-centroid) queries
    antipodal = -manifold.centroids_.detach().cpu()
    X_q = torch.cat([X_train[:16], antipodal], dim=0)

    comp_neg1 = manifold.score(
        X_q, k_c=-1, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False, return_components=True
    )
    comp_full = manifold.score(
        X_q, k_c=4, alpha=0.0, beta=0.0, sigma_power=0.0, dof_norm=False, return_components=True
    )
    assert torch.allclose(comp_neg1["score"], comp_full["score"])
    assert torch.isfinite(comp_neg1["score"]).all()
    assert comp_neg1["s_topk"].shape == (X_q.shape[0], 4)

    # For antipodal queries (-mu_m), cluster m itself has cos_sim = -1 < 0 so its slot must be +inf
    for m in range(4):
        assert torch.isinf(comp_neg1["s_topk"][16 + m, m]).item()

    # Also verify beta > 0 stays finite even when some clusters are masked to +inf
    s_soft = manifold.score(X_q, k_c=-1, alpha=0.0, beta=1.0, sigma_power=1.0, dof_norm=True)
    assert torch.isfinite(s_soft).all()



