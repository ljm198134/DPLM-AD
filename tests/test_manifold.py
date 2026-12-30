"""Unit tests for LRM-AD LocalRiemannianManifold, spherical k-means++,
Riemannian log map, structure-preserving tangent covariance shrinkage, and local PPCA.
"""

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lrm_ad.manifold import (
    LocalRiemannianManifold,
    compute_tangent_shrunk_covariance,
    normalize_sphere,
    sphere_log_map,
    spherical_kmeans_pp,
)


def _sample_spherical_multi_cluster_data(
    n_clusters: int = 4,
    points_per_cluster: int = 80,
    dim: int = 64,
    intrinsic_rank: int = 6,
    tangent_std: float = 0.08,
    noise_std: float = 0.005,
    seed: int = 42,
):
    """
    Generate synthetic multi-cluster data on the unit hypersphere S^{d-1} by sampling
    low-rank tangent perturbations around well-separated unit centroids and mapping
    onto the sphere via the exponential map.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Construct well-separated orthonormal-like cluster centers on S^{d-1}
    raw_centers = torch.randn((n_clusters, dim), generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(raw_centers.T)  # [d, n_clusters]
    true_centers = q.T.contiguous()        # [n_clusters, d], mutually orthogonal unit vectors

    samples = []
    cluster_bases = []
    for m in range(n_clusters):
        mu = true_centers[m]  # [d]
        # Random tangent basis orthogonal to mu
        rand_mat = torch.randn((dim, intrinsic_rank), generator=gen, dtype=torch.float64)
        rand_mat = rand_mat - torch.outer(mu, mu @ rand_mat)
        basis, _ = torch.linalg.qr(rand_mat)  # [d, intrinsic_rank]
        cluster_bases.append(basis)

        # Low-rank tangent signal + tiny isotropic tangent noise
        coeffs = torch.randn(
            (points_per_cluster, intrinsic_rank), generator=gen, dtype=torch.float64
        )
        v_low = (coeffs @ basis.T) * tangent_std
        v_iso = torch.randn((points_per_cluster, dim), generator=gen, dtype=torch.float64)
        v_iso = (v_iso - torch.outer(v_iso @ mu, mu)) * noise_std
        v = v_low + v_iso

        # Sphere exponential map Exp_mu(v) = cos(||v||) * mu + sin(||v||) * v / ||v||
        v_norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        x_m = torch.cos(v_norm) * mu.unsqueeze(0) + torch.sin(v_norm) * (v / v_norm)
        samples.append(x_m)

    X = torch.cat(samples, dim=0).to(dtype=torch.float32)
    return X, true_centers.to(dtype=torch.float32), cluster_bases


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_sphere_log_map_orthogonality_and_geodesic_norm(dtype: torch.dtype):
    """
    Assertion 1:
      - |<v, mu>| < 1e-5
      - | ||v||_2 - arccos(<x, mu>) | < 1e-5
    Includes near-zero angle (Taylor regime theta < 1e-5), moderate angles, and wide angles.
    """
    torch.manual_seed(101)
    d = 64
    mu = normalize_sphere(torch.randn(d, dtype=torch.float64), eps=0.0)

    # Construct points at controlled geodesic angles including theta=0 and theta=1e-6
    angles = torch.tensor(
        [0.0, 1e-7, 5e-6, 1e-4, 0.05, 0.3, 1.0, 2.2, 3.0], dtype=torch.float64
    )
    rand_dir = torch.randn((len(angles), d), dtype=torch.float64)
    rand_dir = rand_dir - torch.outer(rand_dir @ mu, mu)
    rand_dir = rand_dir / rand_dir.norm(dim=-1, keepdim=True)

    x_64 = torch.cos(angles).unsqueeze(-1) * mu.unsqueeze(0) + torch.sin(angles).unsqueeze(
        -1
    ) * rand_dir
    x = x_64.to(dtype=dtype)
    mu_t = mu.to(dtype=dtype)

    v = sphere_log_map(x, mu_t)
    assert v.shape == x.shape
    assert torch.isfinite(v).all()

    # Check orthogonality <v, mu> == 0
    inner = (v * mu_t).sum(dim=-1).abs().max().item()
    assert inner < 1e-5, f"Log-map orthogonality error too high: {inner}"

    # Check geodesic norm ||v||_2 == arccos(<x, mu>)
    true_dot = (x_64 * mu).sum(dim=-1).clamp(-1.0, 1.0)
    expected_theta = torch.acos(true_dot)
    actual_norm = v.to(dtype=torch.float64).norm(dim=-1)
    norm_err = (actual_norm - expected_theta).abs().max().item()
    assert norm_err < 1e-5, f"Log-map geodesic norm error too high: {norm_err}"


@pytest.mark.parametrize("shrinkage", ["fixed", "oas"])
def test_shrunk_covariance_and_basis_orthogonality_to_centroid(shrinkage: str):
    """
    Assertion 2:
      - ||Sigma_tilde @ mu_m||_2 < 1e-5
      - ||C_m.T @ mu_m||_max < 1e-5 for all clusters m
      - All centroids strictly on unit hypersphere ||mu_m||_2 == 1
    """
    X, _, _ = _sample_spherical_multi_cluster_data(
        n_clusters=4, points_per_cluster=80, dim=64, intrinsic_rank=6, seed=42
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifold = LocalRiemannianManifold(
        n_clusters=4,
        tau=0.95,
        r_max=32,
        shrinkage=shrinkage,
        gamma=0.05,
        seed=42,
        device=device,
        store_covariances=True,
    ).fit(X)

    assert manifold.is_fitted
    assert manifold.num_clusters_fitted == 4
    assert manifold.covariances_ is not None and len(manifold.covariances_) == 4

    # Check unit norm of centroids
    centroid_norms = manifold.centroids_.norm(dim=-1)
    assert torch.max(torch.abs(centroid_norms - 1.0)).item() < 1e-5

    for m, (cluster, sigma_tilde) in enumerate(
        zip(manifold.clusters_, manifold.covariances_)
    ):
        mu_64 = cluster.mu.detach().cpu().to(dtype=torch.float64)
        mu_64 = mu_64 / mu_64.norm()

        # ||Sigma_tilde @ mu_m||_2 < 1e-5
        normal_leak = torch.linalg.norm(sigma_tilde @ mu_64).item()
        assert (
            normal_leak < 1e-5
        ), f"Cluster {m} ({shrinkage}): ||Sigma_tilde @ mu_m||_2 = {normal_leak}"

        # ||C_m.T @ mu_m||_max < 1e-5
        c_64 = cluster.C.detach().cpu().to(dtype=torch.float64)
        basis_orth_err = torch.max(torch.abs(c_64.T @ mu_64)).item()
        assert (
            basis_orth_err < 1e-5
        ), f"Cluster {m} ({shrinkage}): ||C_m.T @ mu_m||_max = {basis_orth_err}"

        # Check C_m columns are orthonormal
        eye_r = torch.eye(cluster.rank, dtype=torch.float64)
        col_err = torch.max(torch.abs(c_64.T @ c_64 - eye_r)).item()
        assert col_err < 1e-5

        assert 1 <= cluster.rank < manifold.feature_dim - 1
        assert bool((cluster.lambdas > 0).all().item())
        assert float(cluster.sigma2.item()) > 0.0

    # Verify memory_footprint_mb() returns positive float
    mem_mb = manifold.memory_footprint_mb()
    assert isinstance(mem_mb, float) and mem_mb > 0.0


@pytest.mark.parametrize("shrinkage", ["fixed", "oas"])
def test_small_cluster_underdetermined_regime_no_nan(shrinkage: str):
    """
    Assertion 3:
      When n_m < d (simulating 1-shot small clusters, e.g. n_m ~ 15 << d=128),
      fit() produces no NaN/Inf, all lambdas_m > 0, and sigma2_m > 0.
    Also verifies tiny-cluster recovery when an adversarial cluster has < 5 points.
    """
    X, _, _ = _sample_spherical_multi_cluster_data(
        n_clusters=4, points_per_cluster=16, dim=128, intrinsic_rank=4, seed=7
    )
    # Add 2 isolated outlier-like points to exercise tiny-cluster recovery (< 5 samples)
    torch.manual_seed(9)
    tiny_pts = normalize_sphere(torch.randn(2, 128))
    X_with_tiny = torch.cat([X, tiny_pts], dim=0)

    manifold = LocalRiemannianManifold(
        n_clusters=5,
        tau=0.95,
        r_max=64,
        shrinkage=shrinkage,
        gamma=0.05,
        min_cluster_size=5,
        seed=42,
    ).fit(X_with_tiny)

    assert manifold.is_fitted
    for cluster in manifold.clusters_:
        assert cluster.n_samples < 128
        assert torch.isfinite(cluster.mu).all()
        assert torch.isfinite(cluster.v_bar).all()
        assert torch.isfinite(cluster.C).all()
        assert torch.isfinite(cluster.lambdas).all()
        assert torch.isfinite(cluster.sigma2).all()
        assert bool((cluster.lambdas > 0).all().item())
        assert float(cluster.sigma2.item()) > 0.0
        assert 1 <= cluster.rank < 127


def test_single_cluster_ablation_m1():
    """Verify M=1 degenerates cleanly to a single spherical manifold."""
    X, _, _ = _sample_spherical_multi_cluster_data(
        n_clusters=1, points_per_cluster=60, dim=48, intrinsic_rank=5, seed=12
    )
    centroids, labels = spherical_kmeans_pp(X, n_clusters=1, seed=12)
    assert centroids.shape == (1, 48)
    assert torch.all(labels == 0)
    assert abs(float(centroids[0].norm().item()) - 1.0) < 1e-6

    manifold = LocalRiemannianManifold(n_clusters=1, tau=0.95, r_max=32).fit(X)
    assert manifold.num_clusters_fitted == 1
    assert manifold.memory_footprint_mb() > 0.0


@pytest.mark.parametrize("mode", ["ppca_mahalanobis", "ppca_nll", "residual"])
def test_in_distribution_scores_much_lower_than_outliers(mode: str):
    """
    Assertion 4:
      In-distribution test samples drawn from the same spherical multi-cluster
      manifold achieve significantly lower anomaly scores than noisy outliers.
    """
    X_train, true_centers, cluster_bases = _sample_spherical_multi_cluster_data(
        n_clusters=4,
        points_per_cluster=100,
        dim=64,
        intrinsic_rank=6,
        tangent_std=0.08,
        noise_std=0.005,
        seed=42,
    )
    manifold = LocalRiemannianManifold(
        n_clusters=4,
        tau=0.95,
        r_max=32,
        shrinkage="fixed",
        gamma=0.05,
        seed=42,
    ).fit(X_train)

    # Sample fresh in-distribution points from the same clusters
    gen = torch.Generator(device="cpu").manual_seed(999)
    in_dist_list = []
    outlier_list = []
    for m in range(4):
        mu = true_centers[m].to(dtype=torch.float64)
        basis = cluster_bases[m]  # [64, 6]
        n_eval = 25

        # In-distribution: along low-rank tangent subspace + tiny noise
        coeffs = torch.randn((n_eval, basis.shape[1]), generator=gen, dtype=torch.float64)
        v_in = (coeffs @ basis.T) * 0.08
        v_noise = torch.randn((n_eval, 64), generator=gen, dtype=torch.float64)
        v_noise = (v_noise - torch.outer(v_noise @ mu, mu)) * 0.005
        v_tot = v_in + v_noise
        vn = v_tot.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        x_in = torch.cos(vn) * mu.unsqueeze(0) + torch.sin(vn) * (v_tot / vn)
        in_dist_list.append(x_in)

        # Outliers: substantial isotropic perturbation off the low-rank tangent manifold
        v_out = torch.randn((n_eval, 64), generator=gen, dtype=torch.float64)
        v_out = v_out - torch.outer(v_out @ mu, mu)
        v_out = v_out * 0.15
        vn_out = v_out.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        x_out = torch.cos(vn_out) * mu.unsqueeze(0) + torch.sin(vn_out) * (v_out / vn_out)
        outlier_list.append(x_out)

    X_in = torch.cat(in_dist_list, dim=0).to(dtype=torch.float32)
    X_out = torch.cat(outlier_list, dim=0).to(dtype=torch.float32)

    s_in = manifold.score(X_in, mode=mode)
    s_out = manifold.score(X_out, mode=mode)

    assert torch.isfinite(s_in).all()
    assert torch.isfinite(s_out).all()

    mean_in = float(s_in.mean().item())
    mean_out = float(s_out.mean().item())
    max_in = float(s_in.max().item())
    min_out = float(s_out.min().item())

    # Outliers must score significantly higher than in-distribution samples
    assert mean_out > mean_in + 5.0 * float(s_in.std().item()), (
        f"Mode {mode}: outlier mean ({mean_out:.4f}) not significantly above "
        f"in-distribution mean ({mean_in:.4f})"
    )
    assert min_out > max_in, (
        f"Mode {mode}: distributions overlapped (max_in={max_in:.4f}, min_out={min_out:.4f})"
    )


def test_oas_shrinkage_adapts_to_sample_size():
    """Verify closed-form OAS yields strictly higher gamma when n_m is small vs large."""
    X_small, _, _ = _sample_spherical_multi_cluster_data(
        n_clusters=1, points_per_cluster=40, dim=96, intrinsic_rank=8, seed=3
    )
    X_large, _, _ = _sample_spherical_multi_cluster_data(
        n_clusters=1, points_per_cluster=800, dim=96, intrinsic_rank=8, seed=3
    )
    m_small = LocalRiemannianManifold(n_clusters=1, shrinkage="oas", seed=0).fit(X_small)
    m_large = LocalRiemannianManifold(n_clusters=1, shrinkage="oas", seed=0).fit(X_large)
    g_small = m_small.clusters_[0].gamma
    g_large = m_large.clusters_[0].gamma
    assert 0.01 <= g_large < g_small <= 0.95

