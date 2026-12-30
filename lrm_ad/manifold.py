"""
Local Riemannian Manifold fitting on the unit hypersphere S^{d-1} via:
  1. L2 normalization + Spherical k-means++ clustering (with tiny/empty cluster recovery)
  2. Riemannian logarithmic map onto local tangent spaces T_{mu_m} S^{d-1}
  3. Structure-preserving tangent-space covariance shrinkage (fixed or OAS)
  4. Local Probabilistic PCA (PPCA) with explicit removal of the 1D normal direction
"""

from dataclasses import dataclass
import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

_EPS_NORM = 1e-8
_EPS_EIG = 1e-12


def normalize_sphere(x: torch.Tensor, eps: float = _EPS_NORM) -> torch.Tensor:
    """Project vectors onto the unit hypersphere S^{d-1}: x / (||x||_2 + eps)."""
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _strict_unit_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Strictly normalize centroids onto the unit hypersphere so ||mu||_2 == 1."""
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def sphere_log_map(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """
    Riemannian logarithmic map on the unit hypersphere S^{d-1}:
        Log_mu(x) = (theta / sin(theta)) * (x - <x, mu> * mu),
    where theta = arccos(clamp(<x, mu>, -1 + eps, 1 - eps)).

    Uses the 2nd-order Taylor expansion `1 + theta^2 / 6` when `theta < 1e-5`
    to avoid 0/0 cancellation.

    Args:
        x: Unit-normalized points of shape `[..., d]`.
        mu: Unit-normalized base point of shape `[d]` (or broadcastable to `x`).

    Returns:
        Tangent vectors `v` of shape `[..., d]` satisfying `<v, mu> = 0` and
        `||v||_2 = arccos(<x, mu>)`.
    """
    raw_dot = (x * mu).sum(dim=-1, keepdim=True)
    # Use float64-tight clamp when in float64 so the theta < 1e-5 Taylor branch is
    # reachable without bias, and 1e-7 in float32 to prevent acos NaN.
    clamp_eps = 1e-12 if x.dtype == torch.float64 else 1e-7
    dot = raw_dot.clamp(-1.0 + clamp_eps, 1.0 - clamp_eps)
    theta = torch.acos(dot)

    small_mask = theta < 1e-5
    taylor_scale = 1.0 + (theta * theta) / 6.0
    safe_sin = torch.where(
        small_mask,
        torch.ones_like(theta),
        torch.sin(theta).clamp_min(1e-12),
    )
    exact_scale = theta / safe_sin
    scale = torch.where(small_mask, taylor_scale, exact_scale)

    # Subtract raw_dot * mu so orthogonality <v, mu> = 0 holds even when x == mu.
    tangent_proj = x - raw_dot * mu
    return scale * tangent_proj


def _split_largest_cluster(
    x_s: torch.Tensor,
    centroids: torch.Tensor,
    labels: torch.Tensor,
    target_idx: int,
    min_cluster_size: int,
) -> bool:
    """
    Re-seed an empty/tiny cluster `target_idx` by splitting the largest cluster at
    its point farthest (in cosine distance) from its centroid.
    Returns True if a split was performed.
    """
    n_clusters = centroids.shape[0]
    counts = torch.bincount(labels, minlength=n_clusters)
    largest_idx = int(torch.argmax(counts).item())
    if int(counts[largest_idx].item()) < max(2, 2 * min_cluster_size):
        return False

    member_indices = torch.nonzero(labels == largest_idx, as_tuple=False).squeeze(-1)
    members = x_s[member_indices]
    cos_sim = members @ centroids[largest_idx]
    farthest_local = int(torch.argmin(cos_sim).item())
    new_centroid = _strict_unit_normalize(members[farthest_local])

    # Guard against exact duplicate points in the largest cluster
    if float((new_centroid * centroids[largest_idx]).sum().item()) > 1.0 - 1e-10:
        return False

    centroids[target_idx] = new_centroid
    return True


def spherical_kmeans_pp(
    X: torch.Tensor,
    n_clusters: int = 8,
    max_iter: int = 100,
    tol: float = 1e-5,
    min_cluster_size: int = 5,
    seed: int = 42,
    already_normalized: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Spherical k-means++ clustering on the unit hypersphere S^{d-1} using
    cosine distance `1 - <x, mu>`.

    Args:
        X: Input patch features of shape `[N, d]`.
        n_clusters: Number of clusters `M` (supports `M = 1` for single-sphere ablation).
        max_iter: Maximum Lloyd iterations.
        tol: Convergence tolerance on maximum centroid cosine shift `1 - <mu_new, mu_old>`.
        min_cluster_size: Minimum allowed samples per cluster; smaller/empty clusters
            are recovered by splitting the largest cluster or merging into the nearest
            valid cluster.
        seed: Random seed for reproducible k-means++ initialization.
        already_normalized: Set True if `X` is already L2-normalized.

    Returns:
        centroids: Unit-normalized centroids of shape `[M_eff, d]` (`||mu_m||_2 == 1`).
        labels: Integer cluster assignments of shape `[N]` in `[0, M_eff - 1]`.
    """
    if X.ndim != 2:
        raise ValueError(f"Expected 2D tensor [N, d], got shape {tuple(X.shape)}")
    if n_clusters < 1:
        raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")

    n_samples, dim = X.shape
    if n_samples == 0:
        raise ValueError("Cannot cluster empty feature tensor (N=0).")

    device = X.device
    orig_dtype = X.dtype
    x_s = X if already_normalized else normalize_sphere(X)
    x_s = x_s.to(dtype=torch.float32)

    # Degenerate M=1 or insufficient samples for multiple clusters
    if n_clusters == 1 or n_samples < 2:
        mean_vec = x_s.mean(dim=0, keepdim=True)
        if float(mean_vec.norm().item()) < 1e-10:
            centroid = _strict_unit_normalize(x_s[0:1])
        else:
            centroid = _strict_unit_normalize(mean_vec)
        labels = torch.zeros(n_samples, dtype=torch.long, device=device)
        return centroid.to(dtype=orig_dtype), labels

    m_init = min(int(n_clusters), n_samples)
    eff_min_size = min(int(min_cluster_size), max(1, n_samples // m_init))

    # Deterministic generator on CPU for cross-device reproducibility
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    # --- Spherical k-means++ initialization ---
    chosen_indices: List[int] = []
    first_idx = int(torch.randint(0, n_samples, (1,), generator=gen).item())
    chosen_indices.append(first_idx)

    centroids = torch.empty((m_init, dim), dtype=torch.float32, device=device)
    centroids[0] = _strict_unit_normalize(x_s[first_idx])

    # Cosine distance 1 - <x, mu> = 0.5 * ||x - mu||^2 on S^{d-1}
    min_dist = (1.0 - (x_s @ centroids[0])).clamp_min(0.0)
    min_dist[first_idx] = 0.0

    for c in range(1, m_init):
        weights = min_dist.detach().cpu().to(dtype=torch.float64)
        total_w = float(weights.sum().item())
        if total_w <= 1e-12 or not math.isfinite(total_w):
            # Fallback: pick an unchosen index uniformly
            mask = torch.ones(n_samples, dtype=torch.bool)
            mask[chosen_indices] = False
            candidates = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            pick_pos = int(torch.randint(0, len(candidates), (1,), generator=gen).item())
            next_idx = int(candidates[pick_pos].item())
        else:
            probs = weights / total_w
            next_idx = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        chosen_indices.append(next_idx)
        centroids[c] = _strict_unit_normalize(x_s[next_idx])

        new_dist = (1.0 - (x_s @ centroids[c])).clamp_min(0.0)
        min_dist = torch.minimum(min_dist, new_dist)
        min_dist[next_idx] = 0.0

    # --- Lloyd iterations with empty/tiny cluster recovery ---
    labels = (x_s @ centroids.T).argmax(dim=1)

    for _ in range(max_iter):
        prev_centroids = centroids.clone()
        counts = torch.bincount(labels, minlength=m_init)

        # Recover empty or tiny clusters by splitting the largest cluster
        did_split = False
        for c in range(m_init):
            if int(counts[c].item()) < eff_min_size:
                if _split_largest_cluster(x_s, centroids, labels, c, eff_min_size):
                    labels = (x_s @ centroids.T).argmax(dim=1)
                    counts = torch.bincount(labels, minlength=m_init)
                    did_split = True

        # Update centroids and re-project strictly onto unit hypersphere
        for c in range(m_init):
            mask_c = labels == c
            if bool(mask_c.any().item()):
                sum_vec = x_s[mask_c].sum(dim=0)
                if float(sum_vec.norm().item()) > 1e-10:
                    centroids[c] = _strict_unit_normalize(sum_vec)
                else:
                    centroids[c] = _strict_unit_normalize(x_s[mask_c][0])

        labels = (x_s @ centroids.T).argmax(dim=1)

        if not did_split:
            shift = float((1.0 - (centroids * prev_centroids).sum(dim=-1)).max().item())
            if shift < tol:
                break

    # --- Post-convergence guard: merge any persistently tiny clusters (< min_cluster_size) ---
    # Only merge when there is at least one valid cluster and total samples >= min_cluster_size.
    counts = torch.bincount(labels, minlength=m_init)
    if n_samples >= min_cluster_size and bool((counts < min_cluster_size).any().item()):
        valid_mask = counts >= min_cluster_size
        if not bool(valid_mask.any().item()):
            # Fallback to single global sphere cluster if every cluster is too small
            mean_vec = x_s.mean(dim=0, keepdim=True)
            centroid = (
                _strict_unit_normalize(mean_vec)
                if float(mean_vec.norm().item()) > 1e-10
                else _strict_unit_normalize(x_s[0:1])
            )
            labels = torch.zeros(n_samples, dtype=torch.long, device=device)
            return centroid.to(dtype=orig_dtype), labels

        valid_centroids = centroids[valid_mask].clone()
        # Re-assign all points to valid clusters and refine centroids
        for _ in range(10):
            prev_c = valid_centroids.clone()
            labels = (x_s @ valid_centroids.T).argmax(dim=1)
            for c in range(valid_centroids.shape[0]):
                mask_c = labels == c
                if bool(mask_c.any().item()):
                    sum_vec = x_s[mask_c].sum(dim=0)
                    if float(sum_vec.norm().item()) > 1e-10:
                        valid_centroids[c] = _strict_unit_normalize(sum_vec)
            shift = float((1.0 - (valid_centroids * prev_c).sum(dim=-1)).max().item())
            if shift < tol:
                break
        labels = (x_s @ valid_centroids.T).argmax(dim=1)
        centroids = valid_centroids

    # Final strict unit-norm guarantee
    centroids = _strict_unit_normalize(centroids)
    return centroids.to(dtype=orig_dtype), labels


def estimate_oas_shrinkage(
    sigma_hat: torch.Tensor,
    n_samples: int,
    intrinsic_dim: int,
    min_gamma: float = 0.01,
    max_gamma: float = 0.95,
) -> float:
    """
    Closed-form Oracle Approximating Shrinkage (OAS, Chen et al. 2010) adapted to
    the `p = d - 1`-dimensional tangent space T_{mu} S^{d-1}:

        tr  = trace(Sigma_hat)
        tr2 = trace(Sigma_hat @ Sigma_hat) = sum(Sigma_hat ** 2)
        num = (1 - 2 / p) * tr2 + tr^2
        den = (n + 1 - 2 / p) * (tr2 - tr^2 / p)
        gamma_oas = clamp(num / max(den, 1e-12), min=0.01, max=0.95)
    """
    p = float(intrinsic_dim)
    n = float(max(n_samples, 1))
    tr = float(torch.trace(sigma_hat).item())
    tr2 = float((sigma_hat * sigma_hat).sum().item())

    if tr <= 1e-15 or tr2 <= 1e-30 or p <= 1.0:
        return float(max_gamma)

    tr_sq = tr * tr
    num = (1.0 - 2.0 / p) * tr2 + tr_sq
    den = (n + 1.0 - 2.0 / p) * (tr2 - tr_sq / p)
    gamma_oas = num / max(den, 1e-12)
    return float(max(min_gamma, min(max_gamma, gamma_oas)))


def compute_tangent_shrunk_covariance(
    V_m: torch.Tensor,
    mu_m: torch.Tensor,
    shrinkage: str = "fixed",
    gamma: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Compute the tangent-space mean `v_bar_m`, structure-preserving shrunk covariance
    `Sigma_tilde` (in float64), and effective shrinkage coefficient `gamma_eff`.

        Sigma_tilde = (1 - gamma) * Sigma_hat + gamma * (trace(Sigma_hat) / (d - 1)) * P_perp
        where P_perp = I_d - outer(mu_m, mu_m).

    Because both Sigma_hat and P_perp vanish along mu_m, Sigma_tilde @ mu_m == 0.
    """
    v_64 = V_m.to(dtype=torch.float64)
    mu_64 = _strict_unit_normalize(mu_m.to(dtype=torch.float64))
    n_m, d = v_64.shape
    d_prime = d - 1
    if d_prime < 1:
        raise ValueError(f"Feature dimension d must be >= 2, got {d}")

    eye_d = torch.eye(d, dtype=torch.float64, device=v_64.device)
    p_perp = eye_d - torch.outer(mu_64, mu_64)

    # Project tangent vectors explicitly to eliminate any 1e-16 normal drift
    v_bar = v_64.mean(dim=0)
    v_bar = v_bar - torch.dot(v_bar, mu_64) * mu_64
    v_c = v_64 - v_bar.unsqueeze(0)
    v_c = v_c - torch.outer(v_c @ mu_64, mu_64)

    sigma_hat = (v_c.T @ v_c) / float(max(n_m - 1, 1))
    sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)

    if shrinkage == "oas":
        gamma_eff = estimate_oas_shrinkage(
            sigma_hat, n_samples=n_m, intrinsic_dim=d_prime
        )
    elif shrinkage == "fixed":
        gamma_eff = float(gamma)
        if not (0.0 <= gamma_eff <= 1.0):
            raise ValueError(f"Fixed shrinkage gamma must be in [0, 1], got {gamma_eff}")
    else:
        raise ValueError(
            f"Unsupported shrinkage mode '{shrinkage}'. Expected 'fixed' or 'oas'."
        )

    trace_s = float(torch.trace(sigma_hat).item())
    iso_scale = trace_s / float(d_prime)
    if iso_scale <= 1e-12:
        # Degenerate zero-variance cluster fallback: isotropic variance on T_{mu} S^{d-1}
        iso_scale = 1e-6
        gamma_eff = max(gamma_eff, 1e-2)

    sigma_tilde = (1.0 - gamma_eff) * sigma_hat + (gamma_eff * iso_scale) * p_perp
    # Enforce exact symmetry and tangent-space projection
    sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.T)
    sigma_tilde = p_perp @ sigma_tilde @ p_perp
    sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.T)

    return sigma_tilde, v_bar, gamma_eff


@dataclass
class TangentClusterModel:
    """Parameters of a single local tangent-space PPCA model on T_{mu_m} S^{d-1}."""

    mu: torch.Tensor            # [d] float32 unit centroid on S^{d-1}
    v_bar: torch.Tensor         # [d] float32 tangent-space mean
    C: torch.Tensor             # [d, r_m] float32 orthonormal principal axes in T_{mu} S^{d-1}
    lambdas: torch.Tensor       # [r_m] float32 principal eigenvalues (> 0)
    sigma2: torch.Tensor        # [] scalar float32 orthogonal residual noise variance (> 0)
    rank: int                   # r_m
    n_samples: int              # n_m
    weight: float               # n_m / N
    gamma: float                # effective shrinkage rate used

    def to(self, device: Union[str, torch.device]) -> "TangentClusterModel":
        dev = torch.device(device)
        return TangentClusterModel(
            mu=self.mu.to(dev),
            v_bar=self.v_bar.to(dev),
            C=self.C.to(dev),
            lambdas=self.lambdas.to(dev),
            sigma2=self.sigma2.to(dev),
            rank=self.rank,
            n_samples=self.n_samples,
            weight=self.weight,
            gamma=self.gamma,
        )

    def nbytes(self) -> int:
        total = 0
        for t in (self.mu, self.v_bar, self.C, self.lambdas, self.sigma2):
            total += t.numel() * t.element_size()
        return total


class LocalRiemannianManifold:
    """
    Core LRM-AD manifold fitter on the unit hypersphere S^{d-1}.

    Fits `M` local spherical clusters via Spherical k-means++, maps each cluster into
    its local tangent space via `sphere_log_map`, applies structure-preserving
    shrinkage covariance estimation (fixed `gamma` or `'oas'`), removes the 1D normal
    direction `mu_m`, and stores compact float32 local PPCA parameters `(C_m, lambdas_m, sigma2_m)`.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        tau: float = 0.95,
        r_max: int = 192,
        shrinkage: str = "fixed",
        gamma: float = 0.05,
        metric: str = "sphere",
        min_cluster_size: int = 5,
        kmeans_max_iter: int = 100,
        kmeans_tol: float = 1e-5,
        seed: int = 42,
        device: Optional[Union[str, torch.device]] = None,
        store_covariances: bool = False,
    ):
        if n_clusters < 1:
            raise ValueError(f"n_clusters M must be >= 1, got {n_clusters}")
        if not (0.0 < tau <= 1.0):
            raise ValueError(f"tau must be in (0, 1], got {tau}")
        if r_max < 1:
            raise ValueError(f"r_max must be >= 1, got {r_max}")
        if shrinkage not in ("fixed", "oas"):
            raise ValueError(f"shrinkage must be 'fixed' or 'oas', got {shrinkage!r}")
        if metric not in ("sphere", "cone_euclidean"):
            raise ValueError(
                f"metric must be 'sphere' or 'cone_euclidean', got {metric!r}"
            )

        self.n_clusters = int(n_clusters)
        self.tau = float(tau)
        self.r_max = int(r_max)
        self.shrinkage = str(shrinkage)
        self.gamma = float(gamma)
        self.metric = str(metric)
        self.min_cluster_size = int(min_cluster_size)
        self.kmeans_max_iter = int(kmeans_max_iter)
        self.kmeans_tol = float(kmeans_tol)
        self.seed = int(seed)
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.store_covariances = bool(store_covariances)

        self.feature_dim: Optional[int] = None
        self.centroids_: Optional[torch.Tensor] = None  # [M_eff, d] float32
        self.clusters_: List[TangentClusterModel] = []
        self.covariances_: Optional[List[torch.Tensor]] = None
        self.labels_: Optional[torch.Tensor] = None

    @property
    def is_fitted(self) -> bool:
        return self.centroids_ is not None and len(self.clusters_) > 0

    @property
    def num_clusters_fitted(self) -> int:
        return len(self.clusters_)

    @torch.no_grad()
    def fit(self, X: Union[torch.Tensor, np.ndarray]) -> "LocalRiemannianManifold":
        """
        Fit the Local Riemannian Manifold PPCA model on debiased normal patch features.

        Args:
            X: Debiased normal patch features of shape `[N, d]` (torch.Tensor or np.ndarray).
        """
        if isinstance(X, np.ndarray):
            x_t = torch.from_numpy(X)
        elif isinstance(X, torch.Tensor):
            x_t = X
        else:
            raise TypeError(f"X must be torch.Tensor or np.ndarray, got {type(X)}")

        if x_t.ndim != 2:
            raise ValueError(f"Expected 2D features [N, d], got shape {tuple(x_t.shape)}")
        if not torch.isfinite(x_t).all():
            raise ValueError("Input features X contain NaN or Inf values.")

        n_samples, d = x_t.shape
        if d < 3:
            raise ValueError(
                f"Feature dimension d must be >= 3 so 1 <= r_m < d - 1, got d={d}."
            )
        self.feature_dim = d
        d_prime = d - 1

        # 1. Project onto unit hypersphere S^{d-1} on target device
        x_dev = x_t.to(device=self.device, dtype=torch.float32)
        x_s = normalize_sphere(x_dev)

        # 2. Spherical k-means++
        centroids, labels = spherical_kmeans_pp(
            x_s,
            n_clusters=self.n_clusters,
            max_iter=self.kmeans_max_iter,
            tol=self.kmeans_tol,
            min_cluster_size=self.min_cluster_size,
            seed=self.seed,
            already_normalized=True,
        )
        m_eff = centroids.shape[0]
        if m_eff < self.n_clusters:
            logging.warning(
                f"LocalRiemannianManifold: merged degenerate tiny clusters "
                f"({self.n_clusters} -> {m_eff})."
            )

        self.centroids_ = centroids.to(dtype=torch.float32).contiguous()
        self.labels_ = labels
        self.clusters_ = []
        self.covariances_ = [] if self.store_covariances else None

        r_max_eff = min(self.r_max, (d - 1) if self.metric == "cone_euclidean" else (d_prime - 1))
        r_max_eff = max(1, r_max_eff)
        eye_d_64 = (
            torch.eye(d, dtype=torch.float64, device=self.device)
            if self.metric == "cone_euclidean"
            else None
        )

        # 3. Per-cluster local PPCA fitting (float64)
        for m in range(m_eff):
            mask_m = labels == m
            mu_m = _strict_unit_normalize(centroids[m].to(dtype=torch.float64))

            if self.metric == "cone_euclidean":
                x_m = x_dev[mask_m].to(dtype=torch.float64)
                n_m = int(x_m.shape[0])
                v_bar_64 = x_m.mean(dim=0)
                x_c = x_m - v_bar_64.unsqueeze(0)
                sigma_hat = (x_c.T @ x_c) / float(max(n_m - 1, 1))
                sigma_hat = 0.5 * (sigma_hat + sigma_hat.T)

                if self.shrinkage == "oas":
                    gamma_eff = estimate_oas_shrinkage(
                        sigma_hat, n_samples=n_m, intrinsic_dim=d
                    )
                else:
                    gamma_eff = float(self.gamma)

                iso_scale = float(torch.trace(sigma_hat).item()) / float(d)
                if iso_scale <= 1e-12:
                    iso_scale = 1e-6
                    gamma_eff = max(gamma_eff, 1e-2)

                sigma_tilde = (1.0 - gamma_eff) * sigma_hat + (gamma_eff * iso_scale) * eye_d_64
                sigma_tilde = 0.5 * (sigma_tilde + sigma_tilde.T)

                if self.store_covariances and self.covariances_ is not None:
                    self.covariances_.append(sigma_tilde.detach().cpu())

                evals, evecs = torch.linalg.eigh(sigma_tilde)
                evals_tan = evals.flip(0).clamp_min(_EPS_EIG)  # [d]
                evecs_tan = evecs.flip(1)                      # [d, d]
                eff_dim = d
            else:
                x_m = x_s[mask_m].to(dtype=torch.float64)
                n_m = int(x_m.shape[0])

                # Logarithmic map onto T_{mu_m} S^{d-1}
                v_m = sphere_log_map(x_m, mu_m)

                # Structure-preserving tangent-space shrinkage covariance
                sigma_tilde, v_bar_64, gamma_eff = compute_tangent_shrunk_covariance(
                    v_m,
                    mu_m,
                    shrinkage=self.shrinkage,
                    gamma=self.gamma,
                )

                if self.store_covariances and self.covariances_ is not None:
                    self.covariances_.append(sigma_tilde.detach().cpu())

                # Symmetric eigendecomposition in float64, sorted descending
                evals, evecs = torch.linalg.eigh(sigma_tilde)
                evals = evals.flip(0)
                evecs = evecs.flip(1)

                # Explicitly discard the 1D normal direction mu_m (0-eigenvalue).
                # When gamma > 0, it is the last eigenvector; verify alignment robustly.
                alignments = torch.abs(evecs.T @ mu_m)
                normal_idx = int(torch.argmax(alignments).item())
                keep_mask = torch.ones(d, dtype=torch.bool, device=evals.device)
                keep_mask[normal_idx] = False

                evals_tan = evals[keep_mask].clamp_min(_EPS_EIG)  # [d_prime]
                evecs_tan = evecs[:, keep_mask]                   # [d, d_prime]

                # Re-project any tiny numerical normal component out of tangent eigenvectors
                # (keeps columns strictly orthogonal to mu_m even under float32 cast)
                evecs_tan = evecs_tan - torch.outer(mu_m, mu_m @ evecs_tan)
                evecs_tan = evecs_tan / evecs_tan.norm(dim=0, keepdim=True).clamp_min(_EPS_EIG)
                eff_dim = d_prime

            # Select principal rank r_m by cumulative explained variance tau, bounded by
            # min(r_max, max(1, n_m - 2), eff_dim - 1) so 1 <= r_m < eff_dim and never exceeds sample rank.
            cluster_r_max = min(r_max_eff, max(1, n_m - 2))
            cum_ev = torch.cumsum(evals_tan, dim=0) / evals_tan.sum().clamp_min(_EPS_EIG)
            r_m = (
                int(
                    torch.searchsorted(
                        cum_ev,
                        torch.tensor(self.tau, dtype=torch.float64, device=evals.device),
                    ).item()
                )
                + 1
            )
            r_m = max(1, min(r_m, cluster_r_max))

            c_m = evecs_tan[:, :r_m].contiguous()             # [d, r_m]
            lambdas_m = evals_tan[:r_m].contiguous()          # [r_m]
            sigma2_m = evals_tan[r_m:eff_dim].mean().clamp_min(_EPS_EIG)

            cluster_model = TangentClusterModel(
                mu=mu_m.to(dtype=torch.float32),
                v_bar=v_bar_64.to(dtype=torch.float32),
                C=c_m.to(dtype=torch.float32),
                lambdas=lambdas_m.to(dtype=torch.float32),
                sigma2=sigma2_m.to(dtype=torch.float32),
                rank=r_m,
                n_samples=n_m,
                weight=float(n_m) / float(n_samples),
                gamma=gamma_eff,
            )
            self.clusters_.append(cluster_model)

        if self.shrinkage == "oas":
            gammas_str = ", ".join(f"{c.gamma:.4f}" for c in self.clusters_)
            logging.info(
                f"LocalRiemannianManifold (M={m_eff}, OAS): per-cluster gamma_oas=[{gammas_str}]"
            )

        return self

    def _score_against_cluster(
        self,
        x_s: torch.Tensor,
        cluster: TangentClusterModel,
        mode: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute PPCA Mahalanobis energy (DIFS + DFFS), orthogonal residual, and
        negative log-likelihood for sphere-normalized points `x_s: [K, d]`
        against a single cluster `cluster`.
        """
        d_prime = self.feature_dim - 1
        v = sphere_log_map(x_s, cluster.mu)                # [K, d]
        delta = v - cluster.v_bar.unsqueeze(0)             # [K, d]

        z = delta @ cluster.C                              # [K, r_m]
        difs = ((z * z) / cluster.lambdas.unsqueeze(0)).sum(dim=-1)

        delta_norm_sq = (delta * delta).sum(dim=-1)
        z_norm_sq = (z * z).sum(dim=-1)
        orth_res_sq = (delta_norm_sq - z_norm_sq).clamp_min(0.0)
        dffs = orth_res_sq / cluster.sigma2

        mahal_sq = difs + dffs

        if mode == "ppca_mahalanobis":
            score = mahal_sq
        elif mode == "ppca_nll":
            log_det = (
                torch.log(cluster.lambdas).sum()
                + float(d_prime - cluster.rank) * torch.log(cluster.sigma2)
            )
            score = 0.5 * (mahal_sq + log_det)
        elif mode == "residual":
            score = orth_res_sq
        else:
            raise ValueError(
                f"Unknown scoring mode '{mode}'. "
                "Expected 'ppca_mahalanobis', 'ppca_nll', or 'residual'."
            )

        return score, difs, dffs

    def _score_dual_metric_cluster(
        self,
        x_s: torch.Tensor,
        cluster: TangentClusterModel,
        alpha: float,
        sigma_min2: float,
        sigma_power: float,
        dof_norm: bool,
        use_sigma_norm: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute tangent-space dual-metric anomaly score against a single cluster `m`:
            v'   = Log_{mu_m}(x_s) - v_bar_m
            z    = v' @ C_m
            dffs = ||v' - z @ C_m^T||_2^2
            difs = sum(z^2 / (lambdas_m + 1e-6))

        When `dof_norm=True` (default):
            dffs_term = dffs / ((d_prime - r_m) * (max(sigma2_m, sigma_min2) ** eff_power))
            difs_term = difs / max(r_m, 1)
            S_m       = dffs_term + alpha * difs_term

        When `dof_norm=False` (legacy mode):
            dffs_term = dffs / (max(sigma2_m, sigma_min2) ** eff_power)
            difs_term = difs
            S_m       = dffs_term + alpha * difs_term
        """
        if self.metric == "cone_euclidean":
            v_prime = x_s - cluster.v_bar.unsqueeze(0)                          # [K, d]
        else:
            v_prime = sphere_log_map(x_s, cluster.mu) - cluster.v_bar.unsqueeze(0)  # [K, d]
        z = v_prime @ cluster.C                                                 # [K, r_m]
        residual = v_prime - z @ cluster.C.T                                    # [K, d]
        dffs = (residual * residual).sum(dim=-1)                                # [K]
        difs = ((z * z) / (cluster.lambdas.unsqueeze(0) + 1e-6)).sum(dim=-1)    # [K]

        eff_power = 0.0 if (not use_sigma_norm) else float(sigma_power)
        sigma_floor = max(float(cluster.sigma2.item()), float(sigma_min2))
        sigma_denom = 1.0 if eff_power == 0.0 else (sigma_floor ** eff_power)

        if dof_norm:
            d_eff = self.feature_dim if self.metric == "cone_euclidean" else (self.feature_dim - 1)
            dffs_dof = float(max(d_eff - cluster.rank, 1))
            difs_dof = float(max(cluster.rank, 1))
            dffs_term = dffs / (dffs_dof * sigma_denom)
            difs_term = difs / difs_dof
        else:
            dffs_term = dffs / sigma_denom
            difs_term = difs

        score = dffs_term + float(alpha) * difs_term
        return score, dffs, difs, dffs_term, difs_term

    @staticmethod
    def _softmin_aggregate(
        s_topk: torch.Tensor,
        beta: float,
        scale_invariant: bool = False,
    ) -> torch.Tensor:
        """
        Numerically stable Soft-min aggregation across candidate clusters:
          - If beta <= 0 or K_c == 1:
                strict hard minimum `S_topk.min(dim=-1).values` (naturally ignores +inf).
          - If beta > 0:
                s0 = -(1 / eff_beta) * (logsumexp(-eff_beta * S_topk, dim=-1) - log(K_valid))
            computed via max-shift `S_min` in float64 to guarantee zero overflow/underflow
            and safe handling of `+inf` masked opposite-hemisphere clusters.
        """
        k_c = s_topk.shape[-1]
        if beta <= 0.0 or k_c == 1:
            return s_topk.min(dim=-1).values

        s64 = s_topk.to(dtype=torch.float64)
        finite_mask = torch.isfinite(s64)
        s_min = s64.min(dim=-1, keepdim=True).values
        eff_beta = float(beta)
        if scale_invariant:
            med_scale = float(torch.median(s_min.squeeze(-1)).clamp_min(1e-12).item())
            eff_beta = eff_beta / med_scale
        shifted = torch.where(
            finite_mask,
            -eff_beta * (s64 - s_min),
            torch.full_like(s64, float("-inf")),
        )
        k_valid = finite_mask.sum(dim=-1).clamp_min(1).to(dtype=torch.float64)
        lse = torch.logsumexp(shifted, dim=-1) - torch.log(k_valid)
        s0 = s_min.squeeze(-1) - lse / eff_beta
        return s0.to(dtype=s_topk.dtype)

    @torch.no_grad()
    def score(
        self,
        X_test: Union[torch.Tensor, np.ndarray],
        k_c: Optional[int] = None,
        alpha: float = 0.1,
        beta: float = 1.0,
        sigma_min2: float = 1e-6,
        sigma_power: float = 1.0,
        dof_norm: bool = True,
        use_sigma_norm: bool = True,
        scale_invariant_softmin: bool = False,
        grid_size: Optional[Tuple[int, int]] = None,
        mode: str = "dual_metric",
        assignment: str = "nearest",
        return_components: bool = False,
    ) -> Union[torch.Tensor, np.ndarray, Dict[str, Union[torch.Tensor, np.ndarray]]]:
        """
        Compute tangent-space anomaly scores for debiased test patch features.

        Default mode (`mode="dual_metric"`) implements Top-K_c nearest-cluster
        DOF-normalized dual-metric (DFFS + alpha * DIFS) scoring with Soft-min:
          1. L2-normalize `X_test` onto unit hypersphere `X_s`.
          2. Select Top-`k_c` (default `min(2, M)`) closest clusters by cosine similarity.
          3. Compute per-cluster `dffs_term + alpha * difs_term` with optional DOF
             normalization (`dof_norm=True`) and variance power (`sigma_power`).
          4. Aggregate via Soft-min (`beta > 0`) or hard-min (`beta <= 0`).

        Args:
            X_test: Debiased test features of shape `[P, d]` (or `[..., d]`).
            k_c: Number of closest candidate clusters per patch. Defaults to `min(2, M)`.
            alpha: Weight on in-manifold Mahalanobis distance (DIFS). `0.0` = pure DFFS.
            beta: Soft-min inverse temperature. `beta <= 0` uses exact hard min.
            sigma_min2: Floor for residual noise variance `sigma2_m` (default `1e-6`).
            sigma_power: Exponent on `max(sigma2_m, sigma_min2)` (`0.0`, `0.5`, or `1.0`).
            dof_norm: Normalize DFFS by `(d' - r_m)` and DIFS by `r_m` (default `True`).
            use_sigma_norm: Legacy override; False forces effective `sigma_power=0.0`.
            grid_size: Optional `(h, w)` to reshape `[P]` output into `[h, w]`.
            mode: `'dual_metric'` (default), `'ppca_mahalanobis'`, `'ppca_nll'`, or `'residual'`.
            assignment: Used only by legacy modes (`'nearest'` or `'min'`).
            return_components: If True, return dict with score & diagnostic components.

        Returns:
            Anomaly score tensor/array of shape `[h, w]` (if `grid_size` is given) or
            `X_test.shape[:-1]` (e.g. `[P]` for `[P, d]` input).
        """
        if not self.is_fitted:
            raise RuntimeError("LocalRiemannianManifold must be fitted before scoring.")

        is_numpy = isinstance(X_test, np.ndarray)
        x_t = torch.from_numpy(X_test) if is_numpy else X_test
        if x_t.shape[-1] != self.feature_dim:
            raise ValueError(
                f"Feature dim mismatch: expected d={self.feature_dim}, got {x_t.shape[-1]}"
            )

        leading_shape = x_t.shape[:-1]
        x_flat = x_t.reshape(-1, self.feature_dim).to(
            device=self.device, dtype=torch.float32
        )
        x_s = normalize_sphere(x_flat)
        x_score_in = x_flat if self.metric == "cone_euclidean" else x_s
        n_q = x_s.shape[0]
        m_eff = len(self.clusters_)

        if grid_size is not None:
            gh, gw = int(grid_size[0]), int(grid_size[1])
            if n_q == gh * gw:
                out_shape = (gh, gw)
            elif n_q % (gh * gw) == 0:
                out_shape = (n_q // (gh * gw), gh, gw)
            else:
                raise ValueError(
                    f"Cannot reshape P={n_q} scores to grid_size={(gh, gw)}."
                )
        else:
            out_shape = leading_shape

        if mode == "dual_metric":
            use_all_clusters = k_c is not None and (int(k_c) <= 0 or int(k_c) >= m_eff)
            k_eff = (
                m_eff
                if use_all_clusters
                else (min(2, m_eff) if k_c is None else min(max(1, int(k_c)), m_eff))
            )
            cos_sim = x_s @ self.centroids_.T  # [P, M]

            if use_all_clusters:
                # Exact all-cluster evaluation with hemisphere antipodal guard (cos_sim > 0).
                # Clusters in the opposite hemisphere stay +inf; always keep each patch's
                # nearest cluster active so every patch is guaranteed at least one finite score.
                nearest_idx = cos_sim.argmax(dim=-1)  # [P]
                s_topk = torch.full(
                    (n_q, m_eff), float("inf"), dtype=torch.float32, device=self.device
                )
                topk_idx = (
                    torch.arange(m_eff, device=self.device)
                    .unsqueeze(0)
                    .expand(n_q, m_eff)
                )
                dffs_topk = (
                    torch.full(
                        (n_q, m_eff), float("inf"), dtype=torch.float32, device=self.device
                    )
                    if return_components
                    else None
                )
                difs_topk = (
                    torch.full(
                        (n_q, m_eff), float("inf"), dtype=torch.float32, device=self.device
                    )
                    if return_components
                    else None
                )
                dffs_term_topk = (
                    torch.full(
                        (n_q, m_eff), float("inf"), dtype=torch.float32, device=self.device
                    )
                    if return_components
                    else None
                )
                difs_term_topk = (
                    torch.full(
                        (n_q, m_eff), float("inf"), dtype=torch.float32, device=self.device
                    )
                    if return_components
                    else None
                )

                for m in range(m_eff):
                    hemi_mask = (cos_sim[:, m] > 0.0) | (nearest_idx == m)
                    p_idx = torch.nonzero(hemi_mask, as_tuple=False).squeeze(-1)
                    if p_idx.numel() == 0:
                        continue
                    s_m, dffs_m, difs_m, dffs_t_m, difs_t_m = (
                        self._score_dual_metric_cluster(
                            x_score_in[p_idx],
                            self.clusters_[m],
                            alpha=alpha,
                            sigma_min2=sigma_min2,
                            sigma_power=sigma_power,
                            dof_norm=dof_norm,
                            use_sigma_norm=use_sigma_norm,
                        )
                    )
                    s_topk[p_idx, m] = s_m
                    if return_components:
                        dffs_topk[p_idx, m] = dffs_m
                        difs_topk[p_idx, m] = difs_m
                        dffs_term_topk[p_idx, m] = dffs_t_m
                        difs_term_topk[p_idx, m] = difs_t_m
            else:
                _, topk_idx = torch.topk(
                    cos_sim, k=k_eff, dim=-1, largest=True, sorted=True
                )  # [P, K_c]

                s_topk = torch.empty(
                    (n_q, k_eff), dtype=torch.float32, device=self.device
                )
                dffs_topk = (
                    torch.empty((n_q, k_eff), dtype=torch.float32, device=self.device)
                    if return_components
                    else None
                )
                difs_topk = (
                    torch.empty((n_q, k_eff), dtype=torch.float32, device=self.device)
                    if return_components
                    else None
                )
                dffs_term_topk = (
                    torch.empty((n_q, k_eff), dtype=torch.float32, device=self.device)
                    if return_components
                    else None
                )
                difs_term_topk = (
                    torch.empty((n_q, k_eff), dtype=torch.float32, device=self.device)
                    if return_components
                    else None
                )

                for m in range(m_eff):
                    pos = torch.nonzero(topk_idx == m, as_tuple=False)
                    if pos.numel() == 0:
                        continue
                    p_idx = pos[:, 0]
                    slot_idx = pos[:, 1]
                    s_m, dffs_m, difs_m, dffs_t_m, difs_t_m = (
                        self._score_dual_metric_cluster(
                            x_score_in[p_idx],
                            self.clusters_[m],
                            alpha=alpha,
                            sigma_min2=sigma_min2,
                            sigma_power=sigma_power,
                            dof_norm=dof_norm,
                            use_sigma_norm=use_sigma_norm,
                        )
                    )
                    s_topk[p_idx, slot_idx] = s_m
                    if return_components:
                        dffs_topk[p_idx, slot_idx] = dffs_m
                        difs_topk[p_idx, slot_idx] = difs_m
                        dffs_term_topk[p_idx, slot_idx] = dffs_t_m
                        difs_term_topk[p_idx, slot_idx] = difs_t_m

            scores = self._softmin_aggregate(
                s_topk, beta=beta, scale_invariant=scale_invariant_softmin
            )
            scores_out = scores.reshape(out_shape)

            if not return_components:
                return scores_out.cpu().numpy() if is_numpy else scores_out

            best_slot = s_topk.argmin(dim=-1)
            row_idx = torch.arange(n_q, device=self.device)
            out = {
                "score": scores_out,
                "s_topk": s_topk.reshape(*out_shape, k_eff),
                "topk_cluster_ids": topk_idx.reshape(*out_shape, k_eff),
                "dffs": dffs_topk[row_idx, best_slot].reshape(out_shape),
                "difs": difs_topk[row_idx, best_slot].reshape(out_shape),
                "dffs_term": dffs_term_topk[row_idx, best_slot].reshape(out_shape),
                "difs_term": difs_term_topk[row_idx, best_slot].reshape(out_shape),
            }
            if is_numpy:
                return {k: v.cpu().numpy() for k, v in out.items()}
            return out

        # Legacy diagnostic scoring modes
        if assignment == "nearest":
            cluster_ids = (x_s @ self.centroids_.T).argmax(dim=1)
            scores = torch.empty(n_q, dtype=torch.float32, device=self.device)
            difs_all = torch.empty(n_q, dtype=torch.float32, device=self.device)
            dffs_all = torch.empty(n_q, dtype=torch.float32, device=self.device)

            for m in range(m_eff):
                mask_m = cluster_ids == m
                if not bool(mask_m.any().item()):
                    continue
                s_m, difs_m, dffs_m = self._score_against_cluster(
                    x_s[mask_m], self.clusters_[m], mode=mode
                )
                scores[mask_m] = s_m
                difs_all[mask_m] = difs_m
                dffs_all[mask_m] = dffs_m
        elif assignment == "min":
            score_mat = torch.empty((n_q, m_eff), dtype=torch.float32, device=self.device)
            difs_mat = torch.empty((n_q, m_eff), dtype=torch.float32, device=self.device)
            dffs_mat = torch.empty((n_q, m_eff), dtype=torch.float32, device=self.device)
            for m in range(m_eff):
                s_m, difs_m, dffs_m = self._score_against_cluster(
                    x_s, self.clusters_[m], mode=mode
                )
                score_mat[:, m] = s_m
                difs_mat[:, m] = difs_m
                dffs_mat[:, m] = dffs_m
            scores, cluster_ids = score_mat.min(dim=1)
            row_idx = torch.arange(n_q, device=self.device)
            difs_all = difs_mat[row_idx, cluster_ids]
            dffs_all = dffs_mat[row_idx, cluster_ids]
        else:
            raise ValueError(
                f"Unknown assignment '{assignment}'. Expected 'nearest' or 'min'."
            )

        scores_out = scores.reshape(out_shape)
        if not return_components:
            return scores_out.cpu().numpy() if is_numpy else scores_out

        out = {
            "score": scores_out,
            "difs": difs_all.reshape(out_shape),
            "dffs": dffs_all.reshape(out_shape),
            "cluster_ids": cluster_ids.reshape(out_shape),
        }
        if is_numpy:
            return {k: v.cpu().numpy() for k, v in out.items()}
        return out

    def memory_footprint_mb(self) -> float:
        """Return total memory footprint (in MB) of stored parameters for this category."""
        if not self.is_fitted:
            return 0.0
        total_bytes = self.centroids_.numel() * self.centroids_.element_size()
        for cluster in self.clusters_:
            total_bytes += cluster.nbytes()
        return float(total_bytes) / (1024.0 * 1024.0)

    def to(self, device: Union[str, torch.device]) -> "LocalRiemannianManifold":
        """Move fitted manifold parameters to a target device."""
        dev = torch.device(device)
        self.device = dev
        if self.centroids_ is not None:
            self.centroids_ = self.centroids_.to(dev)
        self.clusters_ = [c.to(dev) for c in self.clusters_]
        if self.labels_ is not None:
            self.labels_ = self.labels_.to(dev)
        return self
