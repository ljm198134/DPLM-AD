"""DPLM-AD components. The legacy lrm_ad module name is retained for reproducibility."""

from lrm_ad.debiasing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    OrthogonalPositionDebiaser,
    generate_probe_images,
)
from lrm_ad.diffusion import (
    EdgePreservingGraphDiffusion,
    edge_preserving_diffusion,
    tvar_image_score,
    upsample_anomaly_map,
)
from lrm_ad.manifold import (
    LocalRiemannianManifold,
    TangentClusterModel,
    compute_tangent_shrunk_covariance,
    normalize_sphere,
    sphere_log_map,
    spherical_kmeans_pp,
)
from lrm_ad.pipeline import (
    LRMADPipeline,
    estimate_pca_params_memory_mb,
    parse_shrinkage_arg,
)

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "OrthogonalPositionDebiaser",
    "generate_probe_images",
    "LocalRiemannianManifold",
    "TangentClusterModel",
    "compute_tangent_shrunk_covariance",
    "normalize_sphere",
    "sphere_log_map",
    "spherical_kmeans_pp",
    "EdgePreservingGraphDiffusion",
    "edge_preserving_diffusion",
    "upsample_anomaly_map",
    "tvar_image_score",
    "LRMADPipeline",
    "estimate_pca_params_memory_mb",
    "parse_shrinkage_arg",
]
