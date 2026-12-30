# Adapted for the DPLM-AD research release from SubspaceAD (Apache-2.0). See THIRD_PARTY.md.
import argparse
from typing import List, Union


def parse_layer_indices(arg_str: Union[str, List[str], List[int]]) -> List[int]:
    """
    Parses layer indices from either:
      - comma-separated string, e.g. '-12,-13,-14' or '5,6,7,8'
      - whitespace-separated string, e.g. '5 6 7 8'
      - list of strings/ints, e.g. ['5', '6', '7', '8'] or [5, 6, 7, 8]
    """
    if isinstance(arg_str, (list, tuple)):
        tokens = []
        for item in arg_str:
            for part in str(item).replace(",", " ").split():
                if part.strip():
                    tokens.append(int(part.strip()))
        return tokens
    return [int(x.strip()) for x in str(arg_str).replace(",", " ").split() if x.strip()]


def parse_grouped_layers(arg_str: str):
    """Parses grouped layer indices from format like '-1,-2:-3,-4'."""
    if not arg_str:
        return []
    return [parse_layer_indices(group) for group in arg_str.split(":")]


def get_args():
    """Parses and returns command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Unified Anomaly Detection Benchmark Framework (SubspaceAD & LRM-AD)"
    )
    data_group = parser.add_argument_group("Dataset Arguments")
    model_group = parser.add_argument_group("Model & Feature Extraction Arguments")
    aug_group = parser.add_argument_group("Augmentation Arguments (for k-shot)")
    pca_group = parser.add_argument_group("Anomaly Detection (PCA) Arguments")
    lrm_group = parser.add_argument_group("LRM-AD Arguments")
    score_group = parser.add_argument_group("Scoring & Evaluation Arguments")
    mask_group = parser.add_argument_group("Background Removal (Saliency) Arguments")
    specular_group = parser.add_argument_group("Specular Reflection Filter Arguments")
    log_group = parser.add_argument_group("Logistics")

    data_group.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducibility."
    )
    data_group.add_argument(
        "--dataset_name",
        type=str,
        required=True,
        choices=["mvtec_ad", "mvtec_ad2", "mvtec_loco", "visa"],
        help="Name of the dataset to use.",
    )
    data_group.add_argument(
        "--dataset_path", type=str, required=True, help="Root path to the dataset."
    )
    data_group.add_argument(
        "--categories",
        type=str,
        nargs="+",
        default=None,
        help="Specify categories to run, e.g., 'bottle screw'. If None, runs all.",
    )

    model_group.add_argument(
        "--method",
        type=str,
        default="subspace_ad",
        choices=["subspace_ad", "lrm_ad"],
        help="Anomaly detection method: original 'subspace_ad' (default) or 'lrm_ad'.",
    )
    model_group.add_argument(
        "--model_ckpt",
        type=str,
        default="facebook/dinov2-with-registers-large",
        help="HuggingFace/timm/torch.hub model checkpoint for feature extraction.",
    )
    model_group.add_argument(
        "--backbone",
        type=str,
        default=None,
        help="Backbone identifier (alias overriding --model_ckpt). Supports DINOv2 & DINOv3 (e.g., dinov3_vitb16, dinov3_vitl16).",
    )
    model_group.add_argument(
        "--backbone_backend",
        type=str,
        default="auto",
        choices=["auto", "hf", "timm", "torch_hub"],
        help="Explicit backend for loading the backbone (default: auto).",
    )
    model_group.add_argument(
        "--weights_path",
        type=str,
        default=None,
        help="Optional local weight file path (.pth/.pt/.safetensors) for DINOv3.",
    )
    model_group.add_argument(
        "--hub_repo_dir",
        type=str,
        default=None,
        help="Optional local torch.hub repo directory for DINOv3.",
    )
    model_group.add_argument(
        "--image_res", type=int, default=256, help="Image resolution for the model."
    )
    model_group.add_argument(
        "--patch_size",
        type=int,
        default=None,
        help="Size of the square patches. If None, process in full resolution.",
    )
    model_group.add_argument(
        "--patch_overlap",
        type=float,
        default=0.0,
        help="Overlap ratio between patches.",
    )
    model_group.add_argument(
        "--batch_size", type=int, default=1, help="Batch size for feature extraction."
    )
    model_group.add_argument(
        "--k_shot",
        type=int,
        default=None,
        help="Number of 'good' training images to use (k-shot). If None, all are used.",
    )
    model_group.add_argument(
        "--agg_method",
        type=str,
        default="mean",
        choices=["concat", "mean", "group"],
        help="Feature aggregation method across layers.",
    )
    model_group.add_argument(
        "--layers",
        type=str,
        nargs="+",
        default=None,
        help="Intermediate layer indices: comma-separated (e.g. '-12,-13,-14') or space-separated (e.g. 5 6 7 8).",
    )
    model_group.add_argument(
        "--grouped_layers",
        type=str,
        default=None,
        help="Layer groups for 'group' agg. Format: '-1,-2:-3,-4'.",
    )
    model_group.add_argument(
        "--docrop",
        action="store_true",
        help="Apply center cropping during preprocessing.",
    )
    model_group.add_argument(
        "--use_clahe",
        action="store_true",
        help="Apply CLAHE to the images.",
    )

    aug_group.add_argument(
        "--aug_count",
        type=int,
        default=0,
        help="Number of augmented samples to generate per k-shot image. Only active if --k_shot is set.",
    )
    aug_group.add_argument(
        "--aug_list",
        type=str,
        nargs="+",
        default=["rotate"],
        help="List of augmentations to apply. Choices: hflip, vflip, rotate, color_jitter, affine.",
    )
    aug_group.add_argument(
        "--no_aug_categories",
        type=str,
        nargs="+",
        default=["transistor"],
        help="List of categories for which augmentations should be disabled.",
    )

    pca_group.add_argument(
        "--pca_dim",
        type=int,
        default=None,
        help="Number of principal components to keep. Overrides --pca_ev.",
    )
    pca_group.add_argument(
        "--pca_ev",
        type=float,
        default=0.99,
        help="Explained variance to retain for PCA. Used if --pca_dim is None.",
    )
    pca_group.add_argument(
        "--whiten", action="store_true", help="Apply whitening in PCA."
    )
    pca_group.add_argument(
        "--use_kernel_pca",
        action="store_true",
        help="Use Kernel PCA instead of standard PCA.",
    )
    pca_group.add_argument(
        "--kernel_pca_kernel",
        type=str,
        default="rbf",
        choices=["rbf", "linear", "poly", "sigmoid", "cosine"],
        help="Kernel to use for Kernel PCA.",
    )
    pca_group.add_argument(
        "--kernel_pca_gamma",
        type=float,
        default=None,
        help="Gamma for rbf, poly and sigmoid kernels. If None, it's set to 1/n_features.",
    )

    # --- LRM-AD specific hyperparameters ---
    lrm_group.add_argument(
        "--debias_rank",
        type=int,
        default=32,
        help="Orthogonal position debiasing truncation rank s (0 disables debiasing).",
    )
    lrm_group.add_argument(
        "--debias_cache_dir",
        type=str,
        default=".cache/lrm_ad/debiasing",
        help="Disk cache directory for B_perp debiasing basis ('none' to disable).",
    )
    lrm_group.add_argument(
        "--manifold_metric",
        type=str,
        default="cone_euclidean",
        choices=["cone_euclidean", "sphere"],
        help="Local chart geometry: 'cone_euclidean' (Spherical k-means++ cones + local Euclidean OAS PCA, default) or 'sphere' (unit hypersphere tangent space).",
    )
    lrm_group.add_argument(
        "--num_clusters",
        type=int,
        default=12,
        help="Number of spherical clusters M (1 degenerates to a single global subspace).",
    )
    lrm_group.add_argument(
        "--pca_tau",
        type=float,
        default=0.95,
        help="Cumulative explained variance threshold tau for local PCA.",
    )
    lrm_group.add_argument(
        "--r_max",
        type=int,
        default=192,
        help="Maximum number of local principal components r_max per cluster (bounded by min(n_m-2, d_eff-1)).",
    )
    lrm_group.add_argument(
        "--shrinkage",
        type=str,
        default="oas",
        help="Covariance shrinkage rate: 'oas' (default) or float in [0, 1].",
    )
    lrm_group.add_argument(
        "--difs_alpha",
        type=float,
        default=0.0,
        help="Weight alpha on in-manifold Mahalanobis distance DIFS (0.0 = pure DFFS, default).",
    )
    lrm_group.add_argument(
        "--top_k_clusters",
        type=int,
        default=12,
        help="Number of candidate clusters K_c used during inference scoring (-1 or >=M evaluates all clusters).",
    )
    lrm_group.add_argument(
        "--softmin_beta",
        type=float,
        default=0.0,
        help="Soft-min inverse temperature beta (<= 0 uses exact hard min, default).",
    )
    lrm_group.add_argument(
        "--sigma_min2",
        type=float,
        default=1e-6,
        help="Floor sigma_min^2 for residual variance normalization in DFFS (default 1e-6).",
    )
    lrm_group.add_argument(
        "--sigma_power",
        type=float,
        default=0.0,
        help="Variance normalization exponent on max(sigma2_m, sigma_min2): 0.0 (none, default), 0.5 (sqrt), 1.0 (PPCA).",
    )
    lrm_group.add_argument(
        "--dof_norm",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Normalize DFFS by (d_eff-r_m) and DIFS by r_m (default: False).",
    )
    lrm_group.add_argument(
        "--no_sigma_norm",
        action="store_true",
        help="Legacy alias forcing effective sigma_power=0.0.",
    )
    lrm_group.add_argument(
        "--post_smooth",
        type=str,
        default="manifold_diffusion",
        choices=["manifold_diffusion", "gaussian", "none"],
        help="Post-smoothing mode for LRM-AD anomaly maps.",
    )
    lrm_group.add_argument(
        "--diff_window",
        type=int,
        default=5,
        help="Local neighborhood window size w_g for edge-preserving diffusion.",
    )
    lrm_group.add_argument(
        "--diff_tau",
        type=float,
        default=0.1,
        help="Cosine affinity temperature tau_g for edge-preserving diffusion.",
    )
    lrm_group.add_argument(
        "--diff_eta",
        type=float,
        default=0.5,
        help="Mixing coefficient eta for edge-preserving diffusion.",
    )
    lrm_group.add_argument(
        "--diff_steps",
        type=int,
        default=3,
        help="Number of random-walk diffusion steps T.",
    )
    lrm_group.add_argument(
        "--tvar_rho",
        type=float,
        default=1.0,
        help="Top-rho%% tail percentage for TVaR image-level aggregation.",
    )

    score_group.add_argument(
        "--score_method",
        type=str,
        default="reconstruction",
        choices=["reconstruction", "mahalanobis", "cosine", "euclidean"],
        help="Anomaly scoring method (for subspace_ad).",
    )
    score_group.add_argument(
        "--drop_k",
        type=int,
        default=0,
        help="Number of initial principal components to drop during reconstruction scoring.",
    )
    score_group.add_argument(
        "--img_score_agg",
        type=str,
        default="mtop1p",
        choices=["max", "mean", "p99", "mtop5", "mtop1p"],
        help="Aggregation for image-level scores from pixel maps.",
    )
    score_group.add_argument(
        "--pro_integration_limit",
        type=float,
        default=0.3,
        help="Integration limit for AU-PRO calculation.",
    )
    mask_group.add_argument(
        "--bg_mask_method",
        type=str,
        default=None,
        choices=[None, "dino_saliency", "pca_normality"],
        help="Method to use for background masking.",
    )
    mask_group.add_argument(
        "--mask_threshold_method",
        type=str,
        default="percentile",
        choices=["percentile", "otsu"],
        help="How to binarize the saliency/normality map.",
    )
    mask_group.add_argument(
        "--percentile_threshold",
        type=float,
        default=0.15,
        help="Percentile threshold (0.0-1.0) for 'percentile' method.",
    )
    mask_group.add_argument(
        "--dino_saliency_layer",
        type=int,
        default=6,
        help="Which transformer layer's attention to use for 'dino_saliency' mask (0-indexed).",
    )
    specular_group.add_argument(
        "--use_specular_filter",
        action="store_true",
        help="Enable the specular reflection filter as a post-processing step.",
    )
    specular_group.add_argument(
        "--specular_tau",
        type=float,
        default=0.6,
        help="Binarization threshold for the specular mask.",
    )
    specular_group.add_argument(
        "--specular_size_threshold_factor",
        type=float,
        default=1.5,
        help="Size threshold factor for filtering specular anomalies.",
    )
    log_group.add_argument(
        "--outdir",
        type=str,
        default="./results_full_shot",
        help="Directory to save results, logs, and visualizations.",
    )
    log_group.add_argument(
        "--vis_count",
        type=int,
        default=0,
        help="Number of anomalous examples to visualize per category.",
    )
    log_group.add_argument(
        "--save_intro_overlays",
        action="store_true",
        help="Save clean overlay images for the introductory figure.",
    )
    log_group.add_argument(
        "--no_log_file",
        action="store_true",
        help="Do not save a log file to the output directory.",
    )
    log_group.add_argument(
        "--debug_limit",
        type=int,
        default=None,
        help="Run in debug mode on a subset of N images.",
    )
    log_group.add_argument(
        "--batched_zero_shot",
        action="store_true",
        help="Run in batched zero-shot mode, fitting on the test set.",
    )

    args = parser.parse_args()

    # Reconcile --backbone alias with --model_ckpt
    if args.backbone is not None:
        args.model_ckpt = args.backbone
    else:
        args.backbone = args.model_ckpt

    # Canonicalize --layers into a comma-separated string while preserving defaults
    if args.layers is None:
        from src.subspacead.core.extractor import get_default_layers

        dinov3_default = get_default_layers(args.model_ckpt)
        if dinov3_default is not None:
            args.layers = ",".join(str(x) for x in dinov3_default)
        else:
            args.layers = "-12,-13,-14,-15,-16,-17,-18"
    else:
        parsed_layers = parse_layer_indices(args.layers)
        args.layers = ",".join(str(x) for x in parsed_layers)

    return args
