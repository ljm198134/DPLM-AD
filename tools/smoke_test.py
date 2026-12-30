"""Exercise the paper head with synthetic patch features. No files or weights required."""
import numpy as np
import torch

from lrm_ad.debiasing import OrthogonalPositionDebiaser
from lrm_ad.diffusion import EdgePreservingGraphDiffusion
from scripts.run_paper_main_5seed import run_ours_lrm_ad


def main():
    torch.manual_seed(0)
    # Tiny stand-ins for probe, normal and query embeddings. No benchmark data.
    probes = torch.randn(12, 8, 8, 48)
    train = torch.randn(4 * 8 * 8, 48).numpy()
    query = torch.randn(2, 8, 8, 48)
    projection = OrthogonalPositionDebiaser(position_rank=8).fit_from_features(probes)
    diffusion = EdgePreservingGraphDiffusion(w_g=5, tau_g=0.1, num_steps=3, eta=0.5, rho=1.0)
    maps, scores, *_ = run_ours_lrm_ad(
        train, query, projection, diffusion, n_clusters=12, tau=0.95,
        r_max=16, seed=0, image_res=128, device=torch.device("cpu")
    )
    if np.shape(maps) != (2, 128, 128) or not np.isfinite(maps).all():
        raise RuntimeError("Unexpected pixel map")
    if len(scores) != 2 or not np.isfinite(scores).all():
        raise RuntimeError("Invalid image scores")
    print("CPU smoke test passed: projection, local OAS PCA, residuals, diffusion and image scores.")


if __name__ == "__main__":
    main()
