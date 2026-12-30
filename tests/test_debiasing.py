"""Unit tests for LRM-AD offline low-frequency probe generation, orthogonal position debiasing,
and DINOv3 FeatureExtractor extensions.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from lrm_ad.debiasing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_PROBES,
    OrthogonalPositionDebiaser,
    generate_probe_images,
)
from src.subspacead.core.extractor import (
    DINOV3_DEFAULT_LAYERS,
    FeatureExtractor,
    get_default_layers,
)


class _MockDINOv3Block(nn.Module):
    """Lightweight deterministic transformer-like block for offline unit testing."""

    def __init__(self, dim: int, scale: float):
        super().__init__()
        self.linear = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(dim) * scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.linear(x)


class _MockDINOv3ViT(nn.Module):
    """Minimal ViT-like module mimicking DINOv3 patch16 + 4 register tokens + intermediate blocks."""

    def __init__(
        self,
        depth: int = 12,
        embed_dim: int = 64,
        patch_size: int = 16,
        num_reg_tokens: int = 4,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_reg_tokens = num_reg_tokens
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.blocks = nn.ModuleList(
            [_MockDINOv3Block(embed_dim, scale=1.0 + 0.05 * i) for i in range(depth)]
        )
        # Deterministic 2D positional bias injected into patch embeddings
        torch.manual_seed(1234)
        self.register_buffer("pos_proj", torch.randn(4, embed_dim))

    def _encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        h_p, w_p = h // self.patch_size, w // self.patch_size
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, P, D]

        # Inject low-rank positional signal mimicking RoPE/pos-emb bias
        gy = torch.linspace(-1.0, 1.0, steps=h_p, device=x.device)
        gx = torch.linspace(-1.0, 1.0, steps=w_p, device=x.device)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        coords = torch.stack([xx, yy, xx * xx, yy * yy], dim=-1).reshape(1, h_p * w_p, 4)
        pos_signal = coords @ self.pos_proj  # [1, P, D]
        patches = patches + 2.0 * pos_signal

        prefix = torch.zeros(
            b, 1 + self.num_reg_tokens, self.embed_dim, device=x.device, dtype=x.dtype
        )
        return torch.cat([prefix, patches], dim=1)

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n,
        reshape: bool = True,
        return_class_token: bool = False,
        norm: bool = True,
    ):
        _, _, h, w = x.shape
        h_p, w_p = h // self.patch_size, w // self.patch_size
        target_set = set(n)
        tokens = self._encode_tokens(x)
        outputs = {}
        for idx, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if idx in target_set:
                patch_toks = tokens[:, 1 + self.num_reg_tokens :, :]
                if reshape:
                    out = patch_toks.transpose(1, 2).reshape(
                        x.shape[0], self.embed_dim, h_p, w_p
                    )
                else:
                    out = patch_toks
                outputs[idx] = out
        return [outputs[idx] for idx in n]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self._encode_tokens(x)
        for blk in self.blocks:
            tokens = blk(tokens)
        return tokens


def test_generate_probe_images_shape_determinism_and_distribution():
    h, w = 128, 160
    probes_1 = generate_probe_images((h, w), seed=42)
    probes_2 = generate_probe_images((h, w), seed=42)
    probes_diff_seed = generate_probe_images((h, w), seed=99)

    assert isinstance(probes_1, torch.Tensor)
    assert probes_1.shape == (NUM_PROBES, 3, h, w)
    assert probes_1.dtype == torch.float32
    assert torch.isfinite(probes_1).all()
    assert torch.equal(probes_1, probes_2)
    # First 9 probes (solid + linear + radial) are deterministic; last 3 (noise) vary with seed
    assert torch.equal(probes_1[:9], probes_diff_seed[:9])
    assert not torch.equal(probes_1[9:], probes_diff_seed[9:])

    # Verify normalized distribution matches ImageNet normalization of [0, 1] images
    raw = generate_probe_images((h, w), seed=42, normalize=False)
    assert raw.min().item() >= 0.0 - 1e-6
    assert raw.max().item() <= 1.0 + 1e-6
    mean_t = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    expected_norm = (raw - mean_t) / std_t
    assert torch.max(torch.abs(probes_1 - expected_norm)).item() < 1e-6

    # Check PIL export
    pil_probes = generate_probe_images((h, w), seed=42, return_pil=True)
    assert len(pil_probes) == NUM_PROBES
    assert all(isinstance(im, Image.Image) and im.size == (w, h) for im in pil_probes)


@pytest.mark.parametrize("s", [1, 4, 16, 32])
@pytest.mark.parametrize("input_dtype", [torch.float64, torch.float32])
def test_debiaser_orthonormality_and_isometry(s: int, input_dtype: torch.dtype):
    """
    Core mathematical verification:
      1. max |B_perp^T B_perp - I_d| < 1e-5
      2. Isometry: | ||F @ B_perp||_2 - ||F - (F @ B) @ B^T||_2 | < 1e-5 per row
      3. No NaN / Inf in outputs or basis matrices
    """
    torch.manual_seed(2026)
    n_probe_tokens = 256
    dim = 96
    f_probe = torch.randn(n_probe_tokens, dim, dtype=torch.float32)

    debiaser = OrthogonalPositionDebiaser(position_rank=s)
    debiaser.fit_from_features(f_probe)

    d = dim - s
    assert debiaser.B.shape == (dim, s)
    assert debiaser.B_perp.shape == (dim, d)
    assert torch.isfinite(debiaser.B).all()
    assert torch.isfinite(debiaser.B_perp).all()

    # Assertion 1: B_perp^T @ B_perp == I_d within 1e-5
    gram = debiaser.B_perp.T @ debiaser.B_perp
    eye_d = torch.eye(d, dtype=torch.float64)
    ortho_err = torch.max(torch.abs(gram - eye_d)).item()
    assert ortho_err < 1e-5, f"Orthonormality error too high: {ortho_err}"

    # Also verify cross-orthogonality B^T @ B_perp == 0
    cross_err = torch.max(torch.abs(debiaser.B.T @ debiaser.B_perp)).item()
    assert cross_err < 1e-5, f"Cross-orthogonality error too high: {cross_err}"

    # Assertion 2: Isometry ||F @ B_perp||_2 == ||F - (F @ B) @ B^T||_2
    f_rand = torch.randn(128, dim, dtype=input_dtype)
    f_debiased, f_raw_out = debiaser.transform(f_rand)

    assert f_debiased.shape == (128, d)
    assert f_debiased.dtype == input_dtype
    assert torch.equal(f_raw_out, f_rand)
    assert torch.isfinite(f_debiased).all()

    norm_debiased = torch.linalg.norm(f_debiased.to(torch.float64), dim=1)
    f64 = f_rand.to(torch.float64)
    f_proj_comp = f64 - (f64 @ debiaser.B) @ debiaser.B.T
    norm_proj_comp = torch.linalg.norm(f_proj_comp, dim=1)

    max_iso_err = torch.max(torch.abs(norm_debiased - norm_proj_comp)).item()
    assert max_iso_err < 1e-5, f"Isometry max row error too high: {max_iso_err}"


def test_debiaser_zero_rank_identity_and_no_nan():
    """Assertion 3: When s=0, B_perp is I_D and transform output equals original features."""
    torch.manual_seed(7)
    dim = 64
    f_probe = torch.randn(120, dim, dtype=torch.float32)

    debiaser = OrthogonalPositionDebiaser(position_rank=0)
    debiaser.fit_from_features(f_probe)

    assert debiaser.B.shape == (dim, 0)
    assert debiaser.B_perp.shape == (dim, dim)
    assert torch.equal(debiaser.B_perp, torch.eye(dim, dtype=torch.float64))

    gram_err = torch.max(
        torch.abs(debiaser.B_perp.T @ debiaser.B_perp - torch.eye(dim, dtype=torch.float64))
    ).item()
    assert gram_err < 1e-5

    # Torch Tensor input
    f_rand = torch.randn(50, dim, dtype=torch.float32)
    f_debiased, f_raw_out = debiaser.transform(f_rand)
    assert torch.isfinite(f_debiased).all()
    assert torch.equal(f_debiased, f_rand)
    assert torch.equal(f_raw_out, f_rand)

    # NumPy ndarray input
    f_np = f_rand.numpy()
    f_deb_np, f_raw_np = debiaser.transform(f_np)
    assert np.isfinite(f_deb_np).all()
    assert np.array_equal(f_deb_np, f_np)
    assert np.array_equal(f_raw_np, f_np)


def test_dinov3_extractor_default_layers_end_to_end_and_disk_cache(tmp_path: Path):
    """
    End-to-end test covering:
      - Default DINOv3 layer presets for ViT-B/16 and ViT-L/16
      - FeatureExtractor mean aggregation producing F_raw: [P, D]
      - OrthogonalPositionDebiaser.fit(...) with probe extraction + disk caching
      - All 3 numerical assertions on end-to-end features
    """
    assert get_default_layers("dinov3_vitb16") == [5, 6, 7, 8]
    assert get_default_layers("dinov3_vitl16") == [13, 14, 15, 16, 17, 18, 19]
    assert DINOV3_DEFAULT_LAYERS["dinov3_vitb16"] == [5, 6, 7, 8]
    assert DINOV3_DEFAULT_LAYERS["dinov3_vitl16"] == [13, 14, 15, 16, 17, 18, 19]

    mock_vit = _MockDINOv3ViT(depth=12, embed_dim=64, patch_size=16, num_reg_tokens=4)
    extractor = FeatureExtractor(
        model_ckpt="dinov3_vitb16",
        custom_model=mock_vit,
        device="cpu",
    )

    res = (128, 128)  # 8 x 8 = 64 patches
    expected_p = (128 // 16) * (128 // 16)
    dummy_img = Image.fromarray(
        np.random.default_rng(0).integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    )
    f_raw = extractor.extract_patch_features(dummy_img, res=res)
    assert f_raw.shape == (expected_p, 64)
    assert torch.isfinite(f_raw).all()

    # Fit debiaser and verify cache creation + reload
    s = 4
    cache_dir = tmp_path / "debias_cache"
    debiaser = OrthogonalPositionDebiaser(
        position_rank=s, cache_dir=cache_dir, probe_seed=42, batch_size=4
    )
    debiaser.fit(extractor=extractor, resolution=res)

    cache_path = debiaser.get_cache_path(
        backbone=extractor.backbone_id,
        resolution=res,
        layers=extractor.default_layers,
        position_rank=s,
    )
    assert cache_path is not None and cache_path.exists()

    # Verify orthonormality & isometry on real extractor output
    d = 64 - s
    ortho_err = torch.max(
        torch.abs(debiaser.B_perp.T @ debiaser.B_perp - torch.eye(d, dtype=torch.float64))
    ).item()
    assert ortho_err < 1e-5

    f_debiased, f_raw_ret = debiaser.transform(f_raw)
    assert f_debiased.shape == (expected_p, d)
    assert torch.equal(f_raw_ret, f_raw)
    assert torch.isfinite(f_debiased).all()

    f64 = f_raw.to(torch.float64)
    norm_deb = torch.linalg.norm(f_debiased.to(torch.float64), dim=1)
    norm_comp = torch.linalg.norm(f64 - (f64 @ debiaser.B) @ debiaser.B.T, dim=1)
    assert torch.max(torch.abs(norm_deb - norm_comp)).item() < 1e-5

    # Reload from disk cache without re-running probe forward pass
    debiaser_cached = OrthogonalPositionDebiaser(
        position_rank=s, cache_dir=cache_dir, probe_seed=42
    )
    debiaser_cached.fit(extractor=extractor, resolution=res, force_recompute=False)
    assert torch.equal(debiaser_cached.B_perp, debiaser.B_perp)
    assert torch.equal(debiaser_cached.B, debiaser.B)


def test_debiaser_handles_small_n_less_than_d():
    """Verify full-rank orthogonal complement holds even when N_probe < D."""
    torch.manual_seed(11)
    f_probe = torch.randn(20, 48, dtype=torch.float64)
    s = 6
    debiaser = OrthogonalPositionDebiaser(position_rank=s).fit_from_features(f_probe)
    d = 48 - s
    assert debiaser.B.shape == (48, s)
    assert debiaser.B_perp.shape == (48, d)
    ortho_err = torch.max(
        torch.abs(debiaser.B_perp.T @ debiaser.B_perp - torch.eye(d, dtype=torch.float64))
    ).item()
    assert ortho_err < 1e-5

    f_rand = torch.randn(32, 48, dtype=torch.float64)
    f_deb, _ = debiaser.transform(f_rand)
    norm_deb = torch.linalg.norm(f_deb, dim=1)
    norm_comp = torch.linalg.norm(f_rand - (f_rand @ debiaser.B) @ debiaser.B.T, dim=1)
    assert torch.max(torch.abs(norm_deb - norm_comp)).item() < 1e-5
