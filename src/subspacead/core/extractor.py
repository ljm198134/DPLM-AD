# Adapted for the DPLM-AD research release from SubspaceAD (Apache-2.0). See THIRD_PARTY.md.
import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# Default intermediate transformer block indices (0-indexed) for DINOv3 backbones.
DINOV3_DEFAULT_LAYERS = {
    "dinov3_vits16": [5, 6, 7, 8],
    "dinov3_vits16plus": [5, 6, 7, 8],
    "dinov3_vitb16": [5, 6, 7, 8],
    "dinov3_vitl16": [13, 14, 15, 16, 17, 18, 19],
    "dinov3_vith16plus": [17, 18, 19, 20, 21, 22, 23],
    "dinov3_vit7b16": [22, 23, 24, 25, 26, 27, 28],
}

# Mapping from canonical DINOv3 hub names to timm model identifiers.
DINOV3_TIMM_ALIASES = {
    "dinov3_vits16": "vit_small_patch16_dinov3.lvd1689m",
    "dinov3_vits16plus": "vit_small_plus_patch16_dinov3.lvd1689m",
    "dinov3_vitb16": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_vitl16": "vit_large_patch16_dinov3.lvd1689m",
    "dinov3_vith16plus": "vit_huge_plus_patch16_dinov3.lvd1689m",
    "dinov3_vit7b16": "vit_7b_patch16_dinov3.lvd1689m",
}

_LOCAL_WEIGHT_EXTS = (".pth", ".pt", ".bin", ".safetensors", ".ckpt")


def normalize_resolution(res: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Normalize an int or (H, W) sequence into an (H, W) tuple of positive ints."""
    if isinstance(res, int):
        h, w = res, res
    elif isinstance(res, (tuple, list)) and len(res) == 2:
        h, w = int(res[0]), int(res[1])
    else:
        raise ValueError(f"Resolution must be an int or (H, W) tuple, got: {res!r}")
    if h <= 0 or w <= 0:
        raise ValueError(f"Resolution dimensions must be positive, got: {(h, w)}")
    return h, w


def is_dinov3_model(model_ckpt: str) -> bool:
    """Return True if the checkpoint identifier refers to a DINOv3 backbone."""
    return "dinov3" in str(model_ckpt).lower()


def canonicalize_dinov3_arch(model_ckpt: str) -> Optional[str]:
    """Infer canonical DINOv3 architecture key (e.g. 'dinov3_vitb16') from a name or path."""
    lower = str(model_ckpt).lower()
    if "dinov3" not in lower:
        return None
    if "7b" in lower:
        return "dinov3_vit7b16"
    if "vith16" in lower or "huge" in lower:
        return "dinov3_vith16plus"
    if "vitl16" in lower or "large" in lower:
        return "dinov3_vitl16"
    if "vitb16" in lower or "base" in lower:
        return "dinov3_vitb16"
    if "vits16plus" in lower or "small_plus" in lower:
        return "dinov3_vits16plus"
    if "vits16" in lower or "small" in lower:
        return "dinov3_vits16"
    return None


def get_default_layers(model_ckpt: str) -> Optional[List[int]]:
    """Return recommended intermediate layer indices for known DINOv3 architectures."""
    arch = canonicalize_dinov3_arch(model_ckpt)
    if arch is not None and arch in DINOV3_DEFAULT_LAYERS:
        return list(DINOV3_DEFAULT_LAYERS[arch])
    return None


def _load_state_dict_file(weights_path: Union[str, Path]) -> dict:
    """Load a local checkpoint (.pth/.pt/.bin/.safetensors) into a flat state dict."""
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Local weight file not found: {path}")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        try:
            state = torch.load(str(path), map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(str(path), map_location="cpu")

    if isinstance(state, dict):
        for key in ("teacher", "model", "state_dict", "module"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
        # Strip common DDP / wrapper prefixes
        cleaned = {}
        for k, v in state.items():
            for prefix in ("module.", "backbone."):
                if k.startswith(prefix):
                    k = k[len(prefix) :]
            cleaned[k] = v
        state = cleaned
    return state


class FeatureExtractor:
    """
    Encapsulates the feature extraction model and logic.

    Backward-compatible with the original HuggingFace DINOv2 pipeline while
    supporting DINOv3 backbones (via HuggingFace, timm, torch.hub, local weight
    files, or an injected nn.Module) and custom intermediate layer aggregation.
    """

    def __init__(
        self,
        model_ckpt: str,
        backend: str = "auto",
        weights_path: Optional[Union[str, Path]] = None,
        hub_repo_dir: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        default_layers: Optional[Sequence[int]] = None,
        custom_model: Optional[torch.nn.Module] = None,
        patch_size: Optional[int] = None,
        num_register_tokens: Optional[int] = None,
        image_mean: Tuple[float, float, float] = IMAGENET_MEAN,
        image_std: Tuple[float, float, float] = IMAGENET_STD,
    ):
        self.model_ckpt = str(model_ckpt)
        self.weights_path = str(weights_path) if weights_path is not None else None
        self.hub_repo_dir = str(hub_repo_dir) if hub_repo_dir is not None else None
        self.device = torch.device(device) if device is not None else DEVICE
        self.is_dinov3 = is_dinov3_model(self.model_ckpt) or (
            self.weights_path is not None and is_dinov3_model(self.weights_path)
        )
        self.default_layers = (
            list(default_layers)
            if default_layers is not None
            else get_default_layers(self.model_ckpt)
        )
        self.processor = None
        self.image_mean = tuple(float(x) for x in image_mean)
        self.image_std = tuple(float(x) for x in image_std)
        self._explicit_patch_size = patch_size
        self._explicit_num_reg = num_register_tokens

        if custom_model is not None:
            self.backend = "custom"
            self.model = custom_model.eval().to(self.device)
            self._init_non_hf_metadata()
            logging.info(f"Initialized FeatureExtractor with custom model: {self.model_ckpt}")
            return

        resolved_backend = self._resolve_backend(backend)
        self.backend = resolved_backend

        if resolved_backend == "hf":
            self._load_hf_model()
        elif resolved_backend == "timm":
            self._load_timm_model()
        elif resolved_backend == "torch_hub":
            self._load_torch_hub_model()
        else:
            raise ValueError(
                f"Unsupported backend '{resolved_backend}'. "
                "Expected one of: 'auto', 'hf', 'timm', 'torch_hub'."
            )

    @property
    def backbone_id(self) -> str:
        """Canonical identifier for caching (includes local weights path if set)."""
        if self.weights_path:
            return f"{self.model_ckpt}::{Path(self.weights_path).name}"
        return self.model_ckpt

    def _resolve_backend(self, backend: str) -> str:
        if backend != "auto":
            return backend

        ckpt = self.model_ckpt
        if ckpt.startswith("timm:"):
            return "timm"
        if ckpt.startswith("torch_hub:"):
            return "torch_hub"
        if self.hub_repo_dir is not None:
            return "torch_hub"

        # Local HF checkpoint directory with config.json
        ckpt_path = Path(ckpt)
        if ckpt_path.is_dir() and (ckpt_path / "config.json").exists():
            return "hf"

        # Explicit local weight file (e.g., dinov3_vitb16_pretrain.pth)
        is_weight_file = ckpt_path.suffix.lower() in _LOCAL_WEIGHT_EXTS
        if is_weight_file or self.weights_path is not None:
            try:
                import timm  # noqa: F401

                return "timm"
            except ImportError:
                return "torch_hub"

        # Standard HuggingFace hub repo id (e.g., facebook/dinov2-with-registers-large)
        if "/" in ckpt and not ckpt.startswith("."):
            return "hf"

        # Bare DINOv3 architecture names (e.g., dinov3_vitb16, vit_base_patch16_dinov3)
        if self.is_dinov3:
            try:
                import timm  # noqa: F401

                return "timm"
            except ImportError:
                return "torch_hub"

        # Default fallback preserves original HuggingFace behavior
        return "hf"

    def _load_hf_model(self):
        from transformers import AutoImageProcessor, AutoModel

        logging.info(f"Loading feature extraction model (HF): {self.model_ckpt}...")
        self.processor = AutoImageProcessor.from_pretrained(self.model_ckpt)
        self.model = AutoModel.from_pretrained(self.model_ckpt).eval().to(self.device)
        self._hf_eager_attn_enabled = False

        if hasattr(self.processor, "image_mean") and self.processor.image_mean is not None:
            self.image_mean = tuple(float(x) for x in self.processor.image_mean)
        if hasattr(self.processor, "image_std") and self.processor.image_std is not None:
            self.image_std = tuple(float(x) for x in self.processor.image_std)

        cfg = self.model.config
        self.patch_size = (
            self._explicit_patch_size
            if self._explicit_patch_size is not None
            else int(getattr(cfg, "patch_size", 14))
        )
        self.num_register_tokens = (
            self._explicit_num_reg
            if self._explicit_num_reg is not None
            else int(getattr(cfg, "num_register_tokens", 0))
        )
        logging.info("Model loaded successfully.")

    def _load_timm_model(self):
        import timm

        raw_name = self.model_ckpt
        weights_file = self.weights_path
        if raw_name.startswith("timm:"):
            raw_name = raw_name[len("timm:") :]
        elif Path(raw_name).suffix.lower() in _LOCAL_WEIGHT_EXTS:
            weights_file = raw_name
            arch = canonicalize_dinov3_arch(raw_name)
            if arch is None:
                raise ValueError(
                    f"Cannot infer DINOv3 architecture from weight filename '{raw_name}'. "
                    "Pass model_ckpt='dinov3_vitb16' (or 'dinov3_vitl16') along with weights_path=..."
                )
            raw_name = arch

        timm_name = DINOV3_TIMM_ALIASES.get(raw_name, raw_name)
        pretrained = weights_file is None
        logging.info(
            f"Loading feature extraction model (timm): {timm_name} "
            f"(pretrained={pretrained}, weights_path={weights_file})..."
        )

        create_kwargs = {"pretrained": pretrained, "num_classes": 0}
        try:
            self.model = timm.create_model(
                timm_name, dynamic_img_size=True, **create_kwargs
            )
        except TypeError:
            self.model = timm.create_model(timm_name, **create_kwargs)

        if weights_file is not None:
            state = _load_state_dict_file(weights_file)
            missing, unexpected = self.model.load_state_dict(state, strict=False)
            logging.info(
                f"Loaded local weights from {weights_file} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})."
            )

        self.model = self.model.eval().to(self.device)

        data_cfg = getattr(self.model, "pretrained_cfg", None) or getattr(
            self.model, "default_cfg", None
        )
        if isinstance(data_cfg, dict):
            if "mean" in data_cfg and data_cfg["mean"] is not None:
                self.image_mean = tuple(float(x) for x in data_cfg["mean"])
            if "std" in data_cfg and data_cfg["std"] is not None:
                self.image_std = tuple(float(x) for x in data_cfg["std"])

        self._init_non_hf_metadata()
        logging.info("timm model loaded successfully.")

    def _load_torch_hub_model(self):
        raw_name = self.model_ckpt
        weights_file = self.weights_path
        if raw_name.startswith("torch_hub:"):
            raw_name = raw_name[len("torch_hub:") :]
        elif Path(raw_name).suffix.lower() in _LOCAL_WEIGHT_EXTS:
            weights_file = raw_name
            arch = canonicalize_dinov3_arch(raw_name)
            if arch is None:
                raise ValueError(
                    f"Cannot infer DINOv3 architecture from weight filename '{raw_name}'."
                )
            raw_name = arch

        repo_or_dir = (
            self.hub_repo_dir
            or os.environ.get("DINOV3_REPO_DIR")
            or "facebookresearch/dinov3"
        )
        repo_path = Path(repo_or_dir)
        if not repo_path.exists() and repo_or_dir != "facebookresearch/dinov3":
            raise FileNotFoundError(f"DINOv3 checkout not found: {repo_path}. See docs/DATASETS.md")
        if weights_file and not Path(weights_file).is_file() and not str(weights_file).startswith(("https://", "http://")):
            raise FileNotFoundError(f"DINOv3 checkpoint not found: {weights_file}. See docs/DATASETS.md")
        source = "local" if repo_path.exists() else "github"
        logging.info(
            f"Loading feature extraction model (torch.hub): {raw_name} "
            f"from {repo_or_dir} (source={source}, weights={weights_file})..."
        )

        loaded = False
        # Fast path for local dinov3 repo: import dinov3.hub.backbones directly to avoid
        # optional eval/segmentor dependencies (e.g. torchmetrics) imported by hubconf.py.
        if source == "local" and (repo_path / "dinov3" / "hub" / "backbones.py").exists():
            import importlib
            import sys

            repo_str = str(repo_path.resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
            try:
                backbones_mod = importlib.import_module("dinov3.hub.backbones")
                if hasattr(backbones_mod, raw_name):
                    builder = getattr(backbones_mod, raw_name)
                    self.model = builder(pretrained=False)
                    if weights_file is not None:
                        state = _load_state_dict_file(weights_file)
                        missing, unexpected = self.model.load_state_dict(
                            state, strict=False
                        )
                        logging.info(
                            f"Loaded local DINOv3 weights from {weights_file} "
                            f"(missing={len(missing)}, unexpected={len(unexpected)})."
                        )
                    loaded = True
            except Exception as exc:
                logging.warning(
                    f"Direct dinov3.hub.backbones import failed ({exc}); "
                    "falling back to torch.hub.load."
                )

        if not loaded:
            hub_kwargs = {"source": source}
            if weights_file is not None:
                hub_kwargs["weights"] = str(weights_file)
            try:
                self.model = torch.hub.load(repo_or_dir, raw_name, **hub_kwargs)
            except TypeError:
                # Fallback if hub entry expects pretrained=False + manual load_state_dict
                hub_kwargs.pop("weights", None)
                self.model = torch.hub.load(
                    repo_or_dir,
                    raw_name,
                    pretrained=(weights_file is None),
                    **hub_kwargs,
                )
                if weights_file is not None:
                    state = _load_state_dict_file(weights_file)
                    self.model.load_state_dict(state, strict=False)

        self.model = self.model.eval().to(self.device)
        self._init_non_hf_metadata()
        logging.info("torch.hub model loaded successfully.")

    def _init_non_hf_metadata(self):
        """Infer patch_size and num_register_tokens for timm / torch.hub / custom ViTs."""
        if self._explicit_patch_size is not None:
            self.patch_size = int(self._explicit_patch_size)
        else:
            ps = getattr(self.model, "patch_size", None)
            if ps is None and hasattr(self.model, "patch_embed"):
                ps = getattr(self.model.patch_embed, "patch_size", None)
            if isinstance(ps, (tuple, list)):
                ps = ps[0]
            self.patch_size = int(ps) if ps is not None else (16 if self.is_dinov3 else 14)

        if self._explicit_num_reg is not None:
            self.num_register_tokens = int(self._explicit_num_reg)
        else:
            num_reg = getattr(self.model, "num_reg_tokens", None)
            if num_reg is None:
                num_reg = getattr(self.model, "num_register_tokens", None)
            if num_reg is None:
                num_reg = getattr(self.model, "n_storage_tokens", None)
            if num_reg is None and hasattr(self.model, "num_prefix_tokens"):
                num_reg = max(0, int(self.model.num_prefix_tokens) - 1)
            self.num_register_tokens = int(num_reg) if num_reg is not None else 0

    def _apply_clahe(self, pil_imgs: list) -> list:
        """Applies CLAHE to a list of PIL images."""
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        processed_imgs = []
        for img in pil_imgs:
            img_np = np.array(img)
            img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
            l_, a, b = cv2.split(img_lab)
            l_clahe = clahe.apply(l_)
            img_lab_clahe = cv2.merge((l_clahe, a, b))
            img_rgb_clahe = cv2.cvtColor(img_lab_clahe, cv2.COLOR_LAB2RGB)
            processed_imgs.append(Image.fromarray(img_rgb_clahe))
        return processed_imgs

    def _preprocess_pil_standard(
        self,
        pil_imgs: List[Image.Image],
        res: Union[int, Tuple[int, int]],
        docrop: bool = False,
    ) -> torch.Tensor:
        """Resize, optional center crop, scale to [0, 1], and ImageNet-normalize."""
        target_h, target_w = normalize_resolution(res)
        tensors = []
        for img in pil_imgs:
            img_rgb = img.convert("RGB")
            if docrop:
                resize_h = int(target_h / 0.875)
                resize_w = int(target_w / 0.875)
                img_rgb = img_rgb.resize((resize_w, resize_h), Image.Resampling.BICUBIC)
                left = (resize_w - target_w) // 2
                top = (resize_h - target_h) // 2
                img_rgb = img_rgb.crop((left, top, left + target_w, top + target_h))
            else:
                if img_rgb.size != (target_w, target_h):
                    img_rgb = img_rgb.resize(
                        (target_w, target_h), Image.Resampling.BICUBIC
                    )
            arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(arr).permute(2, 0, 1))

        pixel_values = torch.stack(tensors, dim=0).to(self.device)
        mean = torch.tensor(self.image_mean, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )
        std = torch.tensor(self.image_std, dtype=torch.float32, device=self.device).view(
            1, 3, 1, 1
        )
        return (pixel_values - mean) / std

    def _prepare_tensor_batch(
        self,
        tensor_imgs: torch.Tensor,
        res: Union[int, Tuple[int, int]],
        is_normalized: bool = False,
    ) -> torch.Tensor:
        """Prepare a [3, H, W] or [B, 3, H, W] tensor for model forward pass."""
        target_h, target_w = normalize_resolution(res)
        if tensor_imgs.ndim == 3:
            tensor_imgs = tensor_imgs.unsqueeze(0)
        elif tensor_imgs.ndim != 4:
            raise ValueError(
                f"Expected 3D or 4D image tensor, got shape {tuple(tensor_imgs.shape)}"
            )

        x = tensor_imgs.to(device=self.device, dtype=torch.float32)
        if x.shape[-2:] != (target_h, target_w):
            x = F.interpolate(
                x, size=(target_h, target_w), mode="bicubic", align_corners=False
            )
        if not is_normalized:
            mean = torch.tensor(
                self.image_mean, dtype=torch.float32, device=self.device
            ).view(1, 3, 1, 1)
            std = torch.tensor(
                self.image_std, dtype=torch.float32, device=self.device
            ).view(1, 3, 1, 1)
            x = (x - mean) / std
        return x

    def _spatial_from_seq(
        self,
        seq_tokens: torch.Tensor,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> torch.Tensor:
        """Converts a sequence of tokens to a spatial (grid) format."""
        B, N, C = seq_tokens.shape
        tokens = seq_tokens[:, drop_front : drop_front + n_expected, :]
        return tokens.reshape(B, h_p, w_p, C)

    def _get_saliency_mask(
        self,
        attentions: tuple,
        dino_saliency_layer: int,
        num_reg: int,
        drop_front: int,
        n_expected: int,
        batch_size: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Extracts the DINO saliency mask from attention weights."""
        if dino_saliency_layer < 0:
            dino_saliency_layer = len(attentions) + dino_saliency_layer

        if dino_saliency_layer >= len(attentions):
            logging.warning(
                f"DINO saliency layer {dino_saliency_layer} is out of bounds "
                f"(0-{len(attentions) - 1}). Defaulting to 0."
            )
            dino_saliency_layer = 0

        attn_map = attentions[dino_saliency_layer]
        if num_reg > 0:
            reg_attn_to_patches = attn_map[
                :, :, 1:drop_front, drop_front : drop_front + n_expected
            ]
            saliency_mask = reg_attn_to_patches.mean(dim=(1, 2))
        else:
            logging.info("No register tokens found. Using CLS token for saliency mask.")
            cls_attn_to_patches = attn_map[
                :, :, 0, drop_front : drop_front + n_expected
            ]
            saliency_mask = cls_attn_to_patches.mean(dim=1)

        return saliency_mask.reshape(batch_size, h_p, w_p).cpu().numpy()

    def _aggregate_spatial_list(
        self,
        layer_map: dict,
        layers: Sequence[int],
        grouped_layers: Sequence[Sequence[int]],
        agg_method: str,
    ) -> torch.Tensor:
        """Aggregate spatial [B, h_p, w_p, C] tensors across layers."""
        if agg_method == "group":
            if not grouped_layers:
                raise ValueError(
                    "Grouped layers must be provided for 'group' aggregation."
                )
            fused_groups = [
                torch.stack([layer_map[li] for li in group], dim=0).mean(dim=0)
                for group in grouped_layers
            ]
            return torch.cat(fused_groups, dim=-1)

        feats = [layer_map[li] for li in layers]
        if agg_method == "concat":
            return torch.cat(feats, dim=-1)
        if agg_method == "mean":
            return torch.stack(feats, dim=0).mean(dim=0)
        raise ValueError(f"Unknown aggregation method: '{agg_method}'")

    def _aggregate_layers(
        self,
        hidden_states: tuple,
        layers: list,
        grouped_layers: list,
        agg_method: str,
        drop_front: int,
        n_expected: int,
        h_p: int,
        w_p: int,
    ) -> np.ndarray:
        """Aggregates features from specified HuggingFace hidden_states."""
        _spatial_converter = lambda x: self._spatial_from_seq(
            x, drop_front, n_expected, h_p, w_p
        )

        # For HF DINOv3, positive 0-based block index i maps to hidden_states[i + 1]
        # (index 0 is patch embeddings); negative indices and legacy DINOv2 map directly.
        def _resolve_hf_idx(li: int) -> int:
            if self.is_dinov3 and li >= 0 and (li + 1) < len(hidden_states):
                return li + 1
            return li

        if agg_method == "group":
            if not grouped_layers:
                raise ValueError(
                    "Grouped layers must be provided for 'group' aggregation."
                )

            all_layer_indices = sorted(
                list(set(idx for group in grouped_layers for idx in group))
            )
            layer_tensors = {
                li: _spatial_converter(hidden_states[_resolve_hf_idx(li)])
                for li in all_layer_indices
            }
            fused = self._aggregate_spatial_list(
                layer_tensors, layers, grouped_layers, agg_method
            )
        else:
            layer_tensors = {
                li: _spatial_converter(hidden_states[_resolve_hf_idx(li)])
                for li in set(layers)
            }
            fused = self._aggregate_spatial_list(
                layer_tensors, layers, grouped_layers, agg_method
            )

        return fused.cpu().numpy()

    def _get_num_blocks(self) -> int:
        if hasattr(self.model, "blocks"):
            return len(self.model.blocks)
        if hasattr(self.model, "n_blocks"):
            return int(self.model.n_blocks)
        if hasattr(self.model, "config") and hasattr(self.model.config, "num_hidden_layers"):
            return int(self.model.config.num_hidden_layers)
        raise AttributeError(
            f"Cannot determine number of transformer blocks on model {type(self.model)}."
        )

    def _resolve_block_indices(self, indices: Sequence[int]) -> List[int]:
        num_blocks = self._get_num_blocks()
        resolved = []
        for idx in indices:
            r = idx + num_blocks if idx < 0 else idx
            if not (0 <= r < num_blocks):
                raise IndexError(
                    f"Layer index {idx} (resolved={r}) out of bounds for "
                    f"model with {num_blocks} blocks."
                )
            resolved.append(r)
        return resolved

    def _normalize_intermediate_to_bhwc(
        self, feat: torch.Tensor, h_p: int, w_p: int
    ) -> torch.Tensor:
        """Convert intermediate output ([B, C, h_p, w_p], [B, h_p, w_p, C], or [B, N, C]) to [B, h_p, w_p, C]."""
        if feat.ndim == 4:
            if feat.shape[1] == h_p and feat.shape[2] == w_p:
                return feat
            if feat.shape[2] == h_p and feat.shape[3] == w_p:
                return feat.permute(0, 2, 3, 1).contiguous()
            raise ValueError(
                f"Unexpected 4D intermediate feature shape {tuple(feat.shape)} "
                f"for grid {(h_p, w_p)}."
            )
        if feat.ndim == 3:
            b, n, c = feat.shape
            n_expected = h_p * w_p
            if n == n_expected:
                return feat.reshape(b, h_p, w_p, c)
            drop_front = 1 + self.num_register_tokens
            if n >= drop_front + n_expected:
                return feat[:, drop_front : drop_front + n_expected, :].reshape(
                    b, h_p, w_p, c
                )
            if n > n_expected:
                return feat[:, n - n_expected :, :].reshape(b, h_p, w_p, c)
            raise ValueError(
                f"Intermediate token count {n} is smaller than expected {n_expected}."
            )
        raise ValueError(f"Unsupported intermediate tensor ndim={feat.ndim}.")

    def _extract_non_hf_intermediates(
        self,
        pixel_values: torch.Tensor,
        requested_indices: Sequence[int],
        h_p: int,
        w_p: int,
    ) -> dict:
        """Extract intermediate spatial features [B, h_p, w_p, C] for timm/torch.hub/custom ViTs."""
        unique_orig = list(dict.fromkeys(requested_indices))
        resolved_list = self._resolve_block_indices(unique_orig)
        orig_to_resolved = dict(zip(unique_orig, resolved_list))
        unique_resolved = sorted(set(resolved_list))

        resolved_to_feat = {}

        # Path 1: official facebookresearch/dinov3 torch.hub API
        if hasattr(self.model, "get_intermediate_layers"):
            try:
                outs = self.model.get_intermediate_layers(
                    pixel_values,
                    n=unique_resolved,
                    reshape=True,
                    return_class_token=False,
                    norm=True,
                )
                for r_idx, feat in zip(unique_resolved, outs):
                    resolved_to_feat[r_idx] = self._normalize_intermediate_to_bhwc(
                        feat, h_p, w_p
                    )
            except TypeError:
                resolved_to_feat = {}

        # Path 2: timm >= 1.0 forward_intermediates API
        if not resolved_to_feat and hasattr(self.model, "forward_intermediates"):
            try:
                outs = self.model.forward_intermediates(
                    pixel_values,
                    indices=unique_resolved,
                    return_prefix_tokens=False,
                    norm=False,
                    intermediates_only=True,
                )
                for r_idx, feat in zip(unique_resolved, outs):
                    resolved_to_feat[r_idx] = self._normalize_intermediate_to_bhwc(
                        feat, h_p, w_p
                    )
            except TypeError:
                resolved_to_feat = {}

        # Path 3: Universal forward-hook fallback on model.blocks
        if not resolved_to_feat:
            if not hasattr(self.model, "blocks"):
                raise RuntimeError(
                    f"Model {type(self.model)} lacks get_intermediate_layers, "
                    "forward_intermediates, and blocks."
                )
            captured = {}
            handles = []

            def _make_hook(idx: int):
                def _hook(_module, _inp, output):
                    feat_t = output[0] if isinstance(output, (tuple, list)) else output
                    captured[idx] = feat_t

                return _hook

            try:
                for r_idx in unique_resolved:
                    handles.append(
                        self.model.blocks[r_idx].register_forward_hook(_make_hook(r_idx))
                    )
                _ = self.model(pixel_values)
            finally:
                for h in handles:
                    h.remove()

            for r_idx in unique_resolved:
                resolved_to_feat[r_idx] = self._normalize_intermediate_to_bhwc(
                    captured[r_idx], h_p, w_p
                )

        return {orig: resolved_to_feat[orig_to_resolved[orig]] for orig in unique_orig}

    def _extract_tokens_from_pixel_values_hf(
        self,
        pixel_values: torch.Tensor,
        layers: Sequence[int],
        agg_method: str,
        grouped_layers: Sequence[Sequence[int]],
        dino_saliency_layer: int,
        require_saliency: bool = False,
    ) -> Tuple[np.ndarray, Tuple[int, int], np.ndarray]:
        if require_saliency and not getattr(self, "_hf_eager_attn_enabled", False):
            try:
                self.model.set_attn_implementation("eager")
                self._hf_eager_attn_enabled = True
                logging.info("Switched HF attention implementation to 'eager' for saliency.")
            except AttributeError:
                logging.warning(
                    "Could not set attention implementation to 'eager'. Saliency masking might fail."
                )

        _, _, h_in, w_in = pixel_values.shape
        outputs = self.model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            output_attentions=require_saliency,
        )
        hidden_states = outputs.hidden_states
        attentions = getattr(outputs, "attentions", None)

        if require_saliency and attentions is None:
            raise ValueError(
                "Attention weights are None. Model may be using Flash Attention. "
                "Check transformers version or model compatibility."
            )

        ps = self.patch_size
        num_reg = self.num_register_tokens
        drop_front = 1 + num_reg  # CLS token + register tokens
        h_p, w_p = h_in // ps, w_in // ps
        n_expected = h_p * w_p
        batch_size = pixel_values.shape[0]

        if require_saliency and attentions is not None:
            saliency_mask = self._get_saliency_mask(
                attentions,
                dino_saliency_layer,
                num_reg,
                drop_front,
                n_expected,
                batch_size,
                h_p,
                w_p,
            )
        else:
            saliency_mask = np.zeros((batch_size, h_p, w_p), dtype=np.float32)

        fused_tokens = self._aggregate_layers(
            hidden_states,
            list(layers),
            [list(g) for g in grouped_layers] if grouped_layers else [],
            agg_method,
            drop_front,
            n_expected,
            h_p,
            w_p,
        )
        return fused_tokens, (h_p, w_p), saliency_mask

    @torch.no_grad()
    def extract_tokens(
        self,
        pil_imgs: list,
        res: Union[int, Tuple[int, int]],
        layers: Optional[list],
        agg_method: str,
        grouped_layers: list = [],
        docrop: bool = False,
        use_clahe: bool = False,
        dino_saliency_layer: int = 0,
        return_saliency: bool = False,
    ):
        """
        Extracts, aggregates features, and computes saliency from a batch of PIL images.

        Returns:
            - fused_tokens (np.ndarray): Aggregated patch features [B, h_p, w_p, D].
            - grid_size (tuple): The (height, width) of the patch grid.
            - saliency_mask (np.ndarray): Saliency mask [B, h_p, w_p].
        """
        if layers is None:
            if self.default_layers is None:
                raise ValueError("`layers` must be provided for this backbone.")
            layers = list(self.default_layers)

        target_h, target_w = normalize_resolution(res)

        if use_clahe:
            pil_imgs = self._apply_clahe(pil_imgs)

        # Original HuggingFace DINOv2 (and HF DINOv3) path
        if self.backend == "hf":
            if docrop:
                size = {
                    "height": int(target_h / 0.875),
                    "width": int(target_w / 0.875),
                }
                crop_size = {"height": target_h, "width": target_w}
            else:
                size = {"height": target_h, "width": target_w}
                crop_size = {"height": target_h, "width": target_w}

            inputs = self.processor(
                images=pil_imgs,
                return_tensors="pt",
                do_resize=True,
                size=size,
                do_center_crop=docrop,
                crop_size=crop_size,
            ).to(self.device)

            return self._extract_tokens_from_pixel_values_hf(
                inputs.pixel_values,
                layers=layers,
                agg_method=agg_method,
                grouped_layers=grouped_layers,
                dino_saliency_layer=dino_saliency_layer,
                require_saliency=return_saliency,
            )

        # DINOv3 / timm / torch.hub / custom ViT path
        pixel_values = self._preprocess_pil_standard(
            pil_imgs, (target_h, target_w), docrop=docrop
        )
        h_p, w_p = target_h // self.patch_size, target_w // self.patch_size
        requested_indices = (
            [idx for group in grouped_layers for idx in group]
            if agg_method == "group"
            else list(layers)
        )
        layer_map = self._extract_non_hf_intermediates(
            pixel_values, requested_indices, h_p, w_p
        )
        fused = self._aggregate_spatial_list(
            layer_map, layers, grouped_layers, agg_method
        )
        # L2-norm saliency proxy when eager attention weights are not exposed
        saliency_mask = torch.linalg.norm(fused, dim=-1).cpu().numpy()
        return fused.cpu().numpy(), (h_p, w_p), saliency_mask

    @torch.no_grad()
    def extract_patch_features(
        self,
        images: Union[Image.Image, Sequence[Image.Image], torch.Tensor],
        res: Union[int, Tuple[int, int]],
        layers: Optional[Sequence[int]] = None,
        agg_method: str = "mean",
        grouped_layers: Optional[Sequence[Sequence[int]]] = None,
        docrop: bool = False,
        use_clahe: bool = False,
        is_normalized: bool = False,
        return_grid_size: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[int, int]]]:
        """
        Extract layer-aggregated patch features as a PyTorch tensor.

        Args:
            images: A single PIL.Image, a list of PIL.Images, a 3D tensor [3, H, W],
                or a 4D batch tensor [B, 3, H, W].
            res: Target resolution as int or (H, W).
            layers: Intermediate layer indices. Defaults to model's `default_layers`.
            agg_method: Layer aggregation method ('mean', 'concat', 'group').
            grouped_layers: Layer groups when `agg_method == 'group'`.
            docrop: Whether to apply center crop (for PIL inputs).
            use_clahe: Whether to apply CLAHE (for PIL inputs).
            is_normalized: For tensor inputs, True if already ImageNet-normalized.
            return_grid_size: If True, returns `(F_raw, (h_p, w_p))`.

        Returns:
            `F_raw` of shape `[P, D]` for a single image (PIL.Image or 3D tensor),
            or `[B, P, D]` for a batch (list of PIL.Images or 4D tensor), where
            `P = h_p * w_p`.
        """
        resolved_layers = (
            list(layers) if layers is not None else self.default_layers
        )
        if resolved_layers is None and agg_method != "group":
            raise ValueError(
                "`layers` must be specified when the backbone has no default_layers."
            )
        grouped = [list(g) for g in grouped_layers] if grouped_layers else []
        target_h, target_w = normalize_resolution(res)

        single_input = False
        if isinstance(images, Image.Image):
            single_input = True
            fused_np, grid_size, _ = self.extract_tokens(
                [images],
                res=(target_h, target_w),
                layers=resolved_layers,
                agg_method=agg_method,
                grouped_layers=grouped,
                docrop=docrop,
                use_clahe=use_clahe,
            )
            fused_t = torch.from_numpy(fused_np)
        elif isinstance(images, torch.Tensor):
            single_input = images.ndim == 3
            pixel_values = self._prepare_tensor_batch(
                images, (target_h, target_w), is_normalized=is_normalized
            )
            if self.backend == "hf":
                fused_np, grid_size, _ = self._extract_tokens_from_pixel_values_hf(
                    pixel_values,
                    layers=resolved_layers or [],
                    agg_method=agg_method,
                    grouped_layers=grouped,
                    dino_saliency_layer=0,
                    require_saliency=False,
                )
                fused_t = torch.from_numpy(fused_np)
            else:
                h_p, w_p = target_h // self.patch_size, target_w // self.patch_size
                grid_size = (h_p, w_p)
                requested_indices = (
                    [idx for group in grouped for idx in group]
                    if agg_method == "group"
                    else list(resolved_layers or [])
                )
                layer_map = self._extract_non_hf_intermediates(
                    pixel_values, requested_indices, h_p, w_p
                )
                fused_t = self._aggregate_spatial_list(
                    layer_map, resolved_layers or [], grouped, agg_method
                ).cpu()
        else:
            pil_list = list(images)
            fused_np, grid_size, _ = self.extract_tokens(
                pil_list,
                res=(target_h, target_w),
                layers=resolved_layers,
                agg_method=agg_method,
                grouped_layers=grouped,
                docrop=docrop,
                use_clahe=use_clahe,
            )
            fused_t = torch.from_numpy(fused_np)

        b, h_p, w_p, d = fused_t.shape
        patch_feats = fused_t.reshape(b, h_p * w_p, d)
        if single_input:
            patch_feats = patch_feats.squeeze(0)  # [P, D]

        if return_grid_size:
            return patch_feats, grid_size
        return patch_feats
