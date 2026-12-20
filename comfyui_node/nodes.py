"""ComfyUI Custom Nodes for PAPify V1 (Text-to-Pixel-Art only).

Exposes two nodes ready for ComfyUI Manager:
- `PAPifyPalette`: configures auto k-means color count, built-in presets, custom hex, or unconstrained RGB.
- `PAPifySampler`: runs two-stage PAPify generation and outputs native, HD, and Stage 1 comparison images.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

# Allow importing `papify` directly when cloned inside ComfyUI/custom_nodes/PAPify.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from papify.core.config import DEFAULT_MODEL_ID, GRID_PRESETS, PAPConfig  # noqa: E402
from papify.palettes.presets import (  # noqa: E402
    RGBColor,
    get_palette,
    get_palette_display_name,
    list_palettes,
    parse_hex_palette,
)
from papify.utils.cache import PipelineCache  # noqa: E402
from papify.utils.io import upscale_nearest  # noqa: E402

if TYPE_CHECKING:
    import torch

_GRID_CHOICES = [f"{size}x{size}" for size in sorted(GRID_PRESETS)]
_PALETTE_CHOICES = list(list_palettes().keys())


def pil_to_comfy_image(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a ComfyUI IMAGE tensor of shape (1, H, W, 3) in [0, 1]."""
    import torch

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0  # (H, W, 3)
    return torch.from_numpy(rgb.copy()).unsqueeze(0)  # (H, W, 3) -> (1, H, W, 3)


def resolve_comfy_palette_spec(
    mode: str,
    num_colors: int,
    preset_name: str,
    custom_hex: str = "",
) -> int | list[RGBColor] | None:
    """Resolve PAPifyPalette inputs into a PAPConfig-compatible palette spec."""
    normalized = mode.strip().lower()
    if normalized == "auto":
        count = int(num_colors)
        if count < 2:
            raise ValueError(f"num_colors must be >= 2, got {count}.")
        return count
    if normalized == "preset":
        return get_palette(preset_name)
    if normalized == "custom_hex":
        if not custom_hex.strip():
            raise ValueError("custom_hex cannot be empty when mode is 'custom_hex'.")
        return parse_hex_palette(custom_hex)
    if normalized == "unconstrained":
        return None
    raise ValueError(f"Unsupported palette mode {mode!r}; expected auto, preset, custom_hex, or unconstrained.")


_PIPELINE_CACHE = PipelineCache()


class PAPifyPalette:
    """Configure a PAPify color budget or fixed palette (preset / custom hex)."""

    CATEGORY = "PAPify"
    RETURN_TYPES = ("PAPIFY_PALETTE", "STRING")
    RETURN_NAMES = ("palette", "palette_summary")
    FUNCTION = "build_palette"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "mode": (["auto", "preset", "custom_hex", "unconstrained"], {"default": "auto"}),
                "num_colors": ("INT", {"default": 16, "min": 4, "max": 64, "step": 1}),
                "preset_name": (_PALETTE_CHOICES, {"default": "pico8"}),
            },
            "optional": {
                "custom_hex": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "placeholder": "#1a1c2c, #5d275d, #b13e53, #ef7d57, #ffcd75",
                    },
                ),
            },
        }

    def build_palette(
        self,
        mode: str,
        num_colors: int,
        preset_name: str,
        custom_hex: str = "",
    ) -> tuple[int | list[RGBColor] | None, str]:
        spec = resolve_comfy_palette_spec(mode, num_colors, preset_name, custom_hex)
        if spec is None:
            summary = "Unconstrained RGB (block average)"
        elif isinstance(spec, int):
            summary = f"Auto K-means ({spec} colors)"
        elif mode.strip().lower() == "preset":
            summary = f"Preset: {get_palette_display_name(preset_name)} ({len(spec)} colors)"
        else:
            summary = f"Custom Hex ({len(spec)} colors)"
        return (spec, summary)


class PAPifySampler:
    """Two-stage training-free Text-to-Pixel-Art generator using PAPify."""

    CATEGORY = "PAPify"
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("native_image", "hd_image", "stage1_raw", "stage1_pap", "palette_json")
    FUNCTION = "generate"

    def __init__(self, pipeline_provider: Callable[[str, bool, bool], Any] | None = None) -> None:
        self._pipeline_provider = pipeline_provider

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "a cute red panda wizard holding a wooden staff, pixel art",
                    },
                ),
                "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                "grid_preset": (_GRID_CHOICES, {"default": "64x64"}),
                "seed": ("INT", {"default": 23, "min": 0, "max": 0xFFFFFFFF}),
                "steps": ("INT", {"default": 50, "min": 2, "max": 150}),
                "cfg_scale": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.5}),
                "k_skip": ("INT", {"default": 5, "min": 1, "max": 50}),
                "t_start": ("FLOAT", {"default": 0.6, "min": 0.1, "max": 1.0, "step": 0.05}),
                "upscale_factor": ("INT", {"default": 8, "min": 1, "max": 32}),
                "low_vram": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "palette": ("PAPIFY_PALETTE",),
                "flow_shift_1": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 50.0, "step": 0.5}),
                "flow_shift_2": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5}),
                "use_t5": ("BOOLEAN", {"default": False}),
                "model_id": ("STRING", {"default": DEFAULT_MODEL_ID}),
            },
        }

    @staticmethod
    def _build_config(
        negative_prompt: str,
        grid_preset: str,
        seed: int,
        steps: int,
        cfg_scale: float,
        k_skip: int,
        t_start: float,
        palette: Any = None,
        flow_shift_1: float = 3.0,
        flow_shift_2: float = 0.0,
    ) -> PAPConfig:
        grid_size = int(grid_preset.lower().replace("×", "x").split("x", 1)[0])
        preset = GRID_PRESETS[grid_size]
        resolved_palette = preset.default_colors if palette is None else palette
        resolved_shift_2 = preset.flow_shift_2 if float(flow_shift_2) <= 0.0 else float(flow_shift_2)
        return PAPConfig(
            grid_size=grid_size,
            pixel_size=preset.pixel_size,
            width=preset.canvas_size,
            height=preset.canvas_size,
            palette=resolved_palette,
            steps=int(steps),
            cfg_scale=float(cfg_scale),
            negative_prompt=negative_prompt.strip(),
            seed=int(seed),
            seed_mode="fixed",
            t_start=float(t_start),
            k_skip=int(k_skip),
            flow_shift_1=float(flow_shift_1),
            flow_shift_2=resolved_shift_2,
            save_intermediates=True,
        )

    def generate(
        self,
        prompt: str,
        negative_prompt: str,
        grid_preset: str,
        seed: int,
        steps: int,
        cfg_scale: float,
        k_skip: int,
        t_start: float,
        upscale_factor: int,
        low_vram: bool,
        palette: Any = None,
        flow_shift_1: float = 3.0,
        flow_shift_2: float = 0.0,
        use_t5: bool = False,
        model_id: str = DEFAULT_MODEL_ID,
    ) -> tuple[Any, Any, Any, Any, str]:
        if not prompt or not prompt.strip():
            raise ValueError("prompt cannot be empty.")
        if upscale_factor < 1:
            raise ValueError(f"upscale_factor must be >= 1, got {upscale_factor}.")

        config = self._build_config(
            negative_prompt=negative_prompt,
            grid_preset=grid_preset,
            seed=seed,
            steps=steps,
            cfg_scale=cfg_scale,
            k_skip=k_skip,
            t_start=t_start,
            palette=palette,
            flow_shift_1=flow_shift_1,
            flow_shift_2=flow_shift_2,
        )
        if self._pipeline_provider is not None:
            pipeline = self._pipeline_provider(model_id, bool(use_t5), bool(low_vram))
        else:
            pipeline = _PIPELINE_CACHE.get(model_id, use_t5=use_t5, low_vram=low_vram)
        result = pipeline.generate_one(prompt.strip(), config=config)

        native_tensor = pil_to_comfy_image(result.native_image)  # (1, H_grid, W_grid, 3)
        hd_pil = upscale_nearest(result.native_image, scale=int(upscale_factor))
        hd_tensor = pil_to_comfy_image(hd_pil)  # (1, H_hd, W_hd, 3)
        raw_tensor = pil_to_comfy_image(result.x0 if result.x0 is not None else result.image)  # (1, H, W, 3)
        pap_tensor = pil_to_comfy_image(result.x0_pap if result.x0_pap is not None else result.image)  # (1, H, W, 3)
        palette_json = json.dumps(result.palette if result.palette is not None else [])
        return (native_tensor, hd_tensor, raw_tensor, pap_tensor, palette_json)


NODE_CLASS_MAPPINGS: dict[str, type[Any]] = {
    "PAPifyPalette": PAPifyPalette,
    "PAPifySampler": PAPifySampler,
}

NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {
    "PAPifyPalette": "PAPify Palette",
    "PAPifySampler": "PAPify Sampler (Text-to-Pixel-Art)",
}

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "PAPifyPalette",
    "PAPifySampler",
    "pil_to_comfy_image",
    "resolve_comfy_palette_spec",
]
