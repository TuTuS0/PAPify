"""Typed configuration dataclasses and validated V1 grid presets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from papify.palettes.presets import RGBColor, resolve_palette

DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"


@dataclass(frozen=True)
class GridPreset:
    """Standard V1 grid preset mapping target pixel-art grid to RGB canvas."""

    grid_size: int
    pixel_size: int
    canvas_size: int
    default_colors: int
    flow_shift_2: float


GRID_PRESETS: dict[int, GridPreset] = {
    32: GridPreset(grid_size=32, pixel_size=16, canvas_size=512, default_colors=10, flow_shift_2=24.0),
    48: GridPreset(grid_size=48, pixel_size=8, canvas_size=384, default_colors=10, flow_shift_2=12.0),
    64: GridPreset(grid_size=64, pixel_size=8, canvas_size=512, default_colors=16, flow_shift_2=12.0),
    128: GridPreset(grid_size=128, pixel_size=8, canvas_size=1024, default_colors=32, flow_shift_2=12.0),
}


@dataclass(frozen=True)
class SkipLayerConfig:
    """Skip Layer Guidance parameters (applied in Stage 1 only)."""

    scale: float = 2.5
    start: float = 0.01
    end: float = 0.20
    layers: tuple[int, ...] = (7, 8, 9)

    def __post_init__(self) -> None:
        if self.scale < 0.0:
            raise ValueError(f"SLG scale must be >= 0, got {self.scale}.")
        if not (0.0 <= self.start <= self.end <= 1.0):
            raise ValueError(
                f"SLG window must satisfy 0 <= start <= end <= 1, got [{self.start}, {self.end}]."
            )


@dataclass
class PAPConfig:
    """Complete configuration for two-stage Text-to-Pixel-Art PAPify generation."""

    grid_size: int = 64
    pixel_size: int | None = None
    width: int | None = None
    height: int | None = None
    palette: int | str | Sequence[Sequence[int]] | None = 16
    steps: int = 50
    cfg_scale: float = 5.0
    negative_prompt: str = ""
    seed: int = 23
    seed_mode: str = "fixed"
    t_start: float = 0.6
    t_end: float = 0.0
    k_skip: int = 5
    flow_shift_1: float = 3.0
    flow_shift_2: float | None = None
    kmeans_iters: int = 20
    kmeans_diversity: float = 0.8
    do_pixel_art: bool = True
    record_gif: bool = False
    save_intermediates: bool = False
    skip_layer_config: SkipLayerConfig = field(default_factory=SkipLayerConfig)

    def __post_init__(self) -> None:
        if self.grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {self.grid_size}.")

        preset = GRID_PRESETS.get(self.grid_size)
        if self.pixel_size is None:
            self.pixel_size = preset.pixel_size if preset is not None else 8
        if self.pixel_size <= 0:
            raise ValueError(f"pixel_size must be positive, got {self.pixel_size}.")

        if self.width is None:
            self.width = self.grid_size * self.pixel_size
        if self.height is None:
            self.height = self.grid_size * self.pixel_size
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Canvas dimensions must be positive, got ({self.width}, {self.height}).")
        if self.width % 8 != 0 or self.height % 8 != 0:
            raise ValueError(
                f"Canvas size ({self.width}, {self.height}) must be divisible by 8 for latent diffusion VAEs."
            )
        if self.width % self.pixel_size != 0 or self.height % self.pixel_size != 0:
            raise ValueError(
                f"Canvas size ({self.width}, {self.height}) must be divisible by pixel_size={self.pixel_size}."
            )

        if self.flow_shift_2 is None:
            self.flow_shift_2 = 1.5 * self.pixel_size
        if self.flow_shift_1 <= 0.0 or self.flow_shift_2 <= 0.0:
            raise ValueError(
                f"Flow shifts must be positive, got flow_shift_1={self.flow_shift_1}, "
                f"flow_shift_2={self.flow_shift_2}."
            )

        if self.steps < 2:
            raise ValueError(f"steps must be >= 2, got {self.steps}.")
        if self.cfg_scale < 1.0:
            raise ValueError(f"cfg_scale must be >= 1.0, got {self.cfg_scale}.")
        if not (0.0 < self.t_start <= 1.0):
            raise ValueError(f"t_start must be in (0, 1], got {self.t_start}.")
        if not (0.0 <= self.t_end < self.t_start):
            raise ValueError(f"t_end must satisfy 0 <= t_end < t_start ({self.t_start}), got {self.t_end}.")
        if self.k_skip < 1:
            raise ValueError(f"k_skip must be >= 1, got {self.k_skip}.")
        if self.kmeans_iters < 1:
            raise ValueError(f"kmeans_iters must be >= 1, got {self.kmeans_iters}.")
        if self.kmeans_diversity < 0.0:
            raise ValueError(f"kmeans_diversity must be >= 0, got {self.kmeans_diversity}.")
        if self.seed_mode not in {"fixed", "roll", "rand"}:
            raise ValueError(f"seed_mode must be 'fixed', 'roll', or 'rand', got {self.seed_mode!r}.")

        # Validate palette eagerly at config boundary (keep raw int/None/list[RGB]).
        self.palette = resolve_palette(self.palette)

    @classmethod
    def from_grid_preset(cls, grid_size: int, **overrides: Any) -> PAPConfig:
        """Build a PAPConfig from one of the standard V1 grid presets (32, 48, 64, 128)."""
        if grid_size not in GRID_PRESETS:
            available = ", ".join(str(k) for k in sorted(GRID_PRESETS))
            raise ValueError(f"Unknown grid preset {grid_size}. Available presets: {available}.")
        preset = GRID_PRESETS[grid_size]
        kwargs: dict[str, Any] = {
            "grid_size": preset.grid_size,
            "pixel_size": preset.pixel_size,
            "width": preset.canvas_size,
            "height": preset.canvas_size,
            "palette": preset.default_colors,
            "flow_shift_2": preset.flow_shift_2,
        }
        kwargs.update(overrides)
        return cls(**kwargs)


@dataclass
class PAPifyOutput:
    """Result container for a single PAPify Text-to-Pixel-Art generation."""

    image: Image.Image
    native_image: Image.Image
    seed: int
    palette: list[RGBColor] | None
    grid_size: tuple[int, int]
    pixel_size: int
    x0: Image.Image | None = None
    x0_pap: Image.Image | None = None
    x_end: Image.Image | None = None
    gif_pred: list[Image.Image] = field(default_factory=list)
    gif_noisy: list[Image.Image] = field(default_factory=list)
