"""PAPify — Training-free diffusion for grid- and palette-accurate pixel art."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from papify.core.backbone import DiffusionBackbone
from papify.core.config import (
    DEFAULT_MODEL_ID,
    FLUX2_KLEIN_BASE_MODEL_ID,
    FLUX2_KLEIN_MODEL_ID,
    GRID_PRESETS,
    LUMINA2_MODEL_ID,
    MODEL_SPECS,
    SD35_MODEL_ID,
    GridPreset,
    ModelSpec,
    PAPConfig,
    PAPifyOutput,
    SkipLayerConfig,
    get_model_display_name,
    get_model_spec,
    infer_backbone_type,
    model_requires_hf_token,
    resolve_model_id,
)
from papify.palettes.presets import get_palette, list_palettes, resolve_palette

__version__ = "0.1.0"

if TYPE_CHECKING:
    from papify.backbones.flux2_klein import Flux2KleinBackbone
    from papify.backbones.lumina2 import Lumina2Backbone
    from papify.backbones.sd35 import SD35Backbone
    from papify.core.pap_operator import extract_kmeans_palettes, pap_project_pil, pap_project_tensor
    from papify.core.pipeline import PAPifyPipeline
    from papify.core.sampler import (
        SD_REFERENCE_FLOW_SHIFT,
        adapt_flow_shift,
        adapt_mu_for_pap,
        mu_to_shift,
        shift_to_mu,
        warp_sigmas_by_shift,
    )

_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "Flux2KleinBackbone": ("papify.backbones.flux2_klein", "Flux2KleinBackbone"),
    "Lumina2Backbone": ("papify.backbones.lumina2", "Lumina2Backbone"),
    "PAPifyPipeline": ("papify.core.pipeline", "PAPifyPipeline"),
    "SD35Backbone": ("papify.backbones.sd35", "SD35Backbone"),
    "SD_REFERENCE_FLOW_SHIFT": ("papify.core.sampler", "SD_REFERENCE_FLOW_SHIFT"),
    "adapt_flow_shift": ("papify.core.sampler", "adapt_flow_shift"),
    "adapt_mu_for_pap": ("papify.core.sampler", "adapt_mu_for_pap"),
    "extract_kmeans_palettes": ("papify.core.pap_operator", "extract_kmeans_palettes"),
    "mu_to_shift": ("papify.core.sampler", "mu_to_shift"),
    "pap_project_pil": ("papify.core.pap_operator", "pap_project_pil"),
    "pap_project_tensor": ("papify.core.pap_operator", "pap_project_tensor"),
    "shift_to_mu": ("papify.core.sampler", "shift_to_mu"),
    "warp_sigmas_by_shift": ("papify.core.sampler", "warp_sigmas_by_shift"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)


__all__ = [
    "__version__",
    "DEFAULT_MODEL_ID",
    "FLUX2_KLEIN_BASE_MODEL_ID",
    "FLUX2_KLEIN_MODEL_ID",
    "DiffusionBackbone",
    "Flux2KleinBackbone",
    "GRID_PRESETS",
    "GridPreset",
    "LUMINA2_MODEL_ID",
    "Lumina2Backbone",
    "MODEL_SPECS",
    "ModelSpec",
    "PAPConfig",
    "PAPifyOutput",
    "PAPifyPipeline",
    "SD35Backbone",
    "SD35_MODEL_ID",
    "SD_REFERENCE_FLOW_SHIFT",
    "SkipLayerConfig",
    "adapt_flow_shift",
    "adapt_mu_for_pap",
    "extract_kmeans_palettes",
    "get_model_display_name",
    "get_model_spec",
    "get_palette",
    "infer_backbone_type",
    "list_palettes",
    "model_requires_hf_token",
    "mu_to_shift",
    "pap_project_pil",
    "pap_project_tensor",
    "resolve_model_id",
    "resolve_palette",
    "shift_to_mu",
    "warp_sigmas_by_shift",
]
