"""Minimal diffusion-model adapter interface for the PAPify algorithm.

Implement this protocol (~5 methods + execution_device) to plug any latent
Rectified Flow / diffusion model into `PAPifyPipeline` without modifying
`papify/core/`.

Optional hooks (not required by the runtime protocol):
- ``native_flow_shift(width: int, height: int, steps: int) -> float``:
  Return the model's native Stage 1 multiplicative flow shift (e.g. ``exp(mu_ref)``
  for exponential dynamic shifting such as FLUX.2 Klein, or ``scheduler.config.shift``
  for static shifting). When omitted, PAPify uses ``config.flow_shift_1`` directly
  (SD 3.5 default).
- ``build_sigmas(sampling: ModelSamplingDiscreteFlow, steps: int, device=...) -> torch.Tensor``:
  Return a descending 1D sigma schedule of shape ``(steps + 1,)`` ending in ``0.0``
  matching the backbone's scheduler (e.g. via ``build_diffusers_flow_sigmas``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import torch

    from papify.core.config import SkipLayerConfig
    from papify.core.sampler import ModelSamplingDiscreteFlow


@runtime_checkable
class DiffusionBackbone(Protocol):
    """Minimal contract connecting a diffusion model backend to PAPify."""

    @property
    def execution_device(self) -> torch.device:
        """Device on which sampling tensors and latents should reside."""
        ...

    def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]:
        """Return latent tensor shape (B, C, H_lat, W_lat) for an RGB canvas size."""
        ...

    def encode_prompts(self, prompts: Sequence[str], negative_prompt: str = "") -> Any:
        """Encode positive and negative prompts into backend-specific conditioning."""
        ...

    def make_denoiser(
        self,
        cond: Any,
        sampling: ModelSamplingDiscreteFlow,
        cfg_scale: float,
        steps: int,
        stage: int,
        skip_layer_config: SkipLayerConfig | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return a callable (x, sigma) -> x0_pred for the requested stage (1 or 2)."""
        ...

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode an RGB image tensor (B, 3, H, W) in [0, 1] into a scaled latent."""
        ...

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode a scaled latent tensor into an RGB image (B, 3, H, W) in [0, 1]."""
        ...
