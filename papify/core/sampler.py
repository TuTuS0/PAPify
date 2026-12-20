"""DiscreteFlow noise schedule, Noise Scale Adaptation (Eq. 10), and Full PAP Update sampler."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from tqdm import tqdm


class ModelSamplingDiscreteFlow(torch.nn.Module):
    """Timestep/sigma scheduler helper for Rectified Flow models (SD 3.5)."""

    def __init__(self, shift: float = 1.0) -> None:
        super().__init__()
        if shift <= 0.0:
            raise ValueError(f"Flow shift must be positive, got {shift}.")
        self.shift = float(shift)
        timesteps = 1000
        ts = self.sigma(torch.arange(1, timesteps + 1, 1, dtype=torch.float32))  # (1000,)
        self.register_buffer("sigmas", ts)

    @property
    def sigma_min(self) -> torch.Tensor:
        return self.sigmas[0]  # ()

    @property
    def sigma_max(self) -> torch.Tensor:
        return self.sigmas[-1]  # ()

    def timestep(self, sigma: torch.Tensor) -> torch.Tensor:
        return sigma * 1000.0  # (...)

    def sigma(self, timestep: torch.Tensor) -> torch.Tensor:
        t = timestep / 1000.0  # (...)
        if self.shift == 1.0:
            return t  # (...)
        return self.shift * t / (1.0 + (self.shift - 1.0) * t)  # (...)

    def calculate_denoised(
        self,
        sigma: torch.Tensor,
        model_output: torch.Tensor,
        model_input: torch.Tensor,
    ) -> torch.Tensor:
        sigma_view = sigma.view(sigma.shape[:1] + (1,) * (model_output.ndim - 1))  # (B,) -> (B, 1, 1, 1)
        return model_input - model_output * sigma_view  # (B, C, H, W)

    def noise_scaling(
        self,
        sigma: torch.Tensor,
        noise: torch.Tensor,
        latent_image: torch.Tensor,
    ) -> torch.Tensor:
        return sigma * noise + (1.0 - sigma) * latent_image  # (B, C, H, W)


def build_sigmas(
    sampling: ModelSamplingDiscreteFlow,
    steps: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build descending DiscreteFlow sigma schedule ending with 0.0."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    start = sampling.timestep(sampling.sigma_max)  # ()
    end = sampling.timestep(sampling.sigma_min)  # ()
    timesteps = torch.linspace(float(start), float(end), steps)  # (steps,)
    sigs = sampling.sigma(timesteps)  # (steps,)
    zero = sigs.new_zeros((1,))  # (1,)
    return torch.cat((sigs, zero), dim=0).to(device=device, dtype=torch.float32)  # (steps + 1,)


def convert_sigma_shift(
    sigma: float,
    flow_shift_from: float,
    flow_shift_to: float,
) -> float:
    """Map sigma from flow_shift_from to flow_shift_to (Noise Scale Adaptation, Eq. 10)."""
    if flow_shift_from <= 0.0 or flow_shift_to <= 0.0:
        raise ValueError(
            f"Flow shifts must be positive, got flow_shift_from={flow_shift_from}, flow_shift_to={flow_shift_to}."
        )
    ratio = flow_shift_to / flow_shift_from
    return ratio * sigma / (1.0 + (ratio - 1.0) * sigma)


def build_stage2_sigmas(
    sigmas: torch.Tensor,
    t_start_ref: float,
    t_end_ref: float,
    flow_shift_1: float,
    flow_shift_2: float,
) -> torch.Tensor:
    """Slice Stage 2 sigma schedule from reference [t_start_ref, t_end_ref] mapped to flow_shift_2."""
    if sigmas.dim() != 1 or sigmas.numel() < 2:
        raise ValueError(f"Expected 1D sigma tensor with length >= 2, got shape {tuple(sigmas.shape)}.")
    sigmas_without_one = sigmas[sigmas < 1.0]  # (S,) -> (S_without_one,)
    t_start = convert_sigma_shift(t_start_ref, flow_shift_1, flow_shift_2)
    t_end = convert_sigma_shift(t_end_ref, flow_shift_1, flow_shift_2)
    t_start_idx = torch.argmin(torch.abs(sigmas_without_one - t_start))  # (S_without_one,) -> ()
    t_end_idx = torch.argmin(torch.abs(sigmas_without_one - t_end))  # (S_without_one,) -> ()
    passage_sigmas = sigmas_without_one[t_start_idx : t_end_idx + 1]  # (S_without_one,) -> (S_passage,)
    if t_start_ref == 1.0:
        passage_sigmas = torch.cat(
            (passage_sigmas.new_tensor([1.0]), passage_sigmas), dim=0
        )  # (1,) + (S_passage,) -> (S_passage + 1,)
    return passage_sigmas


def append_dims(x: torch.Tensor, target_dims: int) -> torch.Tensor:
    """Append singleton dimensions to x until it has target_dims dimensions."""
    dims_to_append = target_dims - x.ndim
    if dims_to_append < 0:
        raise ValueError(f"Cannot append negative dimensions: x.ndim={x.ndim}, target_dims={target_dims}.")
    return x[(...,) + (None,) * dims_to_append]  # (...) -> (..., 1, ...)


def to_d(x: torch.Tensor, sigma: torch.Tensor, denoised: torch.Tensor) -> torch.Tensor:
    """Convert a denoiser prediction x0 to a Karras/Rectified-Flow ODE derivative."""
    return (x - denoised) / append_dims(sigma, x.ndim)  # (B, C, H, W)


def sample_euler_stage1(
    denoiser: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    sigmas: torch.Tensor,
    progress: bool = False,
    step_callback: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Standard Rectified Flow Euler sampling for Stage 1 reference generation."""
    s_in = x.new_ones([x.shape[0]])  # (B,)
    total_steps = len(sigmas) - 1
    iterator = tqdm(range(total_steps), desc="Stage 1 (Reference)", disable=not progress)

    for i in iterator:
        sigma_hat = sigmas[i]  # ()
        sigma_next = sigmas[i + 1]  # ()
        denoised = denoiser(x, sigma_hat * s_in)  # (B, 16, H/8, W/8)
        d = to_d(x, sigma_hat, denoised)  # (B, 16, H/8, W/8)
        x = x + d * (sigma_next - sigma_hat)  # (B, 16, H/8, W/8)
        if step_callback is not None:
            step_callback(i + 1, total_steps)

    return x  # (B, 16, H/8, W/8)


def sample_euler_full_pap(
    denoiser: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    noise: torch.Tensor,
    sigmas: torch.Tensor,
    do_pixel_art: bool,
    pap_skip: int,
    record_gif: bool,
    apply_pap_step: Callable[[torch.Tensor, bool, torch.Tensor], torch.Tensor],
    progress: bool = False,
    step_callback: Callable[[int, int], None] | None = None,
    extra_args: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Stage 2 sampler: Full PAP Update on PAP steps, standard Euler otherwise."""
    if pap_skip < 1:
        raise ValueError(f"pap_skip must be >= 1, got {pap_skip}.")
    kwargs = extra_args or {}
    s_in = x.new_ones([x.shape[0]])  # (B,)
    total_steps = len(sigmas) - 1
    iterator = tqdm(range(total_steps), desc="Stage 2 (PAP Refine)", disable=not progress)

    for i in iterator:
        sigma_hat = sigmas[i]  # ()
        sigma_next = sigmas[i + 1]  # ()
        denoised = denoiser(x, sigma_hat * s_in, **kwargs)  # (B, 16, H/8, W/8)

        pap_active = do_pixel_art and (i % pap_skip == 0)
        if pap_active or record_gif:
            denoised = apply_pap_step(denoised, pap_active, x)  # (B, 16, H/8, W/8) -> (B, 16, H/8, W/8)

        if pap_active:
            # Full PAP Update (Eq. 7): replace clean estimate with PAP-projected latent, reusing Stage 2 noise.
            x = (1.0 - sigma_next) * denoised + sigma_next * noise  # (B, 16, H/8, W/8)
        else:
            # Standard Rectified Flow Euler step (Eq. 4).
            d = to_d(x, sigma_hat, denoised)  # (B, 16, H/8, W/8)
            x = x + d * (sigma_next - sigma_hat)  # (B, 16, H/8, W/8)

        if step_callback is not None:
            step_callback(i + 1, total_steps)

    if sigmas[-1] == 0:
        return x  # (B, 16, H/8, W/8)
    # When stopping early (t_end > 0), return the clean-latent estimate at the final sigma.
    return denoiser(x, sigmas[-1] * s_in, **kwargs)  # (B, 16, H/8, W/8)
