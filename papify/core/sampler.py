"""DiscreteFlow noise schedule, Noise Scale Adaptation (Eq. 10), and Full PAP Update sampler."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

SD_REFERENCE_FLOW_SHIFT: float = 3.0


def shift_to_mu(shift: float) -> float:
    """Convert a multiplicative Rectified Flow shift m > 0 to exponential shift mu = ln(m)."""
    shift_val = float(shift)
    if shift_val <= 0.0:
        raise ValueError(f"Flow shift must be positive, got {shift}.")
    return math.log(shift_val)


def mu_to_shift(mu: float) -> float:
    """Convert an exponential shift parameter mu to its equivalent multiplicative shift m = exp(mu)."""
    return math.exp(float(mu))


def adapt_mu_for_pap(mu_ref: float, shift_factor: float) -> float:
    """Adapt an exponential shift mu_ref by multiplicative factor k: mu_PAP = mu_ref + ln(k)."""
    factor_val = float(shift_factor)
    if factor_val <= 0.0:
        raise ValueError(f"shift_factor must be positive, got {shift_factor}.")
    return float(mu_ref) + math.log(factor_val)


def adapt_flow_shift(
    native_shift: float,
    target_shift: float,
    reference_shift: float = SD_REFERENCE_FLOW_SHIFT,
) -> float:
    """Scale a model's native Stage 1 shift by target_shift / reference_shift to match SD behavior."""
    native_val = float(native_shift)
    target_val = float(target_shift)
    ref_val = float(reference_shift)
    if native_val <= 0.0 or target_val <= 0.0 or ref_val <= 0.0:
        raise ValueError(
            "Flow shifts must be positive, got "
            f"native_shift={native_shift}, target_shift={target_shift}, reference_shift={reference_shift}."
        )
    return native_val * (target_val / ref_val)


def warp_sigmas_by_shift(sigmas: torch.Tensor, shift_factor: float) -> torch.Tensor:
    """Warp a 1D sigma schedule in [0, 1] by relative shift factor k = s2 / s1."""
    factor_val = float(shift_factor)
    if factor_val <= 0.0:
        raise ValueError(f"shift_factor must be positive, got {shift_factor}.")
    if sigmas.ndim != 1:
        raise ValueError(f"Expected 1D sigma tensor, got shape {tuple(sigmas.shape)}.")
    s = sigmas.float()  # (S,)
    warped = factor_val * s / (1.0 + (factor_val - 1.0) * s)  # (S,)
    warped = torch.where(s <= 0.0, torch.zeros_like(warped), warped)  # (S,)
    warped = torch.where(s >= 1.0, torch.ones_like(warped), warped)  # (S,)
    return warped.to(device=sigmas.device, dtype=sigmas.dtype)  # (S,)


def resolve_scheduler_native_shift(
    scheduler: Any,
    *,
    mu_ref: float | None = None,
    default_shift: float = SD_REFERENCE_FLOW_SHIFT,
) -> float:
    """Extract a diffusers flow scheduler's effective Stage 1 multiplicative shift."""
    cfg = getattr(scheduler, "config", None) if scheduler is not None else None
    if bool(getattr(cfg, "use_dynamic_shifting", False)):
        if mu_ref is None:
            return float(default_shift)
        time_shift_type = str(getattr(cfg, "time_shift_type", "exponential")).lower()
        if time_shift_type == "linear":
            mu_val = float(mu_ref)
            if mu_val <= 0.0:
                raise ValueError(f"Linear dynamic shift mu_ref must be positive, got {mu_ref}.")
            return mu_val
        return mu_to_shift(mu_ref)

    if cfg is not None:
        cfg_shift = getattr(cfg, "shift", None)
        if cfg_shift is not None and float(cfg_shift) > 0.0:
            return float(cfg_shift)

    if scheduler is not None:
        sched_shift = getattr(scheduler, "shift", None)
        if sched_shift is not None and float(sched_shift) > 0.0:
            return float(sched_shift)

    if mu_ref is not None:
        return mu_to_shift(mu_ref)

    return float(default_shift)


def build_diffusers_flow_sigmas(
    scheduler: Any,
    steps: int,
    effective_shift: float,
    *,
    device: torch.device | str = "cpu",
    unit_linspace: bool = True,
) -> torch.Tensor:
    """Build a descending sigma schedule for any flow scheduler at the requested effective_shift."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}.")
    shift_val = float(effective_shift)
    if shift_val <= 0.0:
        raise ValueError(f"effective_shift must be positive, got {effective_shift}.")

    if scheduler is not None and callable(getattr(scheduler, "set_timesteps", None)):
        sched_cls = type(scheduler)
        sched_cfg = getattr(scheduler, "config", None)
        cloned = False
        if sched_cfg is not None and callable(getattr(sched_cls, "from_config", None)):
            sched = sched_cls.from_config(sched_cfg)
            cloned = True
        else:
            sched = scheduler

        cfg = getattr(sched, "config", None)
        use_flow_sigmas = bool(getattr(cfg, "use_flow_sigmas", False))
        base_sigmas = None if use_flow_sigmas else np.linspace(1.0, 1.0 / float(steps), steps).tolist()

        if bool(getattr(cfg, "use_dynamic_shifting", False)):
            time_shift_type = str(getattr(cfg, "time_shift_type", "exponential")).lower()
            mu = shift_val if time_shift_type == "linear" else shift_to_mu(shift_val)
            sched.set_timesteps(num_inference_steps=steps, device=device, sigmas=base_sigmas, mu=mu)
            return sched.sigmas.detach().clone().to(device=device, dtype=torch.float32)  # (steps + 1,)

        if callable(getattr(sched, "set_shift", None)):
            orig_shift = getattr(sched, "_shift", None)
            try:
                sched.set_shift(shift_val)
                sched.set_timesteps(num_inference_steps=steps, device=device, sigmas=base_sigmas)
                return sched.sigmas.detach().clone().to(device=device, dtype=torch.float32)  # (steps + 1,)
            finally:
                if not cloned and orig_shift is not None:
                    sched.set_shift(orig_shift)

    sampling = ModelSamplingDiscreteFlow(shift=shift_val)
    if unit_linspace:
        t = torch.linspace(1.0, 1.0 / float(steps), steps, dtype=torch.float32)  # (steps,)
        sigs = sampling.sigma(t * 1000.0)  # (steps,)
        zero = sigs.new_zeros((1,))  # (1,)
        return torch.cat((sigs, zero), dim=0).to(device=device, dtype=torch.float32)  # (steps + 1,)
    return build_sigmas(sampling, steps, device=device)  # (steps + 1,)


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
