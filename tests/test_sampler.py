"""Lightweight unit tests for DiscreteFlow schedule, Eq. 10, and Full PAP Update sampler."""

from __future__ import annotations

import math

import pytest
import torch

from papify.core.sampler import (
    ModelSamplingDiscreteFlow,
    build_sigmas,
    build_stage2_sigmas,
    convert_sigma_shift,
    sample_euler_full_pap,
    to_d,
)


def test_model_sampling_discrete_flow() -> None:
    sampling = ModelSamplingDiscreteFlow(shift=3.0)
    assert sampling.sigmas.shape == (1000,)
    assert math.isclose(float(sampling.sigma(torch.tensor(500.0))), 3.0 * 0.5 / (1.0 + 2.0 * 0.5), rel_tol=1e-6)
    sigmas = build_sigmas(sampling, steps=50)  # (51,)
    assert sigmas.shape == (51,)
    assert float(sigmas[-1]) == 0.0
    assert torch.all(sigmas[:-1] >= sigmas[1:])


def test_convert_sigma_shift_eq10() -> None:
    assert math.isclose(convert_sigma_shift(0.6, 3.0, 3.0), 0.6, rel_tol=1e-6)
    expected = 4.0 * 0.6 / (1.0 + 3.0 * 0.6)
    assert math.isclose(convert_sigma_shift(0.6, 3.0, 12.0), expected, rel_tol=1e-6)
    assert math.isclose(convert_sigma_shift(0.0, 3.0, 12.0), 0.0, abs_tol=1e-7)
    assert math.isclose(convert_sigma_shift(1.0, 3.0, 12.0), 1.0, rel_tol=1e-6)


def test_build_stage2_sigmas_properties() -> None:
    sampling = ModelSamplingDiscreteFlow(shift=12.0)
    sigmas = build_sigmas(sampling, steps=50)  # (51,)
    passage = build_stage2_sigmas(sigmas, t_start_ref=0.6, t_end_ref=0.0, flow_shift_1=3.0, flow_shift_2=12.0)  # (S,)
    assert passage.ndim == 1
    assert passage.numel() >= 2
    assert float(passage[-1]) == 0.0
    assert torch.all(passage[:-1] > passage[1:])
    target_start = convert_sigma_shift(0.6, 3.0, 12.0)
    assert abs(float(passage[0]) - target_start) < 0.08


def test_sample_euler_full_pap_updates_and_noise_reuse() -> None:
    sigmas = torch.tensor([0.8, 0.6, 0.4, 0.2, 0.0], dtype=torch.float32)  # (5,)
    x_init = torch.full((1, 4, 2, 2), 1.0, dtype=torch.float32)  # (1, 4, 2, 2)
    noise = torch.full((1, 4, 2, 2), 2.0, dtype=torch.float32)  # (1, 4, 2, 2)
    pap_calls: list[tuple[int, bool]] = []
    step_idx = {"i": 0}

    def dummy_denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return torch.full_like(x, 0.5)  # (1, 4, 2, 2)

    def apply_pap_step(denoised: torch.Tensor, pap_active: bool, noisy: torch.Tensor) -> torch.Tensor:
        pap_calls.append((step_idx["i"], pap_active))
        if pap_active:
            return torch.full_like(denoised, 0.25)  # (1, 4, 2, 2)
        return denoised  # (1, 4, 2, 2)

    def on_step(done: int, total: int) -> None:
        step_idx["i"] = done

    out = sample_euler_full_pap(
        denoiser=dummy_denoiser,
        x=x_init.clone(),
        noise=noise,
        sigmas=sigmas,
        do_pixel_art=True,
        pap_skip=2,
        record_gif=True,
        apply_pap_step=apply_pap_step,
        step_callback=on_step,
    )  # (1, 4, 2, 2)

    assert pap_calls == [(0, True), (1, False), (2, True), (3, False)]

    # Step 0 (PAP active): x = (1 - 0.6)*0.25 + 0.6*2.0
    x = (1.0 - 0.6) * 0.25 + 0.6 * 2.0
    # Step 1 (Euler): d = (x - 0.5) / 0.6, x = x + d * (0.4 - 0.6)
    x = x + ((x - 0.5) / 0.6) * (0.4 - 0.6)
    # Step 2 (PAP active, reuses noise=2.0): x = (1 - 0.2)*0.25 + 0.2*2.0
    x = (1.0 - 0.2) * 0.25 + 0.2 * 2.0
    # Step 3 (Euler): d = (x - 0.5) / 0.2, x = x + d * (0.0 - 0.2) -> 0.5
    x = x + ((x - 0.5) / 0.2) * (0.0 - 0.2)

    assert torch.allclose(out, torch.full_like(out, x), atol=1e-6)


def test_sample_euler_full_pap_early_stop() -> None:
    sigmas = torch.tensor([0.8, 0.4], dtype=torch.float32)  # (2,)
    x_init = torch.zeros((1, 4, 2, 2), dtype=torch.float32)  # (1, 4, 2, 2)
    noise = torch.ones((1, 4, 2, 2), dtype=torch.float32)  # (1, 4, 2, 2)
    seen_sigmas: list[float] = []

    def denoiser(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        seen_sigmas.append(float(sigma[0]))
        return torch.full_like(x, 0.75)  # (1, 4, 2, 2)

    out = sample_euler_full_pap(
        denoiser=denoiser,
        x=x_init,
        noise=noise,
        sigmas=sigmas,
        do_pixel_art=False,
        pap_skip=2,
        record_gif=False,
        apply_pap_step=lambda d, a, n: d,
    )  # (1, 4, 2, 2)
    assert seen_sigmas == pytest.approx([0.8, 0.4])
    assert torch.allclose(out, torch.full_like(out, 0.75), atol=1e-6)


def test_to_d_formula() -> None:
    x = torch.tensor([[[[1.0]]]])  # (1, 1, 1, 1)
    denoised = torch.tensor([[[[0.2]]]])  # (1, 1, 1, 1)
    d = to_d(x, torch.tensor(0.4), denoised)  # (1, 1, 1, 1)
    assert math.isclose(float(d.item()), 2.0, rel_tol=1e-6)
