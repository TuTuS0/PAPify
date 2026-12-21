"""Lightweight unit tests for DiscreteFlow schedule, Eq. 10, and Full PAP Update sampler."""

from __future__ import annotations

import math

import pytest
import torch

from papify.core.sampler import (
    SD_REFERENCE_FLOW_SHIFT,
    ModelSamplingDiscreteFlow,
    adapt_flow_shift,
    adapt_mu_for_pap,
    build_diffusers_flow_sigmas,
    build_sigmas,
    build_stage2_sigmas,
    convert_sigma_shift,
    mu_to_shift,
    resolve_scheduler_native_shift,
    sample_euler_full_pap,
    shift_to_mu,
    to_d,
    warp_sigmas_by_shift,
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


def test_universal_flow_shift_math_helpers() -> None:
    assert SD_REFERENCE_FLOW_SHIFT == 3.0
    assert math.isclose(mu_to_shift(shift_to_mu(3.0)), 3.0, rel_tol=1e-6)
    assert math.isclose(mu_to_shift(shift_to_mu(12.0)), 12.0, rel_tol=1e-6)
    assert math.isclose(adapt_mu_for_pap(1.5, 4.0), 1.5 + math.log(4.0), rel_tol=1e-6)
    assert math.isclose(adapt_mu_for_pap(1.5, 2.0), 1.5 + math.log(2.0), rel_tol=1e-6)

    # SD 3.5 stays unchanged; other models scale proportionally by target/reference.
    assert math.isclose(adapt_flow_shift(3.0, 12.0), 12.0, rel_tol=1e-6)
    assert math.isclose(adapt_flow_shift(6.0, 12.0), 24.0, rel_tol=1e-6)
    assert math.isclose(adapt_flow_shift(5.5, 24.0), 44.0, rel_tol=1e-6)

    sigmas = torch.tensor([1.0, 0.6, 0.25, 0.0], dtype=torch.float32)  # (4,)
    warped = warp_sigmas_by_shift(sigmas, 4.0)  # (4,)
    assert float(warped[0]) == 1.0
    assert float(warped[-1]) == 0.0
    assert math.isclose(float(warped[1]), convert_sigma_shift(0.6, 3.0, 12.0), rel_tol=1e-6)
    assert math.isclose(float(warped[2]), convert_sigma_shift(0.25, 3.0, 12.0), rel_tol=1e-6)

    with pytest.raises(ValueError):
        shift_to_mu(0.0)
    with pytest.raises(ValueError):
        adapt_mu_for_pap(1.0, -1.0)
    with pytest.raises(ValueError):
        adapt_flow_shift(0.0, 12.0)
    with pytest.raises(ValueError):
        warp_sigmas_by_shift(sigmas, 0.0)
    with pytest.raises(ValueError):
        warp_sigmas_by_shift(torch.zeros((2, 2)), 2.0)


def test_resolve_and_build_diffusers_flow_sigmas() -> None:
    sched_mod = pytest.importorskip("diffusers.schedulers")
    FlowMatchEulerDiscreteScheduler = sched_mod.FlowMatchEulerDiscreteScheduler

    # 1. Exponential dynamic shifting (FLUX.2 Klein style)
    exp_sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="exponential")
    mu_ref = 1.702
    native_exp = resolve_scheduler_native_shift(exp_sched, mu_ref=mu_ref)
    assert math.isclose(native_exp, math.exp(mu_ref), rel_tol=1e-6)

    eff_shift = adapt_flow_shift(native_exp, 12.0, SD_REFERENCE_FLOW_SHIFT)
    s_exp = build_diffusers_flow_sigmas(exp_sched, steps=50, effective_shift=eff_shift)  # (51,)
    expected_m = math.exp(mu_ref + math.log(4.0))
    t = torch.linspace(1.0, 1.0 / 50.0, 50, dtype=torch.float32)  # (50,)
    expected = torch.cat([expected_m * t / (1.0 + (expected_m - 1.0) * t), torch.zeros(1)])  # (51,)
    assert torch.allclose(s_exp, expected, atol=1e-6)
    assert getattr(exp_sched, "num_inference_steps", None) is None

    # 2. Linear dynamic shifting
    lin_sched = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="linear")
    native_lin = resolve_scheduler_native_shift(lin_sched, mu_ref=2.5)
    assert math.isclose(native_lin, 2.5, rel_tol=1e-6)
    s_lin = build_diffusers_flow_sigmas(lin_sched, steps=20, effective_shift=10.0)  # (21,)
    assert s_lin.shape == (21,) and float(s_lin[-1]) == 0.0
    t20 = torch.linspace(1.0, 1.0 / 20.0, 20, dtype=torch.float32)  # (20,)
    exp_lin = torch.cat([10.0 / (10.0 + (1.0 / t20 - 1.0)), torch.zeros(1)])  # (21,)
    assert torch.allclose(s_lin, exp_lin, atol=1e-6)

    # 3. Static shift scheduler (Lumina-Image 2.0 style, shift=6.0)
    static_sched = FlowMatchEulerDiscreteScheduler(shift=6.0, use_dynamic_shifting=False)
    assert math.isclose(resolve_scheduler_native_shift(static_sched), 6.0, rel_tol=1e-6)
    s_static = build_diffusers_flow_sigmas(static_sched, steps=30, effective_shift=24.0)  # (31,)
    assert s_static.shape == (31,) and float(s_static[-1]) == 0.0
    assert math.isclose(float(static_sched.shift), 6.0, rel_tol=1e-6)
    t30 = torch.linspace(1.0, 1.0 / 30.0, 30, dtype=torch.float32)  # (30,)
    exp_static = torch.cat([24.0 * t30 / (1.0 + 23.0 * t30), torch.zeros(1)])  # (31,)
    assert torch.allclose(s_static, exp_static, atol=1e-6)

    # 4. Mock fallback without scheduler
    assert math.isclose(resolve_scheduler_native_shift(None, mu_ref=1.2), math.exp(1.2), rel_tol=1e-6)
    assert math.isclose(resolve_scheduler_native_shift(None), SD_REFERENCE_FLOW_SHIFT, rel_tol=1e-6)
