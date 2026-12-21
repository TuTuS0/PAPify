"""Model-agnostic two-stage PAPify algorithm.

Contains ONLY the PAPify pipeline logic (Stage 1 reference generation,
initial PAP projection + optional FP32 k-means palette extraction, Eq. 10
Noise Scale Adaptation, and Stage 2 Full PAP Update refinement). Model-specific
details live behind the `DiffusionBackbone` protocol in `papify/backbones/`.

`run_stage1` and `run_stage2` remain strictly decoupled so V2 Image-to-Pixel-Art
plugs directly into `run_stage2`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any

import torch

from papify.core.backbone import DiffusionBackbone
from papify.core.config import (
    DEFAULT_MODEL_ID,
    PAPConfig,
    PAPifyOutput,
    infer_backbone_type,
    resolve_model_id,
)
from papify.core.pap_operator import apply_pap_batch, extract_kmeans_palettes, is_palette_batch
from papify.core.sampler import (
    SD_REFERENCE_FLOW_SHIFT,
    ModelSamplingDiscreteFlow,
    adapt_flow_shift,
    build_sigmas,
    build_stage2_sigmas,
    sample_euler_full_pap,
    sample_euler_stage1,
)
from papify.palettes.presets import RGBColor
from papify.utils.io import tensor_to_pil, to_native_pixel_art
from papify.utils.vram import flush_vram


def _resolve_seeds(seed: int, seed_mode: str, count: int) -> list[int]:
    if seed_mode == "roll":
        return [seed + idx for idx in range(count)]
    if seed_mode == "rand":
        return [int(torch.randint(0, 100_000, (1,)).item()) for _ in range(count)]  # (1,) -> ()
    return [seed for _ in range(count)]


class PAPifyPipeline:
    """Two-stage Text-to-Pixel-Art PAPify pipeline over any `DiffusionBackbone`."""

    def __init__(self, backbone: DiffusionBackbone) -> None:
        self.backbone = backbone

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        low_vram: bool | None = None,
        use_t5: bool = False,
        hf_token: str | None = None,
    ) -> PAPifyPipeline:
        """Load the appropriate backbone (FLUX.2 Klein 4B or SD 3.5 Medium) from model_id."""
        resolved_id = resolve_model_id(model_id)
        backbone_type = infer_backbone_type(resolved_id)

        if backbone_type == "lumina2":
            from papify.backbones.lumina2 import Lumina2Backbone

            backbone: DiffusionBackbone = Lumina2Backbone.from_pretrained(
                model_id=resolved_id,
                device=device,
                low_vram=low_vram,
                hf_token=hf_token,
            )
        elif backbone_type == "flux2_klein":
            from papify.backbones.flux2_klein import Flux2KleinBackbone

            backbone = Flux2KleinBackbone.from_pretrained(
                model_id=resolved_id,
                device=device,
                low_vram=low_vram,
                hf_token=hf_token,
            )
        else:
            from papify.backbones.sd35 import SD35Backbone

            backbone = SD35Backbone.from_pretrained(
                model_id=resolved_id,
                device=device,
                low_vram=low_vram,
                use_t5=use_t5,
                hf_token=hf_token,
            )
        return cls(backbone=backbone)

    @property
    def execution_device(self) -> torch.device:
        return self.backbone.execution_device

    def _autocast_ctx(self, device: torch.device) -> Any:
        if device.type == "cuda":
            dtype = getattr(self.backbone, "autocast_dtype", torch.float16)
            if dtype in (torch.float16, torch.bfloat16):
                return torch.autocast("cuda", dtype=dtype)
        return nullcontext()

    def _resolve_backbone_shifts(self, config: PAPConfig) -> tuple[float, float]:
        """Adapt SD-referenced Stage 1/2 flow shifts to the backbone's native shift scale."""
        flow_shift_1 = float(config.flow_shift_1)
        flow_shift_2 = float(config.flow_shift_2)  # type: ignore[arg-type]
        native_fn = getattr(self.backbone, "native_flow_shift", None)
        if not callable(native_fn):
            return flow_shift_1, flow_shift_2
        native_shift = float(native_fn(int(config.width), int(config.height), config.steps))  # type: ignore[arg-type]
        effective_shift_1 = adapt_flow_shift(native_shift, flow_shift_1, SD_REFERENCE_FLOW_SHIFT)
        effective_shift_2 = adapt_flow_shift(native_shift, flow_shift_2, SD_REFERENCE_FLOW_SHIFT)
        return effective_shift_1, effective_shift_2

    def _build_backbone_sigmas(
        self,
        sampling: ModelSamplingDiscreteFlow,
        steps: int,
        device: torch.device,
    ) -> torch.Tensor:
        builder = getattr(self.backbone, "build_sigmas", None)
        if callable(builder):
            return builder(sampling, steps, device=device)  # (steps + 1,)
        return build_sigmas(sampling, steps, device=device)  # (steps + 1,)

    def _generate_noise_batch(
        self,
        seeds: Sequence[int],
        shape: tuple[int, int, int, int],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Generate deterministic CPU-seeded Gaussian noise for each batch item."""
        _, channels, lat_h, lat_w = shape
        noises: list[torch.Tensor] = []
        for seed_val in seeds:
            generator = torch.Generator(device="cpu").manual_seed(int(seed_val))
            sample = torch.randn(
                (1, channels, lat_h, lat_w),
                dtype=torch.float32,
                generator=generator,
                device="cpu",
            )  # (1, C, H_lat, W_lat)
            noises.append(sample)
        return torch.cat(noises, dim=0).to(device=device, dtype=dtype)  # (B, C, H_lat, W_lat)

    def run_stage1(
        self,
        prompts: Sequence[str],
        config: PAPConfig,
        seeds: Sequence[int],
        cond: Any = None,
        progress: bool = False,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        """Stage 1: generate semantically rich reference image x0 (B, 3, H, W) in [0, 1]."""
        device = self.execution_device
        batch_len = len(prompts)
        if len(seeds) != batch_len:
            raise ValueError(f"Expected {batch_len} seeds, got {len(seeds)}.")

        if cond is None:
            cond = self.backbone.encode_prompts(prompts, negative_prompt=config.negative_prompt)

        effective_shift_1, _ = self._resolve_backbone_shifts(config)
        sampling = ModelSamplingDiscreteFlow(shift=effective_shift_1).to(device)
        sigmas_stage1 = self._build_backbone_sigmas(sampling, config.steps, device=device)  # (steps + 1,)

        lat_shape = self.backbone.latent_shape(batch_len, int(config.width), int(config.height))  # type: ignore[arg-type]
        noise_stage1 = self._generate_noise_batch(seeds, lat_shape, torch.float32, device)  # (B, C, H_lat, W_lat)
        empty_latent = torch.zeros(lat_shape, dtype=torch.float32, device=device)  # (B, C, H_lat, W_lat)
        x_init = sampling.noise_scaling(sigmas_stage1[0], noise_stage1, empty_latent)  # (B, C, H_lat, W_lat)

        stage1_denoiser = self.backbone.make_denoiser(
            cond=cond,
            sampling=sampling,
            cfg_scale=config.cfg_scale,
            steps=config.steps,
            stage=1,
            skip_layer_config=config.skip_layer_config,
        )

        with torch.no_grad(), self._autocast_ctx(device):
            x0_latent = sample_euler_stage1(
                stage1_denoiser,
                x_init,
                sigmas_stage1,
                progress=progress,
                step_callback=step_callback,
            )  # (B, C, H_lat, W_lat)
            image_x0 = self.backbone.decode_latent(x0_latent)  # (B, C, H_lat, W_lat) -> (B, 3, H, W)

        return image_x0  # (B, 3, H, W)

    def run_stage2(
        self,
        image_x0: torch.Tensor,
        prompts: Sequence[str],
        config: PAPConfig,
        seeds: Sequence[int],
        cond: Any = None,
        progress: bool = False,
        step_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Stage 2: PAP-constrained refinement using Noise Scale Adaptation & Full PAP Update."""
        device = self.execution_device
        batch_len = image_x0.shape[0]
        if len(prompts) != batch_len or len(seeds) != batch_len:
            raise ValueError(
                f"Batch mismatch: image_x0={batch_len}, prompts={len(prompts)}, seeds={len(seeds)}."
            )

        if cond is None:
            cond = self.backbone.encode_prompts(prompts, negative_prompt=config.negative_prompt)

        pixel_size = int(config.pixel_size)  # type: ignore[arg-type]
        _, effective_shift_2 = self._resolve_backbone_shifts(config)
        palette_setting = config.palette
        image_x0 = image_x0.to(device=device, dtype=torch.float32)  # (B, 3, H, W)

        gif_pred: list[torch.Tensor] = []
        gif_noisy: list[torch.Tensor] = []

        with torch.no_grad(), self._autocast_ctx(device):
            # 1. Initial PAP projection & optional FP32 diversity-weighted k-means palette extraction.
            if isinstance(palette_setting, int):
                image_x0_pap = apply_pap_batch(image_x0, pixel_size, None, config.do_pixel_art)  # (B, 3, H, W)
                if config.do_pixel_art:
                    disable_ctx = torch.autocast("cuda", enabled=False) if device.type == "cuda" else nullcontext()
                    with disable_ctx:
                        batch_palette: Any = extract_kmeans_palettes(
                            image_x0_pap,
                            pixel_size=pixel_size,
                            k=palette_setting,
                            n_iter=config.kmeans_iters,
                            diversity=config.kmeans_diversity,
                        )
                    image_x0_pap = apply_pap_batch(image_x0_pap, pixel_size, batch_palette, True)  # (B, 3, H, W)
                else:
                    batch_palette = None
            else:
                batch_palette = palette_setting
                image_x0_pap = apply_pap_batch(image_x0, pixel_size, batch_palette, config.do_pixel_art)  # (B, 3, H, W)

            x0_pap = self.backbone.encode_image(image_x0_pap).to(device=device)  # (B, 3, H, W) -> (B, C, H_lat, W_lat)

            # 2. Stage 2 shifted sigma schedule (Noise Scale Adaptation, Eq. 10).
            sampling_stage2 = ModelSamplingDiscreteFlow(shift=effective_shift_2).to(device)
            sigmas_stage2 = self._build_backbone_sigmas(sampling_stage2, config.steps, device=device)  # (steps + 1,)
            passage_sigmas = build_stage2_sigmas(
                sigmas_stage2,
                t_start_ref=config.t_start,
                t_end_ref=config.t_end,
                flow_shift_1=config.flow_shift_1,
                flow_shift_2=effective_shift_2,
            )  # (S_passage,)

            noise_stage2 = self._generate_noise_batch(
                seeds,
                tuple(x0_pap.shape),  # type: ignore[arg-type]
                torch.float32,
                device,
            )  # (B, C, H_lat, W_lat)
            x0_pap_noisy = sampling_stage2.noise_scaling(
                passage_sigmas[0],
                noise_stage2,
                x0_pap,
            )  # (B, C, H_lat, W_lat)

            # 3. Stage 2 denoiser (no Skip Layer Guidance in Stage 2).
            stage2_denoiser = self.backbone.make_denoiser(
                cond=cond,
                sampling=sampling_stage2,
                cfg_scale=config.cfg_scale,
                steps=config.steps,
                stage=2,
                skip_layer_config=None,
            )

            def apply_pap_step(denoised: torch.Tensor, pap_active: bool, noisy: torch.Tensor) -> torch.Tensor:
                image = self.backbone.decode_latent(denoised)  # (B, C, H_lat, W_lat) -> (B, 3, H, W)
                if pap_active:
                    image = apply_pap_batch(image, pixel_size, batch_palette, config.do_pixel_art)  # (B, 3, H, W)
                if config.record_gif:
                    gif_pred.append(image.detach().cpu())  # (B, 3, H, W)
                    gif_noisy.append(self.backbone.decode_latent(noisy).detach().cpu())  # (B, 3, H, W)
                if pap_active:
                    return self.backbone.encode_image(image).to(device=denoised.device)  # (B, 3, H, W) -> (B, C, H_lat, W_lat)
                return denoised  # (B, C, H_lat, W_lat)

            # 4. Full PAP Update loop + final PAP projection.
            x_end = sample_euler_full_pap(
                denoiser=stage2_denoiser,
                x=x0_pap_noisy,
                noise=noise_stage2,
                sigmas=passage_sigmas,
                do_pixel_art=config.do_pixel_art,
                pap_skip=config.k_skip,
                record_gif=config.record_gif,
                apply_pap_step=apply_pap_step,
                progress=progress,
                step_callback=step_callback,
            )  # (B, C, H_lat, W_lat)

            image_x_end = self.backbone.decode_latent(x_end)  # (B, C, H_lat, W_lat) -> (B, 3, H, W)
            image_x_end_pap = apply_pap_batch(image_x_end, pixel_size, batch_palette, config.do_pixel_art)  # (B, 3, H, W)

        return {
            "image_x0_pap": image_x0_pap.detach().cpu(),  # (B, 3, H, W)
            "image_x_end": image_x_end.detach().cpu(),  # (B, 3, H, W)
            "image_x_end_pap": image_x_end_pap.detach().cpu(),  # (B, 3, H, W)
            "batch_palette": batch_palette,
            "gif_pred": gif_pred,
            "gif_noisy": gif_noisy,
        }

    def generate(
        self,
        prompts: Sequence[str],
        config: PAPConfig | None = None,
        progress: bool = False,
        stage_callback: Callable[[str, int, int], None] | None = None,
    ) -> list[PAPifyOutput]:
        """Generate pixel art from one or more text prompts (Text-to-Pixel-Art V1)."""
        prompt_list = list(prompts)
        if not prompt_list:
            raise ValueError("prompts must contain at least one prompt.")
        cfg = config if config is not None else PAPConfig()
        pixel_size = int(cfg.pixel_size)  # type: ignore[arg-type]
        grid_dims = (int(cfg.width) // pixel_size, int(cfg.height) // pixel_size)  # type: ignore[arg-type]

        seeds = _resolve_seeds(cfg.seed, cfg.seed_mode, len(prompt_list))
        cb1 = (lambda step, total: stage_callback("stage1", step, total)) if stage_callback else None
        cb2 = (lambda step, total: stage_callback("stage2", step, total)) if stage_callback else None

        outputs: list[PAPifyOutput] = []
        try:
            flush_vram()
            cond = self.backbone.encode_prompts(prompt_list, negative_prompt=cfg.negative_prompt)

            image_x0 = self.run_stage1(
                prompts=prompt_list,
                config=cfg,
                seeds=seeds,
                cond=cond,
                progress=progress,
                step_callback=cb1,
            )  # (B, 3, H, W)
            flush_vram()
            stage2 = self.run_stage2(
                image_x0=image_x0,
                prompts=prompt_list,
                config=cfg,
                seeds=seeds,
                cond=cond,
                progress=progress,
                step_callback=cb2,
            )

            image_x0_cpu = image_x0.detach().cpu()  # (B, 3, H, W)
            batch_palette = stage2["batch_palette"]

            for idx in range(len(prompt_list)):
                final_pil = tensor_to_pil(stage2["image_x_end_pap"][idx : idx + 1])  # (1, 3, H, W) -> PIL
                native_pil = to_native_pixel_art(final_pil, pixel_size=pixel_size)

                if is_palette_batch(batch_palette):
                    pal_i: list[RGBColor] | None = batch_palette[idx]
                elif batch_palette is None:
                    pal_i = None
                else:
                    pal_i = [(int(c[0]), int(c[1]), int(c[2])) for c in batch_palette]

                gif_pred_pil = (
                    [tensor_to_pil(frame[idx : idx + 1]) for frame in stage2["gif_pred"]]
                    if cfg.record_gif
                    else []
                )
                gif_noisy_pil = (
                    [tensor_to_pil(frame[idx : idx + 1]) for frame in stage2["gif_noisy"]]
                    if cfg.record_gif
                    else []
                )

                outputs.append(
                    PAPifyOutput(
                        image=final_pil,
                        native_image=native_pil,
                        seed=seeds[idx],
                        palette=pal_i,
                        grid_size=grid_dims,
                        pixel_size=pixel_size,
                        x0=tensor_to_pil(image_x0_cpu[idx : idx + 1]) if cfg.save_intermediates else None,
                        x0_pap=tensor_to_pil(stage2["image_x0_pap"][idx : idx + 1]) if cfg.save_intermediates else None,
                        x_end=tensor_to_pil(stage2["image_x_end"][idx : idx + 1]) if cfg.save_intermediates else None,
                        gif_pred=gif_pred_pil,
                        gif_noisy=gif_noisy_pil,
                    )
                )
        finally:
            flush_vram()

        return outputs

    def generate_one(
        self,
        prompt: str,
        config: PAPConfig | None = None,
        progress: bool = False,
        stage_callback: Callable[[str, int, int], None] | None = None,
    ) -> PAPifyOutput:
        """Convenience wrapper to generate a single Text-to-Pixel-Art output."""
        return self.generate([prompt], config=config, progress=progress, stage_callback=stage_callback)[0]
