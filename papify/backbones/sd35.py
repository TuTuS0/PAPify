"""Stable Diffusion 3.5 Medium (diffusers) backbone adapter for PAPify.

All SD 3.5 / diffusers-specific logic (VAE scale/shift, CFG velocity-to-x0
conversion, Stage-1-only Skip Layer Guidance, optional T5-XXL disabling, and
Hugging Face gated-repo auth messaging) is isolated here.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch

from papify.core.config import DEFAULT_MODEL_ID, SkipLayerConfig
from papify.core.sampler import ModelSamplingDiscreteFlow
from papify.utils.vram import (
    DeviceInfo,
    configure_pipeline_memory,
    detect_device,
    flush_vram,
    should_direct_load_gpu,
)

DEFAULT_VAE_SCALE = 1.5305
DEFAULT_VAE_SHIFT = 0.0609
SPLIT_CFG_MIN_LATENT_PIXELS = 128 * 128

CondBundle = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _is_gated_auth_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    message = str(exc).lower()
    markers = ("gatedrepo", "401", "403", "unauthorized", "access to model", "restricted")
    return any(m in name or m in message for m in markers)


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message and "cuda" in message


def _strip_accelerate_hooks(module: Any) -> None:
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(module, recurse=True)
    except Exception:
        pass


class DiffusersSD3Denoiser:
    """Adapter exposing a diffusers SD3Transformer2DModel as an x0 denoiser with CFG & SLG."""

    def __init__(
        self,
        transformer: Any,
        sampling: ModelSamplingDiscreteFlow,
        prompt_embeds: torch.Tensor,
        pooled_prompt_embeds: torch.Tensor,
        negative_prompt_embeds: torch.Tensor,
        negative_pooled_prompt_embeds: torch.Tensor,
        cfg_scale: float,
        steps: int,
        skip_layer_config: SkipLayerConfig | None = None,
        split_cfg: bool = False,
    ) -> None:
        self.transformer = transformer
        self.sampling = sampling
        self.prompt_embeds = prompt_embeds  # (B, L, D)
        self.pooled_prompt_embeds = pooled_prompt_embeds  # (B, 2048)
        self.negative_prompt_embeds = negative_prompt_embeds  # (B, L, D)
        self.negative_pooled_prompt_embeds = negative_pooled_prompt_embeds  # (B, 2048)
        self.cfg_scale = float(cfg_scale)
        self.steps = int(steps)
        self.skip_layer_config = skip_layer_config
        self.split_cfg = bool(split_cfg)
        self.step = 0

        sig = inspect.signature(transformer.forward)
        self._supports_skip_layers = "skip_layers" in sig.parameters

    def _model_dtype(self) -> torch.dtype:
        dtype = getattr(self.transformer, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.prompt_embeds.dtype

    def _forward_velocity(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        skip_layers: list[int] | None = None,
    ) -> torch.Tensor:
        target_dtype = self._model_dtype()
        kwargs: dict[str, Any] = {
            "hidden_states": hidden_states.to(dtype=target_dtype),  # (N, 16, H/8, W/8)
            "timestep": timestep.to(dtype=torch.float32),  # (N,)
            "encoder_hidden_states": encoder_hidden_states.to(dtype=target_dtype),  # (N, L, D)
            "pooled_projections": pooled_projections.to(dtype=target_dtype),  # (N, 2048)
            "return_dict": False,
        }
        if skip_layers and self._supports_skip_layers:
            kwargs["skip_layers"] = skip_layers
        output = self.transformer(**kwargs)
        velocity = output[0] if isinstance(output, (tuple, list)) else output  # (N, 16, H/8, W/8)
        return velocity.float()  # (N, 16, H/8, W/8)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Predict clean latent x0 from noisy latent x and batch sigma."""
        timestep = self.sampling.timestep(sigma).float()  # (B,)
        use_split_cfg = self.split_cfg and (x.shape[-2] * x.shape[-1] >= SPLIT_CFG_MIN_LATENT_PIXELS)

        if use_split_cfg:
            # Run positive and negative branches sequentially at 1024x1024 to halve peak activation VRAM.
            vel_pos = self._forward_velocity(x, timestep, self.prompt_embeds, self.pooled_prompt_embeds)  # (B, 16, H/8, W/8)
            pos_out = self.sampling.calculate_denoised(sigma.float(), vel_pos, x.float())  # (B, 16, H/8, W/8)
            vel_neg = self._forward_velocity(
                x, timestep, self.negative_prompt_embeds, self.negative_pooled_prompt_embeds
            )  # (B, 16, H/8, W/8)
            neg_out = self.sampling.calculate_denoised(sigma.float(), vel_neg, x.float())  # (B, 16, H/8, W/8)
        else:
            x_pair = torch.cat([x, x], dim=0)  # (B, 16, H/8, W/8) -> (2B, 16, H/8, W/8)
            t_pair = torch.cat([timestep, timestep], dim=0)  # (B,) -> (2B,)
            emb_pair = torch.cat([self.prompt_embeds, self.negative_prompt_embeds], dim=0)  # (2B, L, D)
            pool_pair = torch.cat([self.pooled_prompt_embeds, self.negative_pooled_prompt_embeds], dim=0)  # (2B, 2048)

            vel_pair = self._forward_velocity(x_pair, t_pair, emb_pair, pool_pair)  # (2B, 16, H/8, W/8)
            denoised_pair = self.sampling.calculate_denoised(
                torch.cat([sigma, sigma], dim=0).float(),  # (B,) -> (2B,)
                vel_pair,
                x_pair.float(),
            )  # (2B, 16, H/8, W/8)
            pos_out, neg_out = denoised_pair.chunk(2, dim=0)  # (2B, 16, H/8, W/8) -> (B, 16, H/8, W/8), (B, 16, H/8, W/8)

        scaled = neg_out + (pos_out - neg_out) * self.cfg_scale  # (B, 16, H/8, W/8)

        slg = self.skip_layer_config
        if (
            slg is not None
            and slg.scale > 0.0
            and slg.layers
            and self._supports_skip_layers
            and (slg.start * self.steps) < self.step < (slg.end * self.steps)
        ):
            vel_skip = self._forward_velocity(
                x,
                timestep,
                self.prompt_embeds,
                self.pooled_prompt_embeds,
                skip_layers=list(slg.layers),
            )  # (B, 16, H/8, W/8)
            skip_denoised = self.sampling.calculate_denoised(
                sigma.float(),
                vel_skip,
                x.float(),
            )  # (B, 16, H/8, W/8)
            scaled = scaled + (pos_out - skip_denoised) * slg.scale  # (B, 16, H/8, W/8)

        self.step += 1
        return scaled.to(dtype=x.dtype)  # (B, 16, H/8, W/8)


class SD35Backbone:
    """DiffusionBackbone implementation backed by diffusers StableDiffusion3Pipeline."""

    def __init__(
        self,
        pipe: Any,
        device_info: DeviceInfo | None = None,
        model_id: str = DEFAULT_MODEL_ID,
        use_t5: bool = False,
        offload_text_encoders: bool = False,
    ) -> None:
        self.pipe = pipe
        self.device_info = device_info if device_info is not None else detect_device(preferred="cpu")
        self.model_id = model_id
        self.use_t5 = bool(use_t5)
        self._offload_text_encoders = bool(offload_text_encoders)

    def _text_encoders(self) -> list[Any]:
        encoders: list[Any] = []
        for attr in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            enc = getattr(self.pipe, attr, None)
            if enc is not None:
                encoders.append(enc)
        return encoders

    def _move_text_encoders(self, target_device: str | torch.device, *, strip_hooks: bool = False) -> None:
        for enc in self._text_encoders():
            if strip_hooks:
                _strip_accelerate_hooks(enc)
            if hasattr(enc, "to"):
                enc.to(target_device)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | None = None,
        low_vram: bool | None = None,
        use_t5: bool = False,
        hf_token: str | None = None,
    ) -> SD35Backbone:
        """Load SD 3.5 Medium from Hugging Face Hub with FP16 and VRAM-safe offloading."""
        from diffusers import StableDiffusion3Pipeline

        device_info = detect_device(preferred=device, low_vram=low_vram)
        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        direct_gpu = should_direct_load_gpu(device_info, use_t5=use_t5)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": device_info.dtype,
            "low_cpu_mem_usage": True,
            "use_safetensors": True,
        }
        if direct_gpu:
            load_kwargs["device_map"] = "cuda"
        if not use_t5:
            load_kwargs["text_encoder_3"] = None
            load_kwargs["tokenizer_3"] = None
        if token:
            load_kwargs["token"] = token

        flush_vram()
        try:
            try:
                pipe = StableDiffusion3Pipeline.from_pretrained(model_id, **load_kwargs)
            except (TypeError, NotImplementedError, RuntimeError) as exc:
                retry_cpu_offload = direct_gpu and (
                    (isinstance(exc, (TypeError, NotImplementedError)) and "device_map" in str(exc).lower())
                    or _is_cuda_oom(exc)
                )
                if not retry_cpu_offload:
                    raise
                flush_vram()
                load_kwargs.pop("device_map", None)
                direct_gpu = False
                pipe = StableDiffusion3Pipeline.from_pretrained(model_id, **load_kwargs)
        except Exception as exc:
            if _is_gated_auth_error(exc):
                raise RuntimeError(
                    f"Access denied for gated Hugging Face model '{model_id}'. "
                    "Accept the Stability AI license on Hugging Face and connect your token "
                    "using the Web UI setup banner, the HF_TOKEN environment variable, or --hf-token."
                ) from exc
            raise

        configure_pipeline_memory(pipe, device_info, already_on_device=direct_gpu)
        backbone = cls(
            pipe=pipe,
            device_info=device_info,
            model_id=model_id,
            use_t5=use_t5,
            offload_text_encoders=direct_gpu,
        )
        if direct_gpu:
            # Keep ~1.64 GiB of CLIP encoders off VRAM during diffusion & VAE decoding.
            backbone._move_text_encoders("cpu", strip_hooks=True)
        flush_vram()
        return backbone

    @property
    def execution_device(self) -> torch.device:
        if self._offload_text_encoders or self.device_info.device.startswith("cuda"):
            return torch.device(self.device_info.device)
        exec_dev = getattr(self.pipe, "_execution_device", None)
        if exec_dev is not None:
            return torch.device(exec_dev)
        return torch.device(self.device_info.device)

    def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]:
        return (batch_size, 16, height // 8, width // 8)

    def _vae_scale_and_shift(self) -> tuple[float, float]:
        vae_cfg = getattr(self.pipe.vae, "config", None)
        scale = float(getattr(vae_cfg, "scaling_factor", DEFAULT_VAE_SCALE))
        shift = float(getattr(vae_cfg, "shift_factor", DEFAULT_VAE_SHIFT))
        return scale, shift

    def _vae_dtype(self) -> torch.dtype:
        dtype = getattr(self.pipe.vae, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.device_info.dtype

    def _pad_missing_t5(self, embeds: torch.Tensor) -> torch.Tensor:
        """Ensure T5-XXL disabled conditioning appends zero tokens (B, 77, 4096)."""
        if not self.use_t5 and embeds.shape[1] == 77:
            zeros = torch.zeros(
                (embeds.shape[0], 77, embeds.shape[2]),
                dtype=embeds.dtype,
                device=embeds.device,
            )  # (B, 77, 4096)
            return torch.cat([embeds, zeros], dim=1)  # (B, 77, 4096) -> (B, 154, 4096)
        return embeds  # (B, L, D)

    def encode_prompts(self, prompts: Sequence[str], negative_prompt: str = "") -> CondBundle:
        """Encode prompts and negative prompt into SD3 conditioning tensors."""
        prompt_list = list(prompts)
        neg_list = [negative_prompt] * len(prompt_list)
        encode_kwargs: dict[str, Any] = {
            "prompt": prompt_list,
            "prompt_2": prompt_list,
            "prompt_3": prompt_list if self.use_t5 else None,
            "negative_prompt": neg_list,
            "negative_prompt_2": neg_list,
            "negative_prompt_3": neg_list if self.use_t5 else None,
            "do_classifier_free_guidance": True,
            "device": self.execution_device,
        }
        if not self.use_t5:
            encode_kwargs["max_sequence_length"] = 77
        if self._offload_text_encoders:
            self._move_text_encoders(self.execution_device)
        try:
            with torch.no_grad():
                prompt_embeds, neg_prompt_embeds, pooled, neg_pooled = self.pipe.encode_prompt(**encode_kwargs)
        finally:
            if self._offload_text_encoders:
                self._move_text_encoders("cpu")
                flush_vram()
        prompt_embeds = self._pad_missing_t5(prompt_embeds)  # (B, L, D)
        neg_prompt_embeds = self._pad_missing_t5(neg_prompt_embeds)  # (B, L, D)
        return prompt_embeds, pooled, neg_prompt_embeds, neg_pooled

    def make_denoiser(
        self,
        cond: CondBundle,
        sampling: ModelSamplingDiscreteFlow,
        cfg_scale: float,
        steps: int,
        stage: int,
        skip_layer_config: SkipLayerConfig | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Build an x0 denoiser; Skip Layer Guidance is applied in Stage 1 only."""
        prompt_embeds, pooled, neg_embeds, neg_pooled = cond
        return DiffusersSD3Denoiser(
            transformer=self.pipe.transformer,
            sampling=sampling,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=pooled,
            negative_prompt_embeds=neg_embeds,
            negative_pooled_prompt_embeds=neg_pooled,
            cfg_scale=cfg_scale,
            steps=steps,
            skip_layer_config=skip_layer_config if stage == 1 else None,
            split_cfg=bool(self.device_info.low_vram),
        )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode RGB tensors (B, 3, H, W) in [0, 1] into scaled SD3 latents deterministically."""
        scale, shift = self._vae_scale_and_shift()
        vae_input = (2.0 * image - 1.0).to(device=self.execution_device, dtype=self._vae_dtype())  # (B, 3, H, W)
        with torch.no_grad():
            latent_dist = self.pipe.vae.encode(vae_input).latent_dist
            # Use the distribution mean (.mode()) instead of random .sample() for exact reproducibility.
            encoded = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.sample()  # (B, 3, H, W) -> (B, 16, H/8, W/8)
        return (encoded.float() - shift) * scale  # (B, 16, H/8, W/8)

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode scaled SD3 latents into RGB tensors (B, 3, H, W) in [0, 1]."""
        scale, shift = self._vae_scale_and_shift()
        vae_latent = (latent / scale) + shift  # (B, 16, H/8, W/8)
        vae_latent = vae_latent.to(device=self.execution_device, dtype=self._vae_dtype())  # (B, 16, H/8, W/8)
        with torch.no_grad():
            decoded = self.pipe.vae.decode(vae_latent, return_dict=False)[0]  # (B, 16, H/8, W/8) -> (B, 3, H, W)
        return torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0)  # (B, 3, H, W)
