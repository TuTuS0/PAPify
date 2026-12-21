"""Lumina-Image 2.0 (diffusers) backbone adapter for PAPify.

All Lumina-Image 2.0 / diffusers-specific logic (reversed timestep `1 - sigma`,
negated velocity convention, norm-preserving CFG, 8x 16-channel VAE scale/shift,
T4 FP16 NaN safeguards with Gemma-2-2B kept in BF16 on CPU, and block/leaf
group offloading) is isolated here.

`Alpha-VLLM/Lumina-Image-2.0` is Apache 2.0 and ungated (no HF token needed).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import torch

from papify.core.config import LUMINA2_MODEL_ID, SkipLayerConfig
from papify.core.sampler import (
    ModelSamplingDiscreteFlow,
    build_diffusers_flow_sigmas,
    resolve_scheduler_native_shift,
)
from papify.utils.vram import DeviceInfo, detect_device, flush_vram

DEFAULT_LUMINA2_MODEL_ID = LUMINA2_MODEL_ID
DEFAULT_LUMINA2_LATENT_CHANNELS = 16
DEFAULT_LUMINA2_VAE_SCALE = 0.3611
DEFAULT_LUMINA2_VAE_SHIFT = 0.1159
LUMINA2_FULL_GPU_MIN_VRAM_GB = 18.0
LUMINA2_SPLIT_GPU_MIN_VRAM_GB = 10.0

FP16_SAFE_LIMIT = 65504.0

Lumina2CondBundle = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def calculate_lumina2_shift(
    image_seq_len: int,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
) -> float:
    """Compute Lumina-Image 2.0 dynamic shift mu matching diffusers.pipelines.lumina2.calculate_shift."""
    if image_seq_len <= 0:
        raise ValueError(f"image_seq_len must be positive, got {image_seq_len}.")
    if max_seq_len == base_seq_len:
        return float(base_shift)
    m = (float(max_shift) - float(base_shift)) / (float(max_seq_len) - float(base_seq_len))
    b = float(base_shift) - m * float(base_seq_len)
    return float(image_seq_len * m + b)


def resolve_lumina2_dtype(device_info: DeviceInfo) -> torch.dtype:
    """Select optimal compute dtype: BF16 on Ampere+, FP16 on Turing/T4, FP32 on CPU/MPS."""
    if device_info.device.startswith("cuda"):
        bf16_check = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(bf16_check) and bool(bf16_check()):
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _enable_vae_memory_savers(vae: Any) -> None:
    if vae is None:
        return
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()


def _attach_fp16_clamp_hooks(transformer: Any) -> int:
    """Clamp FP16 outputs of Lumina2TransformerBlock modules to [-65504, 65504] to prevent NaNs."""
    if transformer is None or not hasattr(transformer, "named_modules"):
        return 0

    def _clamp_hook(_module: Any, _inputs: Any, output: Any) -> Any:
        if isinstance(output, torch.Tensor) and output.dtype == torch.float16:
            return output.clamp(-FP16_SAFE_LIMIT, FP16_SAFE_LIMIT)
        return output

    count = 0
    for _, submodule in transformer.named_modules():
        if type(submodule).__name__ == "Lumina2TransformerBlock":
            submodule.register_forward_hook(_clamp_hook)
            count += 1
    return count


def _apply_block_group_offloading(
    module: Any,
    device: str | torch.device,
    num_blocks_per_group: int = 1,
) -> bool:
    """Attach diffusers block-level group offloading, falling back to accelerate cpu_offload."""
    if module is None:
        return False
    onload_device = torch.device(device)
    try:
        from diffusers.hooks import apply_group_offloading

        apply_group_offloading(
            module,
            onload_device=onload_device,
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=num_blocks_per_group,
            use_stream=False,
            low_cpu_mem_usage=True,
        )
        return True
    except Exception:
        pass

    try:
        from accelerate import cpu_offload

        cpu_offload(module, execution_device=onload_device)
        return True
    except Exception:
        return False


def _apply_leaf_group_offloading(
    module: Any,
    device: str | torch.device,
) -> bool:
    """Attach diffusers leaf-level group offloading (safe for nested & tied Gemma-2-2B)."""
    if module is None:
        return False
    onload_device = torch.device(device)
    try:
        from diffusers.hooks import apply_group_offloading

        apply_group_offloading(
            module,
            onload_device=onload_device,
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=False,
            low_cpu_mem_usage=True,
        )
        return True
    except Exception:
        pass

    try:
        from accelerate import cpu_offload

        cpu_offload(module, execution_device=onload_device)
        return True
    except Exception:
        return False


class DiffusersLumina2Denoiser:
    """Adapter exposing a diffusers Lumina2Transformer2DModel as an x0 denoiser."""

    def __init__(
        self,
        transformer: Any,
        sampling: ModelSamplingDiscreteFlow,
        prompt_embeds: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None = None,
        negative_prompt_attention_mask: torch.Tensor | None = None,
        cfg_scale: float = 4.0,
        cfg_normalization: bool = True,
        split_cfg: bool = True,
    ) -> None:
        self.transformer = transformer
        self.sampling = sampling
        self.prompt_embeds = prompt_embeds  # (B, L, D)
        self.prompt_attention_mask = prompt_attention_mask  # (B, L)
        self.negative_prompt_embeds = negative_prompt_embeds  # (B, L, D) | None
        self.negative_prompt_attention_mask = negative_prompt_attention_mask  # (B, L) | None
        self.cfg_scale = float(cfg_scale)
        self.cfg_normalization = bool(cfg_normalization)
        self.split_cfg = bool(split_cfg)

    def _model_dtype(self) -> torch.dtype:
        dtype = getattr(self.transformer, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.prompt_embeds.dtype

    def _forward_pred(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        target_dtype = self._model_dtype()
        # Lumina-Image 2.0 uses reversed flow time: t=0 is pure noise, t=1 is clean image.
        t_lumina = (1.0 - sigma.float()).to(device=x.device, dtype=target_dtype)  # (N,)
        output = self.transformer(
            hidden_states=x.to(device=x.device, dtype=target_dtype),  # (N, 16, H/8, W/8)
            timestep=t_lumina,
            encoder_hidden_states=encoder_hidden_states.to(device=x.device, dtype=target_dtype),  # (N, L, D)
            encoder_attention_mask=encoder_attention_mask.to(device=x.device),  # (N, L)
            return_dict=False,
        )
        pred = output[0] if isinstance(output, (tuple, list)) else output  # (N, 16, H/8, W/8)
        return pred.float()  # (N, 16, H/8, W/8)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Predict clean latent x0 from noisy latent x and batch sigma in [0, 1]."""
        use_cfg = (
            self.cfg_scale > 1.0
            and self.negative_prompt_embeds is not None
            and self.negative_prompt_attention_mask is not None
        )

        if not use_cfg:
            pred = self._forward_pred(x, sigma, self.prompt_embeds, self.prompt_attention_mask)  # (B, 16, H/8, W/8)
        else:
            assert self.negative_prompt_embeds is not None and self.negative_prompt_attention_mask is not None
            if self.split_cfg:
                pred_cond = self._forward_pred(
                    x, sigma, self.prompt_embeds, self.prompt_attention_mask
                )  # (B, 16, H/8, W/8)
                pred_uncond = self._forward_pred(
                    x, sigma, self.negative_prompt_embeds, self.negative_prompt_attention_mask
                )  # (B, 16, H/8, W/8)
            else:
                x_pair = torch.cat([x, x], dim=0)  # (B, 16, H/8, W/8) -> (2B, 16, H/8, W/8)
                sigma_pair = torch.cat([sigma, sigma], dim=0)  # (B,) -> (2B,)
                emb_pair = torch.cat([self.prompt_embeds, self.negative_prompt_embeds], dim=0)  # (2B, L, D)
                mask_pair = torch.cat(
                    [self.prompt_attention_mask, self.negative_prompt_attention_mask],
                    dim=0,
                )  # (2B, L)
                pred_pair = self._forward_pred(x_pair, sigma_pair, emb_pair, mask_pair)  # (2B, 16, H/8, W/8)
                pred_cond, pred_uncond = pred_pair.chunk(2, dim=0)  # (2B, 16, H/8, W/8) -> (B, 16, H/8, W/8), (B, 16, H/8, W/8)

            pred = pred_uncond + self.cfg_scale * (pred_cond - pred_uncond)  # (B, 16, H/8, W/8)
            if self.cfg_normalization:
                cond_norm = torch.norm(pred_cond, dim=-1, keepdim=True)  # (B, 16, H/8, 1)
                pred_norm = torch.norm(pred, dim=-1, keepdim=True).clamp_min(1e-8)  # (B, 16, H/8, 1)
                pred = pred * (cond_norm / pred_norm)  # (B, 16, H/8, W/8)

        # Lumina predicts u = x0 - noise; PAPify's calculate_denoised expects v = noise - x0 = -u.
        vel = -pred  # (B, 16, H/8, W/8)
        denoised = self.sampling.calculate_denoised(sigma.float(), vel, x.float())  # (B, 16, H/8, W/8)
        return denoised.to(dtype=x.dtype)  # (B, 16, H/8, W/8)


class Lumina2Backbone:
    """DiffusionBackbone implementation backed by diffusers Lumina2Pipeline."""

    def __init__(
        self,
        pipe: Any,
        device_info: DeviceInfo | None = None,
        model_id: str = DEFAULT_LUMINA2_MODEL_ID,
        text_encoder_on_cpu: bool = False,
        offloaded_text_encoder: bool = False,
    ) -> None:
        self.pipe = pipe
        self.device_info = device_info if device_info is not None else detect_device(preferred="cpu")
        self.model_id = model_id
        self.autocast_dtype: torch.dtype = self.device_info.dtype
        self._text_encoder_on_cpu = bool(text_encoder_on_cpu)
        self._offloaded_text_encoder = bool(offloaded_text_encoder)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_LUMINA2_MODEL_ID,
        device: str | None = None,
        low_vram: bool | None = None,
        hf_token: str | None = None,
        **_: Any,
    ) -> Lumina2Backbone:
        """Load Lumina-Image 2.0 with T4 FP16 NaN safeguards (Gemma-2-2B kept in BF16 on CPU)."""
        try:
            from diffusers import AutoencoderKL, Lumina2Pipeline, Lumina2Transformer2DModel
        except ImportError as exc:
            raise RuntimeError(
                "Lumina-Image 2.0 requires diffusers>=0.33.0 (with Lumina2Pipeline). "
                'Upgrade with: pip install -U "diffusers>=0.38.0" "transformers>=4.51.0"'
            ) from exc

        base_info = detect_device(preferred=device, low_vram=low_vram)
        dtype = resolve_lumina2_dtype(base_info)
        device_info = DeviceInfo(
            device=base_info.device,
            dtype=dtype,
            vram_gb=base_info.vram_gb,
            low_vram=base_info.low_vram,
            device_name=base_info.device_name,
        )

        token = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        common_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": True,
        }
        if token:
            common_kwargs["token"] = token

        text_encoder_on_cpu = False
        offloaded_text_encoder = False
        flush_vram()

        if device_info.device.startswith("cuda"):
            vram_gb = float(device_info.vram_gb or 0.0)
            target_device = torch.device(device_info.device)

            if dtype == torch.float16:
                # Turing / Tesla T4 (no native BF16): run transformer + VAE in FP16 with output clamp
                # hooks, and keep Gemma-2-2B on CPU in BF16 so it never overflows FP16 (NaN).
                transformer = Lumina2Transformer2DModel.from_pretrained(
                    model_id,
                    subfolder="transformer",
                    **common_kwargs,
                )
                if vram_gb >= LUMINA2_SPLIT_GPU_MIN_VRAM_GB:
                    transformer.to(target_device)
                else:
                    _apply_block_group_offloading(transformer, target_device, num_blocks_per_group=1)
                _attach_fp16_clamp_hooks(transformer)
                flush_vram()

                vae = AutoencoderKL.from_pretrained(
                    model_id,
                    subfolder="vae",
                    **common_kwargs,
                )
                vae.to(target_device)
                _enable_vae_memory_savers(vae)
                flush_vram()

                cpu_kwargs = {**common_kwargs, "torch_dtype": torch.bfloat16}
                pipe = Lumina2Pipeline.from_pretrained(
                    model_id,
                    transformer=transformer,
                    vae=vae,
                    **cpu_kwargs,
                )
                text_encoder_on_cpu = True
            elif vram_gb >= LUMINA2_FULL_GPU_MIN_VRAM_GB and not device_info.low_vram:
                # Ampere+ (>= 18 GiB VRAM): keep the entire BF16 pipeline resident on GPU.
                pipe = Lumina2Pipeline.from_pretrained(model_id, **common_kwargs)
                pipe.to(target_device)
            elif vram_gb >= LUMINA2_SPLIT_GPU_MIN_VRAM_GB:
                # Ampere+ (10–17 GiB VRAM): keep transformer + VAE on GPU, leaf-offload Gemma-2-2B.
                transformer = Lumina2Transformer2DModel.from_pretrained(
                    model_id,
                    subfolder="transformer",
                    **common_kwargs,
                )
                transformer.to(target_device)
                flush_vram()

                vae = AutoencoderKL.from_pretrained(
                    model_id,
                    subfolder="vae",
                    **common_kwargs,
                )
                vae.to(target_device)
                _enable_vae_memory_savers(vae)
                flush_vram()

                pipe = Lumina2Pipeline.from_pretrained(
                    model_id,
                    transformer=transformer,
                    vae=vae,
                    **common_kwargs,
                )
                _apply_leaf_group_offloading(pipe.text_encoder, target_device)
                offloaded_text_encoder = True
            else:
                # Ampere+ (< 10 GiB VRAM): leaf-offload Gemma-2-2B and block-offload transformer.
                pipe = Lumina2Pipeline.from_pretrained(model_id, **common_kwargs)
                _enable_vae_memory_savers(getattr(pipe, "vae", None))
                text_ok = _apply_leaf_group_offloading(pipe.text_encoder, target_device)
                tr_ok = _apply_block_group_offloading(pipe.transformer, target_device, num_blocks_per_group=1)
                if text_ok and tr_ok:
                    if getattr(pipe, "vae", None) is not None:
                        pipe.vae.to(target_device)
                elif hasattr(pipe, "enable_sequential_cpu_offload"):
                    pipe.enable_sequential_cpu_offload()
                offloaded_text_encoder = True
        else:
            pipe = Lumina2Pipeline.from_pretrained(model_id, **common_kwargs)
            if hasattr(pipe, "to"):
                pipe.to(device_info.device)

        flush_vram()
        return cls(
            pipe=pipe,
            device_info=device_info,
            model_id=model_id,
            text_encoder_on_cpu=text_encoder_on_cpu,
            offloaded_text_encoder=offloaded_text_encoder,
        )

    @property
    def execution_device(self) -> torch.device:
        return torch.device(self.device_info.device)

    def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]:
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(
                f"Canvas size ({width}, {height}) must be divisible by 16 for Lumina-Image 2.0."
            )
        tr_cfg = getattr(getattr(self.pipe, "transformer", None), "config", None)
        channels = int(getattr(tr_cfg, "in_channels", DEFAULT_LUMINA2_LATENT_CHANNELS))
        return (batch_size, channels, height // 8, width // 8)

    def native_flow_shift(self, width: int, height: int, steps: int) -> float:
        """Return Lumina-Image 2.0's native Stage 1 multiplicative shift from its scheduler."""
        del steps
        scheduler = getattr(self.pipe, "scheduler", None)
        sched_cfg = getattr(scheduler, "config", None) if scheduler is not None else None
        mu_ref: float | None = None
        if bool(getattr(sched_cfg, "use_dynamic_shifting", False)):
            image_seq_len = max(1, (height // 16) * (width // 16))
            mu_ref = calculate_lumina2_shift(
                image_seq_len=image_seq_len,
                base_seq_len=int(getattr(sched_cfg, "base_image_seq_len", 256)),
                max_seq_len=int(getattr(sched_cfg, "max_image_seq_len", 4096)),
                base_shift=float(getattr(sched_cfg, "base_shift", 0.5)),
                max_shift=float(getattr(sched_cfg, "max_shift", 1.15)),
            )
        return resolve_scheduler_native_shift(scheduler, mu_ref=mu_ref)

    def build_sigmas(
        self,
        sampling: ModelSamplingDiscreteFlow,
        steps: int,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Build Lumina-Image 2.0 sigma schedule via FlowMatchEulerDiscreteScheduler when available."""
        return build_diffusers_flow_sigmas(
            getattr(self.pipe, "scheduler", None),
            steps,
            sampling.shift,
            device=device,
            unit_linspace=True,
        )  # (steps + 1,)

    def _vae_scale_and_shift(self) -> tuple[float, float]:
        vae_cfg = getattr(self.pipe.vae, "config", None)
        scale = float(getattr(vae_cfg, "scaling_factor", DEFAULT_LUMINA2_VAE_SCALE))
        shift = float(getattr(vae_cfg, "shift_factor", DEFAULT_LUMINA2_VAE_SHIFT))
        return scale, shift

    def _vae_dtype(self) -> torch.dtype:
        dtype = getattr(self.pipe.vae, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.device_info.dtype

    def _cast_embeds(self, embeds: torch.Tensor) -> torch.Tensor:
        target_dtype = self.device_info.dtype
        tensor = embeds.float() if target_dtype == torch.float16 else embeds
        if target_dtype == torch.float16:
            tensor = tensor.clamp(-FP16_SAFE_LIMIT, FP16_SAFE_LIMIT)  # (B, L, D)
        return tensor.to(device=self.execution_device, dtype=target_dtype)  # (B, L, D)

    def encode_prompts(self, prompts: Sequence[str], negative_prompt: str = "") -> Lumina2CondBundle:
        """Encode prompts and negative prompt via Gemma-2-2B (with Lumina's system prompt)."""
        prompt_list = list(prompts)
        neg_list = [negative_prompt] * len(prompt_list)
        encode_device = torch.device("cpu") if self._text_encoder_on_cpu else self.execution_device
        try:
            with torch.no_grad():
                prompt_embeds, prompt_mask, neg_embeds, neg_mask = self.pipe.encode_prompt(
                    prompt=prompt_list,
                    do_classifier_free_guidance=True,
                    negative_prompt=neg_list,
                    device=encode_device,
                )
        finally:
            if self._offloaded_text_encoder:
                flush_vram()

        prompt_embeds = self._cast_embeds(prompt_embeds)  # (B, L, D)
        prompt_mask = prompt_mask.to(device=self.execution_device)  # (B, L)
        neg_embeds_out = self._cast_embeds(neg_embeds) if neg_embeds is not None else None  # (B, L, D) | None
        neg_mask_out = neg_mask.to(device=self.execution_device) if neg_mask is not None else None  # (B, L) | None
        return prompt_embeds, prompt_mask, neg_embeds_out, neg_mask_out

    def make_denoiser(
        self,
        cond: Lumina2CondBundle,
        sampling: ModelSamplingDiscreteFlow,
        cfg_scale: float,
        steps: int,
        stage: int,
        skip_layer_config: SkipLayerConfig | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Build an x0 denoiser for Lumina-Image 2.0 (SLG is not used by Lumina)."""
        del steps, stage, skip_layer_config
        prompt_embeds, prompt_mask, neg_embeds, neg_mask = cond
        split_cfg = bool(
            self.device_info.low_vram
            or (self.device_info.vram_gb is not None and self.device_info.vram_gb < LUMINA2_FULL_GPU_MIN_VRAM_GB)
        )
        return DiffusersLumina2Denoiser(
            transformer=self.pipe.transformer,
            sampling=sampling,
            prompt_embeds=prompt_embeds,
            prompt_attention_mask=prompt_mask,
            negative_prompt_embeds=neg_embeds,
            negative_prompt_attention_mask=neg_mask,
            cfg_scale=cfg_scale,
            cfg_normalization=True,
            split_cfg=split_cfg,
        )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode RGB tensors (B, 3, H, W) in [0, 1] into scaled Lumina2 latents deterministically."""
        scale, shift = self._vae_scale_and_shift()
        device = self.execution_device
        vae_input = (2.0 * image - 1.0).to(device=device, dtype=self._vae_dtype())  # (B, 3, H, W)
        with torch.no_grad():
            latent_dist = self.pipe.vae.encode(vae_input).latent_dist
            encoded = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.sample()  # (B, 16, H/8, W/8)
        return (encoded.float() - shift) * scale  # (B, 16, H/8, W/8)

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode scaled Lumina2 latents into RGB tensors (B, 3, H, W) in [0, 1]."""
        scale, shift = self._vae_scale_and_shift()
        device = self.execution_device
        vae_latent = (latent.float() / scale) + shift  # (B, 16, H/8, W/8)
        vae_latent = vae_latent.to(device=device, dtype=self._vae_dtype())  # (B, 16, H/8, W/8)
        with torch.no_grad():
            decoded = self.pipe.vae.decode(vae_latent, return_dict=False)[0]  # (B, 16, H/8, W/8) -> (B, 3, H, W)
        return torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0)  # (B, 3, H, W)
