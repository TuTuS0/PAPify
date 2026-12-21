"""FLUX.2 Klein 4B (diffusers) backbone adapter for PAPify.

All FLUX.2 Klein / diffusers-specific logic (2x2 latent patchify/unpatchify,
sequence packing/unpacking, 4D RoPE latent IDs, VAE BatchNorm normalization,
T4 FP16 dtype selection, and 3-tier VRAM/RAM-safe loading with block-level
group offloading for Qwen3-4B) is isolated here.

`black-forest-labs/FLUX.2-klein-4B` is Apache 2.0 and ungated (no HF token needed).
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Callable, Sequence
from typing import Any

import torch

from papify.core.config import FLUX2_KLEIN_BASE_MODEL_ID, SkipLayerConfig
from papify.core.sampler import (
    ModelSamplingDiscreteFlow,
    adapt_mu_for_pap,
    build_diffusers_flow_sigmas,
    resolve_scheduler_native_shift,
)
from papify.utils.vram import DeviceInfo, detect_device, flush_vram

DEFAULT_FLUX2_KLEIN_MODEL_ID = FLUX2_KLEIN_BASE_MODEL_ID
DEFAULT_FLUX2_LATENT_CHANNELS = 128
DEFAULT_FLUX2_BATCH_NORM_EPS = 1e-4
FLUX2_FULL_GPU_MIN_VRAM_GB = 22.0
FLUX2_SPLIT_GPU_MIN_VRAM_GB = 12.0

Flux2CondBundle = tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]


def compute_flux2_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    """Compute FLUX.2 Klein empirical exponential shift mu matching diffusers."""
    if image_seq_len <= 0:
        raise ValueError(f"image_seq_len must be positive, got {image_seq_len}.")
    if num_steps <= 0:
        raise ValueError(f"num_steps must be positive, got {num_steps}.")
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666

    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)

    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def patchify_latents(latents: torch.Tensor) -> torch.Tensor:
    """Fold 2x2 spatial patches into channels: (B, C, H, W) -> (B, C*4, H//2, W//2)."""
    if latents.ndim != 4:
        raise ValueError(f"Expected 4D latents (B, C, H, W), got shape {tuple(latents.shape)}.")
    batch_size, num_channels, height, width = latents.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError(
            f"Latent spatial dims ({height}, {width}) must be divisible by 2 for 2x2 patchification."
        )
    reshaped = latents.view(batch_size, num_channels, height // 2, 2, width // 2, 2)  # (B, C, H//2, 2, W//2, 2)
    permuted = reshaped.permute(0, 1, 3, 5, 2, 4)  # (B, C, 2, 2, H//2, W//2)
    return permuted.reshape(batch_size, num_channels * 4, height // 2, width // 2)  # (B, C*4, H//2, W//2)


def unpatchify_latents(latents: torch.Tensor) -> torch.Tensor:
    """Unfold channels back to 2x2 spatial patches: (B, C*4, H, W) -> (B, C, H*2, W*2)."""
    if latents.ndim != 4:
        raise ValueError(f"Expected 4D latents (B, C*4, H, W), got shape {tuple(latents.shape)}.")
    batch_size, num_channels, height, width = latents.shape
    if num_channels % 4 != 0:
        raise ValueError(f"Channel count {num_channels} must be divisible by 4 to unpatchify 2x2 blocks.")
    base_channels = num_channels // 4
    reshaped = latents.reshape(batch_size, base_channels, 2, 2, height, width)  # (B, C, 2, 2, H, W)
    permuted = reshaped.permute(0, 1, 4, 2, 5, 3)  # (B, C, H, 2, W, 2)
    return permuted.reshape(batch_size, base_channels, height * 2, width * 2)  # (B, C, H*2, W*2)


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """Pack spatial latents to token sequence: (B, C, H, W) -> (B, H*W, C)."""
    if latents.ndim != 4:
        raise ValueError(f"Expected 4D latents (B, C, H, W), got shape {tuple(latents.shape)}.")
    batch_size, num_channels, height, width = latents.shape
    return latents.reshape(batch_size, num_channels, height * width).permute(0, 2, 1)  # (B, C, H*W) -> (B, H*W, C)


def unpack_latents(packed: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Unpack token sequence back to spatial latents: (B, H*W, C) -> (B, C, H, W)."""
    if packed.ndim != 3:
        raise ValueError(f"Expected 3D packed latents (B, H*W, C), got shape {tuple(packed.shape)}.")
    batch_size, seq_len, num_channels = packed.shape
    if seq_len != height * width:
        raise ValueError(f"Sequence length {seq_len} does not match height*width={height * width}.")
    return packed.permute(0, 2, 1).reshape(batch_size, num_channels, height, width)  # (B, C, H*W) -> (B, C, H, W)


def prepare_latent_ids(
    batch_size: int,
    height: int,
    width: int,
    device: torch.device,
) -> torch.Tensor:
    """Generate 4D RoPE position coordinates (T, H, W, L) of shape (B, H*W, 4)."""
    t = torch.arange(1, device=device)  # (1,)
    h = torch.arange(height, device=device)  # (H,)
    w = torch.arange(width, device=device)  # (W,)
    l = torch.arange(1, device=device)  # (1,)
    grid = torch.cartesian_prod(t, h, w, l)  # (H*W, 4)
    return grid.unsqueeze(0).expand(batch_size, -1, -1).contiguous()  # (1, H*W, 4) -> (B, H*W, 4)


def resolve_flux2_dtype(device_info: DeviceInfo) -> torch.dtype:
    """Select optimal dtype: BF16 on Ampere+, FP16 on Turing/T4, FP32 on CPU/MPS."""
    if device_info.device.startswith("cuda"):
        bf16_check = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(bf16_check) and bool(bf16_check()):
            return torch.bfloat16
        # Turing GPUs (Tesla T4, sm_75) emulate BF16 slowly; FP16 uses Tensor Cores and
        # Flux2Transformer2DModel clips FP16 hidden states to [-65504, 65504].
        return torch.float16
    return torch.float32


def _enable_vae_memory_savers(vae: Any) -> None:
    if vae is None:
        return
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()


def _apply_block_group_offloading(
    module: Any,
    device: str | torch.device,
    num_blocks_per_group: int = 2,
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
    """Attach diffusers leaf-level group offloading (safe for nested & tied Qwen3ForCausalLM)."""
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


def _is_cuda_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return "out of memory" in message and "cuda" in message


class DiffusersFlux2KleinDenoiser:
    """Adapter exposing a diffusers Flux2Transformer2DModel as an x0 denoiser."""

    def __init__(
        self,
        transformer: Any,
        sampling: ModelSamplingDiscreteFlow,
        prompt_embeds: torch.Tensor,
        text_ids: torch.Tensor,
        negative_prompt_embeds: torch.Tensor | None = None,
        negative_text_ids: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        is_distilled: bool = True,
        split_cfg: bool = False,
    ) -> None:
        self.transformer = transformer
        self.sampling = sampling
        self.prompt_embeds = prompt_embeds  # (B, L, D)
        self.text_ids = text_ids  # (B, L, 4)
        self.negative_prompt_embeds = negative_prompt_embeds  # (B, L, D) | None
        self.negative_text_ids = negative_text_ids  # (B, L, 4) | None
        self.cfg_scale = float(cfg_scale)
        self.is_distilled = bool(is_distilled)
        self.split_cfg = bool(split_cfg)
        self._img_ids_cache: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}

    def _model_dtype(self) -> torch.dtype:
        dtype = getattr(self.transformer, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.prompt_embeds.dtype

    def _get_img_ids(self, batch_size: int, height: int, width: int, device: torch.device) -> torch.Tensor:
        key = (batch_size, height, width, device)
        cached = self._img_ids_cache.get(key)
        if cached is None:
            cached = prepare_latent_ids(batch_size, height, width, device=device)  # (N, H*W, 4)
            self._img_ids_cache[key] = cached
        return cached  # (N, H*W, 4)

    def _forward_velocity(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        txt_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, lat_h, lat_w = x.shape
        target_dtype = self._model_dtype()
        packed = pack_latents(x).to(dtype=target_dtype)  # (N, C, H_p, W_p) -> (N, H_p*W_p, C)
        img_ids = self._get_img_ids(batch_size, lat_h, lat_w, x.device)  # (N, H_p*W_p, 4)
        # Flux2Transformer2DModel.forward multiplies timestep by 1000 internally; pass sigma in [0, 1].
        timestep = sigma.to(device=x.device, dtype=target_dtype)  # (N,)

        output = self.transformer(
            hidden_states=packed,
            timestep=timestep,
            guidance=None,
            encoder_hidden_states=encoder_hidden_states.to(device=x.device, dtype=target_dtype),  # (N, L, D)
            txt_ids=txt_ids.to(device=x.device),  # (N, L, 4)
            img_ids=img_ids,  # (N, H_p*W_p, 4)
            return_dict=False,
        )
        vel_packed = output[0] if isinstance(output, (tuple, list)) else output  # (N, S, C)
        vel_packed = vel_packed[:, : packed.shape[1], :]  # (N, H_p*W_p, C)
        return unpack_latents(vel_packed, lat_h, lat_w).float()  # (N, H_p*W_p, C) -> (N, C, H_p, W_p)

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """Predict clean patchified latent x0 from noisy latent x and batch sigma in [0, 1]."""
        use_cfg = (
            (not self.is_distilled)
            and (self.cfg_scale > 1.0)
            and (self.negative_prompt_embeds is not None)
            and (self.negative_text_ids is not None)
        )

        if not use_cfg:
            vel = self._forward_velocity(x, sigma, self.prompt_embeds, self.text_ids)  # (B, C, H_p, W_p)
            denoised = self.sampling.calculate_denoised(sigma.float(), vel, x.float())  # (B, C, H_p, W_p)
            return denoised.to(dtype=x.dtype)  # (B, C, H_p, W_p)

        assert self.negative_prompt_embeds is not None and self.negative_text_ids is not None

        if self.split_cfg:
            vel_pos = self._forward_velocity(x, sigma, self.prompt_embeds, self.text_ids)  # (B, C, H_p, W_p)
            pos_out = self.sampling.calculate_denoised(sigma.float(), vel_pos, x.float())  # (B, C, H_p, W_p)
            vel_neg = self._forward_velocity(
                x, sigma, self.negative_prompt_embeds, self.negative_text_ids
            )  # (B, C, H_p, W_p)
            neg_out = self.sampling.calculate_denoised(sigma.float(), vel_neg, x.float())  # (B, C, H_p, W_p)
        else:
            x_pair = torch.cat([x, x], dim=0)  # (B, C, H_p, W_p) -> (2B, C, H_p, W_p)
            sigma_pair = torch.cat([sigma, sigma], dim=0)  # (B,) -> (2B,)
            emb_pair = torch.cat([self.prompt_embeds, self.negative_prompt_embeds], dim=0)  # (2B, L, D)
            txt_pair = torch.cat([self.text_ids, self.negative_text_ids], dim=0)  # (2B, L, 4)

            vel_pair = self._forward_velocity(x_pair, sigma_pair, emb_pair, txt_pair)  # (2B, C, H_p, W_p)
            denoised_pair = self.sampling.calculate_denoised(
                sigma_pair.float(),
                vel_pair,
                x_pair.float(),
            )  # (2B, C, H_p, W_p)
            pos_out, neg_out = denoised_pair.chunk(2, dim=0)  # (2B, C, H_p, W_p) -> (B, C, H_p, W_p), (B, C, H_p, W_p)

        scaled = neg_out + (pos_out - neg_out) * self.cfg_scale  # (B, C, H_p, W_p)
        return scaled.to(dtype=x.dtype)  # (B, C, H_p, W_p)


class Flux2KleinBackbone:
    """DiffusionBackbone implementation backed by diffusers Flux2KleinPipeline."""

    def __init__(
        self,
        pipe: Any,
        device_info: DeviceInfo | None = None,
        model_id: str = DEFAULT_FLUX2_KLEIN_MODEL_ID,
        offloaded_text_encoder: bool = False,
    ) -> None:
        self.pipe = pipe
        self.device_info = device_info if device_info is not None else detect_device(preferred="cpu")
        self.model_id = model_id
        self.autocast_dtype: torch.dtype = self.device_info.dtype
        self._offloaded_text_encoder = bool(offloaded_text_encoder)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_FLUX2_KLEIN_MODEL_ID,
        device: str | None = None,
        low_vram: bool | None = None,
        hf_token: str | None = None,
        **_: Any,
    ) -> Flux2KleinBackbone:
        """Load FLUX.2 Klein 4B with 3-tier memory strategy optimized for Colab T4."""
        try:
            from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
        except ImportError as exc:
            raise RuntimeError(
                "FLUX.2 Klein requires diffusers>=0.38.0 (with Flux2KleinPipeline). "
                'Upgrade with: pip install -U "diffusers>=0.38.0" "transformers>=4.51.0"'
            ) from exc

        base_info = detect_device(preferred=device, low_vram=low_vram)
        dtype = resolve_flux2_dtype(base_info)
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

        offloaded_text_encoder = False
        flush_vram()

        if device_info.device.startswith("cuda"):
            vram_gb = float(device_info.vram_gb or 0.0)
            target_device = torch.device(device_info.device)

            if vram_gb >= FLUX2_FULL_GPU_MIN_VRAM_GB and not device_info.low_vram:
                # Tier 1 (>= 22 GiB VRAM): keep the entire pipeline resident on GPU.
                pipe = Flux2KleinPipeline.from_pretrained(model_id, **common_kwargs)
                pipe.to(target_device)
            elif vram_gb >= FLUX2_SPLIT_GPU_MIN_VRAM_GB:
                # Tier 2 (12–21 GiB VRAM, e.g. Tesla T4 15 GiB + 12.7 GiB Colab RAM):
                # Load transformer (~7.75 GB) & VAE (~0.32 GB) directly onto GPU one at a time,
                # then load only Qwen3-4B (~8.05 GB) on CPU with block-level group offloading.
                try:
                    transformer = Flux2Transformer2DModel.from_pretrained(
                        model_id,
                        subfolder="transformer",
                        **common_kwargs,
                    )
                    transformer.to(target_device)
                    flush_vram()

                    vae = AutoencoderKLFlux2.from_pretrained(
                        model_id,
                        subfolder="vae",
                        **common_kwargs,
                    )
                    vae.to(target_device)
                    _enable_vae_memory_savers(vae)
                    flush_vram()

                    pipe = Flux2KleinPipeline.from_pretrained(
                        model_id,
                        transformer=transformer,
                        vae=vae,
                        **common_kwargs,
                    )
                    # Qwen3ForCausalLM nests `model.layers` under `model` and may tie embeddings;
                    # leaf_level hooks each leaf individually so VRAM stays ~0.75 GB instead of 8.05 GB.
                    _apply_leaf_group_offloading(pipe.text_encoder, target_device)
                    offloaded_text_encoder = True
                except RuntimeError as exc:
                    if not _is_cuda_oom(exc):
                        raise
                    flush_vram()
                    pipe = Flux2KleinPipeline.from_pretrained(model_id, **common_kwargs)
                    _enable_vae_memory_savers(getattr(pipe, "vae", None))
                    _apply_leaf_group_offloading(pipe.text_encoder, target_device)
                    _apply_block_group_offloading(pipe.transformer, target_device, num_blocks_per_group=1)
                    if getattr(pipe, "vae", None) is not None:
                        pipe.vae.to(target_device)
                    offloaded_text_encoder = True
            else:
                # Tier 3 (< 12 GiB VRAM): leaf-offload Qwen3-4B and block-offload transformer.
                pipe = Flux2KleinPipeline.from_pretrained(model_id, **common_kwargs)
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
            pipe = Flux2KleinPipeline.from_pretrained(model_id, **common_kwargs)
            if hasattr(pipe, "to"):
                pipe.to(device_info.device)

        flush_vram()
        backbone = cls(
            pipe=pipe,
            device_info=device_info,
            model_id=model_id,
            offloaded_text_encoder=offloaded_text_encoder,
        )
        if backbone.is_distilled:
            warnings.warn(
                f"Loaded distilled FLUX.2 Klein checkpoint '{model_id}'. "
                "PAPify requires a progressive multi-step trajectory (~50 steps with CFG) "
                f"and works best with the undistilled '{FLUX2_KLEIN_BASE_MODEL_ID}' base checkpoint.",
                UserWarning,
                stacklevel=2,
            )
        return backbone

    @property
    def execution_device(self) -> torch.device:
        return torch.device(self.device_info.device)

    @property
    def is_distilled(self) -> bool:
        return bool(getattr(getattr(self.pipe, "config", None), "is_distilled", False))

    def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]:
        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(
                f"Canvas size ({width}, {height}) must be divisible by 16 for FLUX.2 Klein 2x2 patchified latents."
            )
        tr_cfg = getattr(getattr(self.pipe, "transformer", None), "config", None)
        channels = int(getattr(tr_cfg, "in_channels", DEFAULT_FLUX2_LATENT_CHANNELS))
        return (batch_size, channels, height // 16, width // 16)

    def compute_mu(
        self,
        width: int,
        height: int,
        steps: int,
        *,
        shift_factor: float = 1.0,
    ) -> float:
        """Return FLUX.2 Klein exponential shift mu_ref + ln(shift_factor) for a canvas size."""
        if width <= 0 or height <= 0 or width % 16 != 0 or height % 16 != 0:
            raise ValueError(
                f"Canvas size ({width}, {height}) must be positive and divisible by 16 for FLUX.2 Klein."
            )
        image_seq_len = (height // 16) * (width // 16)
        mu_ref = compute_flux2_empirical_mu(image_seq_len, steps)
        return adapt_mu_for_pap(mu_ref, shift_factor)

    def native_flow_shift(self, width: int, height: int, steps: int) -> float:
        """Return FLUX.2 Klein's native Stage 1 multiplicative shift exp(mu_ref)."""
        mu_ref = self.compute_mu(width, height, steps)
        return resolve_scheduler_native_shift(getattr(self.pipe, "scheduler", None), mu_ref=mu_ref)

    def build_sigmas(
        self,
        sampling: ModelSamplingDiscreteFlow,
        steps: int,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Build FLUX.2 Klein sigma schedule via FlowMatchEulerDiscreteScheduler when available."""
        return build_diffusers_flow_sigmas(
            getattr(self.pipe, "scheduler", None),
            steps,
            sampling.shift,
            device=device,
            unit_linspace=True,
        )  # (steps + 1,)

    def _vae_dtype(self) -> torch.dtype:
        dtype = getattr(self.pipe.vae, "dtype", None)
        if isinstance(dtype, torch.dtype):
            return dtype
        return self.device_info.dtype

    def _bn_mean_and_std(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        vae = self.pipe.vae
        eps = float(getattr(getattr(vae, "config", None), "batch_norm_eps", DEFAULT_FLUX2_BATCH_NORM_EPS))
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)  # (1, C, 1, 1)
        var = vae.bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)  # (1, C, 1, 1)
        std = torch.sqrt(var + eps)  # (1, C, 1, 1)
        return mean, std

    def encode_prompts(self, prompts: Sequence[str], negative_prompt: str = "") -> Flux2CondBundle:
        """Encode prompts (and negative prompt for undistilled base checkpoints) via Qwen3."""
        prompt_list = list(prompts)
        try:
            with torch.no_grad():
                prompt_embeds, text_ids = self.pipe.encode_prompt(
                    prompt=prompt_list,
                    device=self.execution_device,
                )
                if self.is_distilled:
                    neg_embeds: torch.Tensor | None = None
                    neg_text_ids: torch.Tensor | None = None
                else:
                    neg_embeds, neg_text_ids = self.pipe.encode_prompt(
                        prompt=[negative_prompt] * len(prompt_list),
                        device=self.execution_device,
                    )
        finally:
            if self._offloaded_text_encoder:
                flush_vram()
        return prompt_embeds, text_ids, neg_embeds, neg_text_ids

    def make_denoiser(
        self,
        cond: Flux2CondBundle,
        sampling: ModelSamplingDiscreteFlow,
        cfg_scale: float,
        steps: int,
        stage: int,
        skip_layer_config: SkipLayerConfig | None = None,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Build an x0 denoiser for FLUX.2 Klein (SLG is not used by FLUX.2)."""
        del steps, stage, skip_layer_config
        prompt_embeds, text_ids, neg_embeds, neg_text_ids = cond
        split_cfg = bool(
            self.device_info.low_vram
            or (self.device_info.vram_gb is not None and self.device_info.vram_gb < FLUX2_FULL_GPU_MIN_VRAM_GB)
        )
        return DiffusersFlux2KleinDenoiser(
            transformer=self.pipe.transformer,
            sampling=sampling,
            prompt_embeds=prompt_embeds,
            text_ids=text_ids,
            negative_prompt_embeds=neg_embeds,
            negative_text_ids=neg_text_ids,
            cfg_scale=cfg_scale,
            is_distilled=self.is_distilled,
            split_cfg=split_cfg,
        )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Encode RGB tensors (B, 3, H, W) in [0, 1] into BN-normalized patchified FLUX.2 latents."""
        device = self.execution_device
        vae_input = (2.0 * image - 1.0).to(device=device, dtype=self._vae_dtype())  # (B, 3, H, W)
        with torch.no_grad():
            latent_dist = self.pipe.vae.encode(vae_input).latent_dist
            # Use the distribution mean (.mode()) instead of random .sample() for exact reproducibility.
            encoded = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.sample()  # (B, 32, H/8, W/8)
        patchified = patchify_latents(encoded.float())  # (B, 32, H/8, W/8) -> (B, 128, H/16, W/16)
        bn_mean, bn_std = self._bn_mean_and_std(device)
        return (patchified - bn_mean) / bn_std  # (B, 128, H/16, W/16)

    def decode_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode BN-normalized patchified FLUX.2 latents into RGB tensors (B, 3, H, W) in [0, 1]."""
        device = self.execution_device
        bn_mean, bn_std = self._bn_mean_and_std(device)
        denorm = latent.to(device=device, dtype=torch.float32) * bn_std + bn_mean  # (B, 128, H/16, W/16)
        unpatched = unpatchify_latents(denorm)  # (B, 128, H/16, W/16) -> (B, 32, H/8, W/8)
        vae_latent = unpatched.to(device=device, dtype=self._vae_dtype())  # (B, 32, H/8, W/8)
        with torch.no_grad():
            decoded = self.pipe.vae.decode(vae_latent, return_dict=False)[0]  # (B, 32, H/8, W/8) -> (B, 3, H, W)
        return torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0)  # (B, 3, H, W)
