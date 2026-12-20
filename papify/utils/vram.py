"""Device/VRAM detection and memory-saving helpers for diffusers pipelines."""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import torch

LOW_VRAM_THRESHOLD_GB = 10.0
DIRECT_GPU_LOAD_MIN_VRAM_GB = 12.0


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved execution device, dtype, and memory profile."""

    device: str
    dtype: torch.dtype
    vram_gb: float | None
    low_vram: bool
    device_name: str


def _mps_available() -> bool:
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def detect_device(
    preferred: str | None = None,
    low_vram: bool | None = None,
) -> DeviceInfo:
    """Detect best available compute device and determine FP16 / low-VRAM settings."""
    if preferred is not None:
        device = preferred.strip().lower()
        if device not in {"cuda", "mps", "cpu"} and not device.startswith("cuda:"):
            raise ValueError(f"Unsupported device {preferred!r}; expected cuda, mps, or cpu.")
    elif torch.cuda.is_available():
        device = "cuda"
    elif _mps_available():
        device = "mps"
    else:
        device = "cpu"

    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device {device!r}, but CUDA is not available.")
        device_idx = int(device.split(":", 1)[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(device_idx)
        vram_gb = props.total_memory / (1024**3)
        use_low_vram = (vram_gb < LOW_VRAM_THRESHOLD_GB) if low_vram is None else bool(low_vram)
        return DeviceInfo(
            device=device,
            dtype=torch.float16,
            vram_gb=round(vram_gb, 2),
            low_vram=use_low_vram,
            device_name=props.name,
        )

    if device == "mps":
        return DeviceInfo(
            device="mps",
            dtype=torch.float32,
            vram_gb=None,
            low_vram=bool(low_vram),
            device_name="Apple MPS",
        )

    return DeviceInfo(
        device="cpu",
        dtype=torch.float32,
        vram_gb=None,
        low_vram=bool(low_vram),
        device_name="CPU",
    )


def should_direct_load_gpu(device_info: DeviceInfo, *, use_t5: bool = False) -> bool:
    """Return True when weights fit comfortably in GPU VRAM to avoid CPU RAM OOM."""
    return (
        device_info.device == "cuda"
        and not use_t5
        and device_info.vram_gb is not None
        and device_info.vram_gb >= DIRECT_GPU_LOAD_MIN_VRAM_GB
    )


def configure_pipeline_memory(
    pipe: Any,
    device_info: DeviceInfo,
    *,
    already_on_device: bool = False,
) -> None:
    """Enable CPU offloading (CUDA default) and VAE slicing/tiling in low-VRAM mode."""
    if device_info.device.startswith("cuda"):
        if not already_on_device:
            if hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device_info.device)
        if device_info.low_vram:
            vae = getattr(pipe, "vae", None)
            if vae is not None:
                if hasattr(vae, "enable_slicing"):
                    vae.enable_slicing()
                if hasattr(vae, "enable_tiling"):
                    vae.enable_tiling()
    else:
        if hasattr(pipe, "to"):
            pipe.to(device_info.device)


def flush_vram() -> None:
    """Release Python garbage and cached GPU memory (including IPC handles) if CUDA is available."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()
