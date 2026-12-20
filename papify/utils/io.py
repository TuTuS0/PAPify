"""Tensor/PIL conversion and exact native + Nearest-Neighbor HD export helpers."""

from __future__ import annotations

import io
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch


def slugify(text: str, max_len: int = 40, default: str = "papify") -> str:
    """Convert arbitrary text into a short filesystem-safe ASCII slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:max_len].rstrip("_") or default


def pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a float32 RGB tensor of shape (1, 3, H, W) in [0, 1]."""
    import torch

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)  # (H, W, 3)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0)  # (H, W, 3) -> (1, 3, H, W)
    return tensor.float() / 255.0  # (1, 3, H, W)


def tensor_to_pil(image: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) or (3, H, W) tensor in [0, 1] to an RGB PIL image."""
    if image.dim() == 4:
        if image.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for tensor_to_pil, got shape {tuple(image.shape)}.")
        chw = image.squeeze(0)  # (1, 3, H, W) -> (3, H, W)
    elif image.dim() == 3:
        chw = image  # (3, H, W)
    else:
        raise ValueError(f"Expected 3D or 4D tensor for tensor_to_pil, got shape {tuple(image.shape)}.")
    if chw.shape[0] != 3:
        raise ValueError(f"Expected 3 RGB channels, got {chw.shape[0]}.")
    array = chw.detach().cpu().clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).numpy()  # (3, H, W) -> (H, W, 3)
    return Image.fromarray(array, mode="RGB")


def to_native_pixel_art(image: Image.Image, pixel_size: int) -> Image.Image:
    """Downsample a block-aligned RGB canvas to its exact native pixel-art grid."""
    if not isinstance(pixel_size, int) or pixel_size <= 0:
        raise ValueError(f"pixel_size must be a positive integer, got {pixel_size!r}.")
    width, height = image.size
    if width % pixel_size != 0 or height % pixel_size != 0:
        raise ValueError(
            f"Image size ({width}, {height}) is not divisible by pixel_size={pixel_size}."
        )
    native_size = (width // pixel_size, height // pixel_size)
    return image.convert("RGB").resize(native_size, resample=Image.Resampling.NEAREST)


def upscale_nearest(image: Image.Image, scale: int) -> Image.Image:
    """Upscale an image with crisp Nearest-Neighbor resampling."""
    if not isinstance(scale, int) or scale < 1:
        raise ValueError(f"scale must be an integer >= 1, got {scale!r}.")
    if scale == 1:
        return image.convert("RGB").copy()
    width, height = image.size
    return image.convert("RGB").resize((width * scale, height * scale), resample=Image.Resampling.NEAREST)


def export_pixel_art(
    native_image: Image.Image,
    output_dir: str | Path,
    stem: str,
    upscale_factor: int = 8,
) -> tuple[Path, Path]:
    """Save native grid PNG and Nearest-Neighbor HD PNG, returning (native_path, hd_path)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_path = out_dir / f"{stem}_native.png"
    hd_path = out_dir / f"{stem}_x{upscale_factor}.png"
    native_image.convert("RGB").save(native_path, format="PNG")
    upscale_nearest(native_image, upscale_factor).save(hd_path, format="PNG")
    return native_path, hd_path


def export_batch_zip(
    items: Sequence[tuple[str, Image.Image, Image.Image]],
    zip_path: str | Path,
) -> Path:
    """Package (stem, native_image, hd_image) tuples into a ZIP with native/ and hd/ folders."""
    if not items:
        raise ValueError("Cannot create batch ZIP archive from an empty list of items.")
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(target, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for stem, native_img, hd_img in items:
            native_buf = io.BytesIO()
            native_img.convert("RGB").save(native_buf, format="PNG")
            zf.writestr(f"native/{stem}.png", native_buf.getvalue())

            hd_buf = io.BytesIO()
            hd_img.convert("RGB").save(hd_buf, format="PNG")
            zf.writestr(f"hd/{stem}.png", hd_buf.getvalue())
    return target


def save_gif(
    frames: Sequence[Image.Image],
    output_path: str | Path,
    duration_ms: int = 180,
) -> Path:
    """Save a sequence of PIL frames as a looping animated GIF."""
    if not frames:
        raise ValueError("Cannot save GIF with no frames.")
    if duration_ms <= 0:
        raise ValueError(f"duration_ms must be positive, got {duration_ms}.")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rgb_frames = [frame.convert("RGB") for frame in frames]
    rgb_frames[0].save(
        target,
        format="GIF",
        save_all=True,
        append_images=rgb_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return target
