"""PAP (Pixel Art Projection) operator and FP32 diversity-weighted k-means."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from papify.palettes.presets import RGBColor


def is_palette_batch(palette: Any) -> bool:
    """Return True if palette is a per-image batch of RGB palettes (B, K, 3)."""
    return (
        isinstance(palette, (list, tuple))
        and len(palette) > 0
        and isinstance(palette[0], (list, tuple))
        and len(palette[0]) > 0
        and isinstance(palette[0][0], (list, tuple))
    )


def rgb255_to_hsv_torch(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute HSV hue and saturation in [0, 1] from RGB values in [0, 255]."""
    rgb_norm = rgb / 255.0  # (..., 3)

    r, g, b = rgb_norm.unbind(dim=-1)  # (..., 3) -> (...), (...), (...)
    maxc = rgb_norm.max(dim=-1).values  # (..., 3) -> (...)
    minc = rgb_norm.min(dim=-1).values  # (..., 3) -> (...)
    delta = maxc - minc  # (...)
    safe_delta = delta.clamp_min(1e-8)  # (...)

    sat = delta / maxc.clamp_min(1e-8)  # (...)

    hue_r = ((g - b) / safe_delta) % 6.0  # (...)
    hue_g = ((b - r) / safe_delta) + 2.0  # (...)
    hue_b = ((r - g) / safe_delta) + 4.0  # (...)

    hue = torch.where(maxc == r, hue_r, torch.where(maxc == g, hue_g, hue_b)) / 6.0  # (...)
    hue = torch.where(delta > 0.0, hue, torch.zeros_like(hue))  # (...)

    return hue, sat


def pap_project_tensor(
    images: torch.Tensor,
    pixel_size: int,
    palette: Sequence[Sequence[int]] | torch.Tensor | None = None,
    do_paping: bool = True,
) -> torch.Tensor:
    """Apply block-averaged PAP projection with RGB+HSV perceptual palette matching.

    Args:
        images: Float tensor of shape (B, 3, H, W) in [0, 1].
        pixel_size: Square block width dividing both H and W.
        palette: Optional RGB palette of shape (N, 3) with values in [0, 255].
        do_paping: If False, return images unchanged.
    """
    if not do_paping:
        return images

    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor of shape (B, 3, H, W), got {type(images).__name__}.")
    if images.dim() != 4 or images.shape[1] != 3:
        raise ValueError(f"Expected tensor of shape (B, 3, H, W), got {tuple(images.shape)}.")
    if not isinstance(pixel_size, int) or pixel_size <= 0:
        raise ValueError(f"pixel_size must be a positive integer, got {pixel_size!r}.")

    batch, _, height, width = images.shape
    if height % pixel_size != 0 or width % pixel_size != 0:
        raise ValueError(
            f"pixel_size={pixel_size} does not divide image dimensions H={height}, W={width}."
        )

    device = images.device
    dtype = images.dtype
    x = images.float()  # (B, 3, H, W)

    low_res = F.avg_pool2d(
        x,
        kernel_size=pixel_size,
        stride=pixel_size,
    )  # (B, 3, H, W) -> (B, 3, H//pixel_size, W//pixel_size)

    if palette is None:
        out = F.interpolate(
            low_res,
            size=(height, width),
            mode="nearest",
        )  # (B, 3, H//pixel_size, W//pixel_size) -> (B, 3, H, W)
        return out.to(device=device, dtype=dtype)  # (B, 3, H, W)

    palette_tensor = torch.as_tensor(palette, device=device, dtype=torch.float32)  # (N, 3)
    if palette_tensor.dim() != 2 or palette_tensor.shape[1] != 3 or palette_tensor.shape[0] == 0:
        raise ValueError(f"palette must have non-empty shape (N, 3), got {tuple(palette_tensor.shape)}.")

    small_h = height // pixel_size
    small_w = width // pixel_size

    low_res_255 = low_res.clamp(0.0, 1.0) * 255.0  # (B, 3, small_h, small_w)
    pixels = low_res_255.permute(0, 2, 3, 1).contiguous()  # (B, 3, small_h, small_w) -> (B, small_h, small_w, 3)
    flat_pixels = pixels.reshape(-1, 3)  # (B, small_h, small_w, 3) -> (M, 3)

    rgb_dist = torch.cdist(flat_pixels, palette_tensor) / 255.0  # (M, 3), (N, 3) -> (M, N)

    pixel_hue, pixel_sat = rgb255_to_hsv_torch(flat_pixels)  # (M, 3) -> (M,), (M,)
    palette_hue, palette_sat = rgb255_to_hsv_torch(palette_tensor)  # (N, 3) -> (N,), (N,)

    hue_delta = torch.abs(pixel_hue[:, None] - palette_hue[None, :])  # (M, N)
    hue_dist = torch.minimum(hue_delta, 1.0 - hue_delta)  # (M, N)

    hue_strength = pixel_sat[:, None] * palette_sat[None, :]  # (M, N)
    sat_dist = torch.abs(pixel_sat[:, None] - palette_sat[None, :])  # (M, N)
    score = rgb_dist + 4.0 * hue_strength * hue_dist + 1.0 * sat_dist  # (M, N)

    nearest_idx = score.argmin(dim=-1)  # (M, N) -> (M,)
    mapped_pixels = palette_tensor[nearest_idx]  # (N, 3), (M,) -> (M, 3)

    mapped_pixels = mapped_pixels.reshape(batch, small_h, small_w, 3)  # (M, 3) -> (B, small_h, small_w, 3)
    low_res = mapped_pixels.permute(0, 3, 1, 2) / 255.0  # (B, small_h, small_w, 3) -> (B, 3, small_h, small_w)

    out = F.interpolate(
        low_res,
        size=(height, width),
        mode="nearest",
    )  # (B, 3, small_h, small_w) -> (B, 3, H, W)
    return out.to(device=device, dtype=dtype)  # (B, 3, H, W)


def apply_pap_batch(
    image: torch.Tensor,
    pixel_size: int,
    palette: Any = None,
    do_pixel_art: bool = True,
) -> torch.Tensor:
    """Apply PAP projection to a batch with either a shared palette or per-image palettes."""
    if not do_pixel_art:
        return image
    if is_palette_batch(palette):
        if len(palette) != image.shape[0]:
            raise ValueError(
                f"Per-image palette batch length {len(palette)} does not match batch size {image.shape[0]}."
            )
        return torch.cat(
            [
                pap_project_tensor(
                    images=image[b : b + 1],  # (B, 3, H, W) -> (1, 3, H, W)
                    pixel_size=pixel_size,
                    palette=palette[b],
                    do_paping=True,
                )  # (1, 3, H, W)
                for b in range(image.shape[0])
            ],
            dim=0,
        )  # list[(1, 3, H, W)] -> (B, 3, H, W)
    return pap_project_tensor(
        images=image,
        pixel_size=pixel_size,
        palette=palette,
        do_paping=True,
    )  # (B, 3, H, W)


def extract_kmeans_palettes(
    image_pap: torch.Tensor,
    pixel_size: int,
    k: int,
    n_iter: int = 20,
    diversity: float = 0.8,
) -> list[list[RGBColor]]:
    """Extract one K-color RGB palette per image via FP32 diversity-weighted k-means."""
    if image_pap.dim() != 4 or image_pap.shape[1] != 3:
        raise ValueError(f"Expected image_pap shape (B, 3, H, W), got {tuple(image_pap.shape)}.")
    if pixel_size <= 0:
        raise ValueError(f"pixel_size must be positive, got {pixel_size}.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter}.")

    palettes: list[list[RGBColor]] = []
    for b in range(image_pap.shape[0]):
        pixels = image_pap[b : b + 1].detach().float().clamp(0.0, 1.0) * 255.0  # (B, 3, H, W) -> (1, 3, H, W)
        pixels = pixels[:, :, ::pixel_size, ::pixel_size]  # (1, 3, H, W) -> (1, 3, H//p, W//p)
        pixels = pixels.permute(0, 2, 3, 1).reshape(-1, 3)  # (1, 3, H//p, W//p) -> (N, 3)

        # Group nearby RGB colors into 8x8x8 bins; diversity=1 gives each occupied bin equal total weight.
        _, color_bins, color_counts = torch.unique(
            (pixels / 32).long(), dim=0, return_inverse=True, return_counts=True
        )  # (N, 3) -> (C, 3), (N,), (C,)
        weights = color_counts[color_bins].float().pow(-diversity)  # (C,), (N,) -> (N,)

        # Initialize centroids deterministically along luminance quantiles.
        luma = pixels @ pixels.new_tensor([0.299, 0.587, 0.114])  # (N, 3), (3,) -> (N,)
        sorted_idx = torch.argsort(luma)  # (N,)
        init_pos = torch.linspace(0, pixels.shape[0] - 1, k, device=pixels.device).long()  # (K,)
        centroids = pixels[sorted_idx[init_pos]]  # (K, 3)

        for _ in range(n_iter):
            labels = torch.cdist(pixels, centroids).argmin(dim=1)  # (N, K) -> (N,)
            weighted_sum = torch.zeros_like(centroids)  # (K, 3)
            weight_total = pixels.new_zeros(k)  # (K,)
            weighted_sum.index_add_(0, labels, pixels * weights[:, None])  # (K, 3)
            weight_total.index_add_(0, labels, weights)  # (K,)
            centroids = torch.where(
                (weight_total > 0)[:, None],
                weighted_sum / weight_total.clamp_min(1e-12)[:, None],
                centroids,
            )  # (K, 3)

        if not torch.isfinite(centroids).all():
            raise RuntimeError("K-means palette extraction produced non-finite centroid values.")
        palette_u8 = centroids.round().clamp(0.0, 255.0).to(torch.uint8)  # (K, 3)
        raw_list = palette_u8.detach().cpu().tolist()
        palettes.append([(int(c[0]), int(c[1]), int(c[2])) for c in raw_list])

    return palettes


def pap_project_pil(
    image: Image.Image,
    pixel_size: int,
    palette: Sequence[Sequence[int]] | None = None,
    do_paping: bool = True,
) -> Image.Image:
    """Convenience wrapper applying RGB+HSV PAP projection to a PIL RGB image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)  # (H, W, 3)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).unsqueeze(0).float() / 255.0  # (H, W, 3) -> (1, 3, H, W)
    projected = pap_project_tensor(tensor, pixel_size=pixel_size, palette=palette, do_paping=do_paping)  # (1, 3, H, W)
    out = projected.squeeze(0).clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).numpy()  # (1, 3, H, W) -> (H, W, 3)
    return Image.fromarray(out, mode="RGB")
