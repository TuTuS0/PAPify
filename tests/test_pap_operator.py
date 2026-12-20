"""Lightweight CPU unit tests for PAP operator and FP32 diversity-weighted k-means."""

from __future__ import annotations

import colorsys

import pytest
import torch
from PIL import Image

from papify.core.pap_operator import (
    apply_pap_batch,
    extract_kmeans_palettes,
    is_palette_batch,
    pap_project_pil,
    pap_project_tensor,
)
from papify.palettes import get_palette


def test_pap_unconstrained_exact_block_average() -> None:
    gen = torch.Generator().manual_seed(0)
    images = torch.rand((2, 3, 32, 32), generator=gen, dtype=torch.float32)  # (2, 3, 32, 32)
    actual = pap_project_tensor(images, pixel_size=8, palette=None, do_paping=True)  # (2, 3, 32, 32)

    assert actual.shape == images.shape
    for b in range(2):
        for by in range(4):
            for bx in range(4):
                src_block = images[b, :, by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8]  # (3, 8, 8)
                mean_rgb = src_block.mean(dim=(1, 2), keepdim=True).expand_as(src_block)  # (3, 8, 8)
                out_block = actual[b, :, by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8]  # (3, 8, 8)
                assert torch.allclose(out_block, mean_rgb, atol=1e-6)


def test_pap_rgb_hsv_perceptual_matching() -> None:
    # Saturated red-orange pixel: closer in pure RGB to a muted gray than to bright red,
    # but the RGB+HSV perceptual score (hue weight 4.0 + sat weight 1.0) prefers matching hue.
    palette = [(120, 120, 120), (255, 40, 0)]
    pixel_rgb = (180, 90, 70)
    images = torch.tensor(pixel_rgb, dtype=torch.float32).view(1, 3, 1, 1).expand(1, 3, 8, 8) / 255.0  # (1, 3, 8, 8)
    out = pap_project_tensor(images, pixel_size=8, palette=palette, do_paping=True)  # (1, 3, 8, 8)

    # Independent Python reference using colorsys HSV formula.
    def score(rgb_a: tuple[int, int, int], rgb_b: tuple[int, int, int]) -> float:
        rgb_d = sum((a - b) ** 2 for a, b in zip(rgb_a, rgb_b)) ** 0.5 / 255.0
        ha, sa, _ = colorsys.rgb_to_hsv(*(c / 255.0 for c in rgb_a))
        hb, sb, _ = colorsys.rgb_to_hsv(*(c / 255.0 for c in rgb_b))
        hd = min(abs(ha - hb), 1.0 - abs(ha - hb))
        return rgb_d + 4.0 * (sa * sb) * hd + 1.0 * abs(sa - sb)

    expected_rgb = min(palette, key=lambda c: score(pixel_rgb, c))
    got_rgb = tuple(int(v) for v in (out[0, :, 0, 0] * 255.0).round().tolist())  # (3,)
    assert got_rgb == expected_rgb


def test_pap_block_constancy_and_palette_membership() -> None:
    gen = torch.Generator().manual_seed(7)
    images = torch.rand((1, 3, 32, 32), generator=gen, dtype=torch.float32)  # (1, 3, 32, 32)
    palette = get_palette("gameboy")
    out = pap_project_tensor(images, pixel_size=8, palette=palette)  # (1, 3, 32, 32)

    assert out.shape == images.shape
    assert out.dtype == images.dtype
    assert out.device == images.device

    for by in range(4):
        for bx in range(4):
            block = out[0, :, by * 8 : (by + 1) * 8, bx * 8 : (bx + 1) * 8]  # (3, 8, 8)
            first = block[:, 0:1, 0:1]  # (3, 1, 1)
            assert torch.allclose(block, first, atol=1e-6)

    allowed = set(palette)
    rgb_u8 = (out[0].permute(1, 2, 0) * 255.0).round().byte().tolist()  # (32, 32, 3)
    for row in rgb_u8:
        for px in row:
            assert (px[0], px[1], px[2]) in allowed


def test_pap_validation_errors() -> None:
    x = torch.zeros((1, 3, 30, 32))  # (1, 3, 30, 32)
    with pytest.raises(ValueError):
        pap_project_tensor(x, pixel_size=8)
    with pytest.raises(ValueError):
        pap_project_tensor(torch.zeros((3, 16, 16)), pixel_size=4)  # (3, 16, 16)
    with pytest.raises(ValueError):
        pap_project_tensor(torch.zeros((1, 3, 16, 16)), pixel_size=0)  # (1, 3, 16, 16)
    with pytest.raises(ValueError):
        pap_project_tensor(torch.zeros((1, 3, 16, 16)), pixel_size=4, palette=[])  # (1, 3, 16, 16)


def test_extract_kmeans_palettes_deterministic_and_bounded() -> None:
    gen = torch.Generator().manual_seed(123)
    raw = torch.rand((2, 3, 32, 32), generator=gen)  # (2, 3, 32, 32)
    blocked = pap_project_tensor(raw, pixel_size=4, palette=None)  # (2, 3, 32, 32)

    pal1 = extract_kmeans_palettes(blocked, pixel_size=4, k=8, n_iter=20, diversity=0.8)
    pal2 = extract_kmeans_palettes(blocked, pixel_size=4, k=8, n_iter=20, diversity=0.8)

    assert pal1 == pal2
    assert len(pal1) == 2
    assert is_palette_batch(pal1)
    assert not is_palette_batch([])
    for pal in pal1:
        assert len(pal) == 8
        for r, g, b in pal:
            assert 0 <= r <= 255 and 0 <= g <= 255 and 0 <= b <= 255

    reprojected = apply_pap_batch(blocked, pixel_size=4, palette=pal1, do_pixel_art=True)  # (2, 3, 32, 32)
    assert reprojected.shape == blocked.shape


def test_pap_project_pil() -> None:
    img = Image.new("RGB", (32, 32), color=(200, 30, 80))
    out = pap_project_pil(img, pixel_size=8, palette=get_palette("sweetie16"))
    assert out.size == (32, 32)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) in set(get_palette("sweetie16"))
