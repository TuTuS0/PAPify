"""Unit tests for built-in palettes and custom Hex / .pal / .gpl parsers."""

from __future__ import annotations

from pathlib import Path

import pytest

from papify.palettes import (
    get_palette,
    get_palette_display_name,
    list_palettes,
    load_palette_file,
    parse_gpl_palette,
    parse_hex_palette,
    parse_jasc_pal,
    render_palette_swatch,
    resolve_palette,
)


def test_builtin_palettes_and_aliases() -> None:
    catalog = list_palettes()
    assert catalog["gameboy"] == 4
    assert catalog["pico8"] == 16
    assert catalog["sweetie16"] == 16
    assert catalog["dawnbringer16"] == 16
    assert catalog["endesga32"] == 32
    assert catalog["aap64"] == 64
    assert catalog["resurrect64"] == 64
    assert catalog["endesga64"] == 64

    assert get_palette("GameBoy 4") == get_palette("gameboy")
    assert get_palette("PICO-8") == get_palette("pico8")
    assert get_palette("Sweetie-16") == get_palette("sweetie16")
    assert get_palette("Endesga_32_Palette") == get_palette("endesga32")
    assert get_palette_display_name("pico8") == "PICO-8"

    with pytest.raises(KeyError):
        get_palette("nonexistent_palette")


def test_parse_hex_jasc_gpl_and_files(tmp_path: Path) -> None:
    hex_colors = parse_hex_palette("#ff0000, 00ff00\n#00f")
    assert hex_colors == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]

    jasc_text = "JASC-PAL\n0100\n3\n0 0 0\n128 64 32\n255 255 255\n"
    assert parse_jasc_pal(jasc_text) == [(0, 0, 0), (128, 64, 32), (255, 255, 255)]

    gpl_text = "GIMP Palette\nName: Test\nColumns: 2\n# comment\n10 20 30\tDark\n240 250 255 Light\n"
    assert parse_gpl_palette(gpl_text) == [(10, 20, 30), (240, 250, 255)]

    pal_file = tmp_path / "custom.pal"
    pal_file.write_text(jasc_text, encoding="utf-8")
    assert load_palette_file(pal_file) == [(0, 0, 0), (128, 64, 32), (255, 255, 255)]

    gpl_file = tmp_path / "custom.gpl"
    gpl_file.write_text(gpl_text, encoding="utf-8")
    assert load_palette_file(gpl_file) == [(10, 20, 30), (240, 250, 255)]


def test_resolve_palette_variants() -> None:
    assert resolve_palette(None) is None
    assert resolve_palette("none") is None
    assert resolve_palette("unconstrained") is None
    assert resolve_palette(16) == 16
    assert resolve_palette("16") == 16
    assert resolve_palette("pico8") == get_palette("pico8")
    assert resolve_palette("#000000, #ffffff") == [(0, 0, 0), (255, 255, 255)]
    assert resolve_palette([(1, 2, 3), (4, 5, 6)]) == [(1, 2, 3), (4, 5, 6)]

    with pytest.raises(ValueError):
        resolve_palette(1)
    with pytest.raises(ValueError):
        resolve_palette([(300, 0, 0)])


def test_render_palette_swatch() -> None:
    img = render_palette_swatch(get_palette("sweetie16"), width=160, height=32)
    assert img.size == (160, 32)
    assert img.mode == "RGB"
