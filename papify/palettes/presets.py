"""Built-in pixel art palettes and Hex / .pal / .gpl parsers."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw

RGBColor = tuple[int, int, int]

PALETTES: dict[str, list[RGBColor]] = {
    "gameboy": [
        (15, 56, 15),
        (48, 98, 48),
        (139, 172, 15),
        (155, 188, 15),
    ],
    "sweetie16": [
        (26, 28, 44),     # #1a1c2c
        (93, 39, 93),     # #5d275d
        (177, 62, 83),    # #b13e53
        (239, 125, 87),   # #ef7d57
        (255, 205, 117),  # #ffcd75
        (167, 240, 112),  # #a7f070
        (56, 183, 100),   # #38b764
        (37, 113, 121),   # #257179
        (41, 54, 111),    # #29366f
        (59, 93, 201),    # #3b5dc9
        (65, 166, 246),   # #41a6f6
        (115, 239, 247),  # #73eff7
        (244, 244, 244),  # #f4f4f4
        (148, 176, 194),  # #94b0c2
        (86, 108, 134),   # #566c86
        (51, 60, 87),     # #333c57
    ],
    "pico8": [
        (0, 0, 0),
        (29, 43, 83),
        (126, 37, 83),
        (0, 135, 81),
        (171, 82, 54),
        (95, 87, 79),
        (194, 195, 199),
        (255, 241, 232),
        (255, 0, 77),
        (255, 163, 0),
        (255, 236, 39),
        (0, 228, 54),
        (41, 173, 255),
        (131, 118, 156),
        (255, 119, 168),
        (255, 204, 170),
    ],
    "dawnbringer16": [
        (20, 12, 28),
        (68, 36, 52),
        (48, 52, 109),
        (78, 74, 78),
        (133, 76, 48),
        (52, 101, 36),
        (208, 70, 72),
        (117, 113, 97),
        (89, 125, 206),
        (210, 125, 44),
        (133, 149, 161),
        (109, 170, 44),
        (210, 170, 153),
        (109, 194, 202),
        (218, 212, 94),
        (222, 238, 214),
    ],
    "endesga32": [
        (190, 74, 47),
        (215, 118, 67),
        (234, 212, 170),
        (228, 166, 114),
        (184, 111, 80),
        (115, 62, 57),
        (62, 39, 49),
        (162, 38, 51),
        (228, 59, 68),
        (247, 118, 34),
        (254, 174, 52),
        (254, 231, 97),
        (99, 199, 77),
        (62, 137, 72),
        (38, 92, 66),
        (25, 60, 62),
        (18, 78, 137),
        (0, 153, 219),
        (44, 232, 245),
        (255, 255, 255),
        (192, 203, 220),
        (139, 155, 180),
        (90, 105, 136),
        (58, 68, 102),
        (38, 43, 68),
        (24, 20, 37),
        (255, 0, 68),
        (104, 56, 108),
        (181, 80, 136),
        (246, 117, 122),
        (232, 183, 150),
        (194, 133, 105),
    ],
    "aap64": [
        (6, 6, 8),
        (20, 16, 19),
        (59, 23, 37),
        (115, 23, 45),
        (180, 32, 42),
        (223, 62, 35),
        (250, 106, 10),
        (249, 163, 27),
        (255, 213, 65),
        (255, 252, 64),
        (214, 242, 100),
        (156, 219, 67),
        (89, 193, 53),
        (20, 160, 46),
        (26, 122, 62),
        (36, 82, 59),
        (18, 32, 32),
        (20, 52, 100),
        (40, 92, 196),
        (36, 159, 222),
        (32, 214, 199),
        (166, 252, 219),
        (255, 255, 255),
        (254, 243, 192),
        (250, 214, 184),
        (245, 160, 151),
        (232, 106, 115),
        (188, 74, 155),
        (121, 58, 128),
        (64, 51, 83),
        (36, 34, 52),
        (34, 28, 26),
        (50, 43, 40),
        (113, 65, 59),
        (187, 117, 71),
        (219, 164, 99),
        (244, 210, 156),
        (218, 224, 234),
        (179, 185, 209),
        (139, 147, 175),
        (109, 117, 141),
        (74, 84, 98),
        (51, 57, 65),
        (66, 36, 51),
        (91, 49, 56),
        (142, 82, 82),
        (186, 117, 106),
        (233, 181, 163),
        (227, 230, 255),
        (185, 191, 251),
        (132, 155, 228),
        (88, 141, 190),
        (71, 125, 133),
        (35, 103, 78),
        (50, 132, 100),
        (93, 175, 141),
        (146, 220, 186),
        (205, 247, 226),
        (228, 210, 170),
        (199, 176, 139),
        (160, 134, 98),
        (121, 103, 85),
        (90, 78, 68),
        (66, 57, 52),
    ],
    "resurrect64": [
        (46, 34, 47),
        (62, 53, 70),
        (98, 85, 101),
        (150, 108, 108),
        (171, 148, 122),
        (105, 79, 98),
        (127, 112, 138),
        (155, 171, 178),
        (199, 220, 208),
        (255, 255, 255),
        (110, 39, 39),
        (179, 56, 49),
        (234, 79, 54),
        (245, 125, 74),
        (174, 35, 52),
        (232, 59, 59),
        (251, 107, 29),
        (247, 150, 23),
        (249, 194, 43),
        (122, 48, 69),
        (158, 69, 57),
        (205, 104, 61),
        (230, 144, 78),
        (251, 185, 84),
        (76, 62, 36),
        (103, 102, 51),
        (162, 169, 71),
        (213, 224, 75),
        (251, 255, 134),
        (22, 90, 76),
        (35, 144, 99),
        (30, 188, 115),
        (145, 219, 105),
        (205, 223, 108),
        (49, 54, 56),
        (55, 78, 74),
        (84, 126, 100),
        (146, 169, 132),
        (178, 186, 144),
        (11, 94, 101),
        (11, 138, 143),
        (14, 175, 155),
        (48, 225, 185),
        (143, 248, 226),
        (50, 51, 83),
        (72, 74, 119),
        (77, 101, 180),
        (77, 155, 230),
        (143, 211, 255),
        (69, 41, 63),
        (107, 62, 117),
        (144, 94, 169),
        (168, 132, 243),
        (234, 173, 237),
        (117, 60, 84),
        (162, 75, 111),
        (207, 101, 127),
        (237, 128, 153),
        (131, 28, 93),
        (195, 36, 84),
        (240, 79, 120),
        (246, 129, 129),
        (252, 167, 144),
        (253, 203, 176),
    ],
    "endesga64": [
        (255, 0, 64),
        (19, 19, 19),
        (27, 27, 27),
        (39, 39, 39),
        (61, 61, 61),
        (93, 93, 93),
        (133, 133, 133),
        (180, 180, 180),
        (255, 255, 255),
        (199, 207, 221),
        (146, 161, 185),
        (101, 115, 146),
        (66, 76, 110),
        (42, 47, 78),
        (26, 25, 50),
        (14, 7, 27),
        (28, 18, 28),
        (57, 31, 33),
        (93, 44, 40),
        (138, 72, 54),
        (191, 111, 74),
        (230, 156, 105),
        (246, 202, 159),
        (249, 230, 207),
        (237, 171, 80),
        (224, 116, 56),
        (198, 69, 36),
        (142, 37, 29),
        (255, 80, 0),
        (237, 118, 20),
        (255, 162, 20),
        (255, 200, 37),
        (255, 235, 87),
        (211, 252, 126),
        (153, 230, 95),
        (90, 197, 79),
        (51, 152, 75),
        (30, 111, 80),
        (19, 76, 76),
        (12, 46, 68),
        (0, 57, 109),
        (0, 105, 170),
        (0, 152, 220),
        (0, 205, 249),
        (12, 241, 255),
        (148, 253, 255),
        (253, 210, 237),
        (243, 137, 245),
        (219, 63, 253),
        (122, 9, 250),
        (48, 3, 217),
        (12, 2, 147),
        (3, 25, 63),
        (59, 20, 67),
        (98, 36, 97),
        (147, 56, 143),
        (202, 82, 201),
        (200, 80, 134),
        (246, 129, 135),
        (245, 85, 93),
        (234, 50, 60),
        (196, 36, 48),
        (137, 30, 43),
        (87, 28, 39),
    ],
    "calico4": [
        (239, 235, 223),
        (232, 160, 83),
        (147, 106, 78),
        (56, 23, 1),
    ],
    "sunset32": [
        (255, 255, 255),
        (242, 234, 115),
        (236, 173, 75),
        (164, 105, 37),
        (85, 60, 33),
        (234, 77, 49),
        (148, 53, 54),
        (64, 8, 31),
        (230, 69, 122),
        (238, 163, 215),
        (141, 55, 121),
        (211, 54, 239),
        (185, 192, 250),
        (139, 124, 161),
        (72, 10, 227),
        (61, 104, 196),
        (74, 163, 232),
        (144, 232, 252),
        (7, 17, 81),
        (117, 249, 207),
        (73, 160, 153),
        (58, 101, 105),
        (124, 222, 70),
        (69, 148, 70),
        (22, 53, 28),
        (175, 189, 159),
        (154, 149, 46),
        (88, 98, 28),
        (206, 162, 147),
        (129, 124, 113),
        (74, 73, 86),
        (0, 0, 0),
    ],
    "pastel42": [
        (243, 174, 172),
        (245, 194, 173),
        (248, 214, 175),
        (251, 234, 177),
        (255, 255, 180),
        (221, 254, 179),
        (189, 253, 178),
        (189, 253, 215),
        (189, 253, 254),
        (178, 211, 251),
        (170, 170, 249),
        (205, 172, 249),
        (243, 174, 250),
        (243, 174, 210),
        (162, 115, 114),
        (163, 129, 115),
        (165, 142, 116),
        (168, 156, 118),
        (170, 170, 119),
        (147, 169, 119),
        (126, 168, 118),
        (126, 168, 143),
        (126, 168, 169),
        (119, 140, 167),
        (113, 113, 166),
        (137, 114, 166),
        (162, 115, 167),
        (162, 115, 140),
        (81, 57, 57),
        (82, 64, 57),
        (83, 71, 58),
        (84, 77, 58),
        (85, 85, 59),
        (73, 85, 59),
        (62, 84, 59),
        (62, 84, 71),
        (62, 84, 85),
        (59, 70, 84),
        (56, 56, 83),
        (68, 57, 83),
        (81, 57, 83),
        (81, 57, 69),
    ],
    "rgbi16": [
        (0, 0, 0),
        (160, 32, 20),
        (192, 100, 43),
        (64, 104, 33),
        (56, 127, 214),
        (0, 2, 141),
        (214, 60, 137),
        (177, 177, 177),
        (89, 89, 89),
        (241, 162, 57),
        (250, 224, 107),
        (154, 207, 68),
        (126, 225, 244),
        (140, 40, 216),
        (238, 124, 194),
        (255, 255, 255),
    ],
    "lego": [
        (244, 244, 244),
        (150, 150, 150),
        (160, 160, 160),
        (100, 100, 100),
        (27, 42, 52),
        (114, 0, 18),
        (180, 0, 0),
        (95, 49, 9),
        (53, 33, 0),
        (255, 201, 149),
        (187, 128, 90),
        (170, 125, 85),
        (170, 127, 46),
        (145, 80, 28),
        (214, 121, 35),
        (252, 172, 0),
        (250, 200, 10),
        (255, 236, 108),
        (215, 186, 140),
        (137, 125, 98),
        (119, 119, 78),
        (0, 69, 26),
        (0, 133, 43),
        (88, 171, 65),
        (165, 202, 24),
        (226, 249, 154),
        (112, 142, 124),
        (211, 242, 234),
        (157, 195, 247),
        (104, 195, 226),
        (70, 155, 195),
        (115, 150, 200),
        (30, 90, 168),
        (25, 50, 90),
        (112, 129, 154),
        (205, 164, 222),
        (160, 110, 185),
        (68, 26, 145),
        (144, 31, 118),
        (211, 53, 157),
        (255, 158, 205),
        (223, 102, 149),
        (201, 26, 9),
        (99, 95, 82),
        (255, 128, 13),
        (240, 143, 28),
        (245, 205, 47),
        (192, 255, 0),
        (35, 120, 65),
        (86, 230, 70),
        (174, 233, 239),
        (85, 154, 183),
        (0, 32, 160),
        (165, 165, 203),
    ],
    "embroidery": [
        (229, 181, 177),
        (119, 121, 63),
        (160, 113, 168),
        (164, 65, 39),
        (201, 105, 128),
        (173, 206, 214),
        (164, 139, 174),
        (218, 162, 181),
        (223, 180, 145),
        (220, 173, 171),
        (207, 111, 130),
        (224, 219, 207),
        (118, 125, 69),
        (238, 203, 145),
        (207, 105, 130),
        (20, 29, 51),
        (44, 111, 66),
    ],
    "minecraft": [
        (154, 43, 158),
        (156, 58, 154),
        (177, 87, 177),
        (191, 103, 183),
        (175, 76, 174),
        (131, 99, 186),
        (104, 59, 146),
        (113, 48, 165),
        (168, 127, 171),
        (164, 130, 171),
        (133, 113, 168),
        (89, 58, 129),
        (246, 239, 238),
        (225, 226, 222),
        (199, 215, 207),
        (89, 151, 148),
        (204, 203, 205),
        (66, 136, 144),
        (63, 109, 106),
        (69, 75, 79),
        (60, 117, 133),
        (57, 118, 121),
        (73, 79, 79),
        (75, 75, 76),
    ],
}

_DISPLAY_NAMES: dict[str, str] = {
    "gameboy": "GameBoy 4",
    "pico8": "PICO-8",
    "sweetie16": "Sweetie-16",
    "dawnbringer16": "DawnBringer 16",
    "endesga32": "Endesga 32",
    "aap64": "AAP-64",
    "resurrect64": "Resurrect 64",
    "endesga64": "Endesga 64",
    "calico4": "Calico 4",
    "sunset32": "Sunset 32",
    "pastel42": "Pastel 42",
    "rgbi16": "RGBI 16",
    "lego": "LEGO",
    "embroidery": "Embroidery",
    "minecraft": "Minecraft",
}

_ALIAS_MAP: dict[str, str] = {}


def _normalize_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _register_aliases() -> None:
    for canonical in PALETTES:
        _ALIAS_MAP[_normalize_key(canonical)] = canonical
        _ALIAS_MAP[_normalize_key(f"{canonical}_palette")] = canonical
    extra_aliases = {
        "gameboy4": "gameboy",
        "gb": "gameboy",
        "gb4": "gameboy",
        "pico": "pico8",
        "sweetie": "sweetie16",
        "db16": "dawnbringer16",
        "dawnbringer": "dawnbringer16",
        "edg32": "endesga32",
        "edg64": "endesga64",
        "aap": "aap64",
        "resurrect": "resurrect64",
        "calico": "calico4",
        "sunset": "sunset32",
        "sunsetcolor": "sunset32",
        "pastel": "pastel42",
        "rgbi": "rgbi16",
        "rgbienhanced": "rgbi16",
        "embrodery": "embroidery",
    }
    for alias, target in extra_aliases.items():
        _ALIAS_MAP[_normalize_key(alias)] = target
    for canonical, label in _DISPLAY_NAMES.items():
        _ALIAS_MAP[_normalize_key(label)] = canonical


_register_aliases()


def _validate_rgb_tuple(color: Sequence[int]) -> RGBColor:
    if len(color) != 3:
        raise ValueError(f"Expected RGB color of length 3, got {color!r}.")
    channels = []
    for c in color:
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 255):
            raise ValueError(f"RGB channel values must be ints in [0, 255], got {color!r}.")
        channels.append(c)
    return (channels[0], channels[1], channels[2])


def list_palettes() -> dict[str, int]:
    """Return mapping of canonical built-in palette name to color count."""
    return {name: len(colors) for name, colors in PALETTES.items()}


def get_palette_display_name(name: str) -> str:
    """Return human-readable display name for a built-in palette."""
    key = _ALIAS_MAP.get(_normalize_key(name))
    if key is None:
        raise KeyError(f"Unknown palette {name!r}. Available: {sorted(PALETTES.keys())}.")
    return _DISPLAY_NAMES.get(key, key)


def get_palette(name: str) -> list[RGBColor]:
    """Look up a built-in palette by name or alias."""
    key = _ALIAS_MAP.get(_normalize_key(name))
    if key is None:
        available = ", ".join(sorted(PALETTES.keys()))
        raise KeyError(f"Unknown palette {name!r}. Available palettes: {available}.")
    return list(PALETTES[key])


def parse_hex_palette(text: str) -> list[RGBColor]:
    """Parse hex color strings (#RRGGBB, RRGGBB, #RGB) separated by whitespace or commas."""
    colors: list[RGBColor] = []
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        tokens = [tok.strip() for tok in re.split(r"[\s,;]+", line) if tok.strip()]
        if not tokens:
            continue
        # Ignore full-line prose comments starting with '#' that are not hex colors.
        if line.startswith("#") and not re.fullmatch(r"#?(?:[0-9a-fA-F]{6}|[0-9a-fA-F]{3})", tokens[0]):
            continue
        for token in tokens:
            cleaned = token.lstrip("#")
            if re.fullmatch(r"[0-9a-fA-F]{3}", cleaned):
                cleaned = "".join(ch * 2 for ch in cleaned)
            if not re.fullmatch(r"[0-9a-fA-F]{6}", cleaned):
                raise ValueError(f"Invalid hex color token: {token!r}.")
            r = int(cleaned[0:2], 16)
            g = int(cleaned[2:4], 16)
            b = int(cleaned[4:6], 16)
            colors.append((r, g, b))
    if not colors:
        raise ValueError("No valid hex colors found in palette specification.")
    return colors


def parse_jasc_pal(content: str) -> list[RGBColor]:
    """Parse a JASC-PAL (.pal) palette string."""
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) < 4 or lines[0].upper() != "JASC-PAL":
        raise ValueError("Invalid JASC-PAL header: expected 'JASC-PAL' on line 1.")
    try:
        expected_count = int(lines[2])
    except ValueError as exc:
        raise ValueError(f"Invalid JASC-PAL color count: {lines[2]!r}.") from exc
    if expected_count <= 0:
        raise ValueError(f"JASC-PAL color count must be positive, got {expected_count}.")
    colors: list[RGBColor] = []
    for line in lines[3:]:
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"Invalid JASC-PAL RGB entry: {line!r}.")
        rgb = tuple(int(p) for p in parts)
        colors.append(_validate_rgb_tuple(rgb))
    if len(colors) != expected_count:
        raise ValueError(f"JASC-PAL declared {expected_count} colors, found {len(colors)}.")
    return colors


def parse_gpl_palette(content: str) -> list[RGBColor]:
    """Parse a GIMP (.gpl) palette string."""
    lines = content.splitlines()
    if not lines or not lines[0].strip().startswith("GIMP Palette"):
        raise ValueError("Invalid GPL header: expected 'GIMP Palette' on line 1.")
    colors: list[RGBColor] = []
    for raw_line in lines[1:]:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("Name:", "Columns:")):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Invalid GPL RGB entry: {raw_line!r}.")
        try:
            rgb = (int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError as exc:
            raise ValueError(f"Invalid GPL RGB integers: {raw_line!r}.") from exc
        colors.append(_validate_rgb_tuple(rgb))
    if not colors:
        raise ValueError("No colors found in GIMP palette file.")
    return colors


def load_palette_file(path: str | Path) -> list[RGBColor]:
    """Load a palette from .pal, .gpl, .hex, .txt, or .json file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Palette file not found: {file_path}")
    content = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower()
    if suffix == ".pal":
        return parse_jasc_pal(content)
    if suffix == ".gpl":
        return parse_gpl_palette(content)
    if suffix == ".json":
        data = json.loads(content)
        if not isinstance(data, list) or not data:
            raise ValueError("JSON palette must be a non-empty list of RGB triples or hex strings.")
        if isinstance(data[0], str):
            return parse_hex_palette("\n".join(data))
        return [_validate_rgb_tuple(c) for c in data]
    if content.lstrip().upper().startswith("JASC-PAL"):
        return parse_jasc_pal(content)
    if content.lstrip().startswith("GIMP Palette"):
        return parse_gpl_palette(content)
    return parse_hex_palette(content)


def resolve_palette(
    spec: int | str | Sequence[Sequence[int]] | None,
) -> int | list[RGBColor] | None:
    """Resolve a palette specification into None, K (int >= 2), or an RGB list."""
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError("Palette spec cannot be a boolean.")
    if isinstance(spec, int):
        if spec < 2:
            raise ValueError(f"Color count K must be >= 2, got {spec}.")
        return spec
    if isinstance(spec, str):
        stripped = spec.strip()
        if not stripped or stripped.lower() in {"none", "unconstrained"}:
            return None
        if stripped.isdigit():
            count = int(stripped)
            if count < 2:
                raise ValueError(f"Color count K must be >= 2, got {count}.")
            return count
        normalized = _normalize_key(stripped)
        if normalized in _ALIAS_MAP:
            return get_palette(_ALIAS_MAP[normalized])
        candidate = Path(stripped)
        if candidate.is_file():
            return load_palette_file(candidate)
        return parse_hex_palette(stripped)
    if isinstance(spec, Sequence):
        if not spec:
            raise ValueError("Palette color sequence cannot be empty.")
        return [_validate_rgb_tuple(color) for color in spec]
    raise TypeError(f"Unsupported palette specification type: {type(spec).__name__}.")


def render_palette_swatch(
    palette: Sequence[Sequence[int]],
    width: int = 320,
    height: int = 48,
) -> Image.Image:
    """Render a compact visual swatch bar for an RGB palette."""
    if not palette:
        raise ValueError("Cannot render swatch for an empty palette.")
    validated = [_validate_rgb_tuple(color) for color in palette]
    n = len(validated)
    rows = max(1, round(math.sqrt(n * height / max(width, 1))))
    image = Image.new("RGB", (width, height), (24, 24, 28))
    draw = ImageDraw.Draw(image)
    for row in range(rows):
        start = round(row * n / rows)
        end = round((row + 1) * n / rows)
        row_colors = validated[start:end]
        if not row_colors:
            continue
        for col, color in enumerate(row_colors):
            x0 = round(col * width / len(row_colors))
            x1 = round((col + 1) * width / len(row_colors))
            y0 = round(row * height / rows)
            y1 = round((row + 1) * height / rows)
            draw.rectangle((x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)), fill=color)
    return image
