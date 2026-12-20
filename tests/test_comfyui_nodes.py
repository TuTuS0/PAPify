"""Lightweight unit tests for PAPify V1 ComfyUI custom nodes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

import comfyui_node
from comfyui_node.nodes import (
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
    PAPifyPalette,
    PAPifySampler,
)
from papify.core.config import PAPifyOutput


def test_comfyui_mappings_v1_scope() -> None:
    assert set(comfyui_node.NODE_CLASS_MAPPINGS.keys()) == {"PAPifyPalette", "PAPifySampler"}
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())
    assert "PAPifyRefiner" not in NODE_CLASS_MAPPINGS


def test_comfyui_root_entrypoint_discovery() -> None:
    root = Path(__file__).resolve().parent.parent
    module_name = "_papify_comfy_root_test"
    spec = importlib.util.spec_from_file_location(
        module_name,
        root / "__init__.py",
        submodule_search_locations=[str(root)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        for name in [k for k in sys.modules if k == module_name or k.startswith(f"{module_name}.")]:
            sys.modules.pop(name, None)

    assert set(module.NODE_CLASS_MAPPINGS.keys()) == set(NODE_CLASS_MAPPINGS.keys())
    assert {k: v.__name__ for k, v in module.NODE_CLASS_MAPPINGS.items()} == {
        k: v.__name__ for k, v in NODE_CLASS_MAPPINGS.items()
    }
    assert module.NODE_DISPLAY_NAME_MAPPINGS == NODE_DISPLAY_NAME_MAPPINGS


def test_comfyui_input_types_schema() -> None:
    pal_inputs = PAPifyPalette.INPUT_TYPES()
    assert "mode" in pal_inputs["required"]
    assert "num_colors" in pal_inputs["required"]
    assert "preset_name" in pal_inputs["required"]
    assert "custom_hex" in pal_inputs["optional"]

    sampler_inputs = PAPifySampler.INPUT_TYPES()
    assert "prompt" in sampler_inputs["required"]
    assert "grid_preset" in sampler_inputs["required"]
    assert "palette" in sampler_inputs["optional"]
    assert PAPifySampler.RETURN_TYPES == ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")


def test_papify_palette_node() -> None:
    node = PAPifyPalette()

    spec_auto, summary_auto = node.build_palette("auto", 12, "pico8")
    assert spec_auto == 12
    assert "12" in summary_auto

    spec_preset, summary_preset = node.build_palette("preset", 16, "gameboy")
    assert isinstance(spec_preset, list) and len(spec_preset) == 4
    assert "GameBoy 4" in summary_preset

    spec_hex, summary_hex = node.build_palette("custom_hex", 16, "pico8", "#000000, #ff0077")
    assert spec_hex == [(0, 0, 0), (255, 0, 119)]
    assert "2 colors" in summary_hex

    spec_none, _ = node.build_palette("unconstrained", 16, "pico8")
    assert spec_none is None

    with pytest.raises(ValueError):
        node.build_palette("custom_hex", 16, "pico8", "   ")


def test_papify_sampler_config_builder() -> None:
    cfg32 = PAPifySampler._build_config(
        negative_prompt="blur",
        grid_preset="32x32",
        seed=11,
        steps=50,
        cfg_scale=5.0,
        k_skip=5,
        t_start=0.6,
    )
    assert (cfg32.width, cfg32.height, cfg32.pixel_size, cfg32.flow_shift_2) == (512, 512, 16, 24.0)
    assert cfg32.save_intermediates is True

    cfg64 = PAPifySampler._build_config(
        negative_prompt="",
        grid_preset="64x64",
        seed=23,
        steps=40,
        cfg_scale=4.5,
        k_skip=4,
        t_start=0.5,
        flow_shift_2=16.0,
    )
    assert (cfg64.width, cfg64.height, cfg64.pixel_size, cfg64.flow_shift_2) == (512, 512, 8, 16.0)


def test_papify_sampler_generate_mocked_if_torch_installed() -> None:
    torch = pytest.importorskip("torch")

    class _MockPipeline:
        def generate_one(self, prompt: str, config):
            del prompt
            native = Image.new("RGB", (config.grid_size, config.grid_size), (0, 228, 54))
            full = native.resize((config.width, config.height), Image.Resampling.NEAREST)
            return PAPifyOutput(
                image=full,
                native_image=native,
                seed=config.seed,
                palette=[(0, 228, 54), (0, 0, 0)],
                grid_size=(config.grid_size, config.grid_size),
                pixel_size=config.pixel_size,
                x0=full,
                x0_pap=full,
            )

    node = PAPifySampler(pipeline_provider=lambda model_id, use_t5, low_vram: _MockPipeline())
    native, hd, raw, pap, pal_json = node.generate(
        prompt="pixel slime",
        negative_prompt="",
        grid_preset="32x32",
        seed=5,
        steps=10,
        cfg_scale=5.0,
        k_skip=5,
        t_start=0.6,
        upscale_factor=4,
        low_vram=True,
    )
    assert native.shape == (1, 32, 32, 3)
    assert hd.shape == (1, 128, 128, 3)
    assert raw.shape == (1, 512, 512, 3)
    assert pap.shape == (1, 512, 512, 3)
    assert torch.all((native >= 0.0) & (native <= 1.0))
    assert json.loads(pal_json) == [[0, 228, 54], [0, 0, 0]]
