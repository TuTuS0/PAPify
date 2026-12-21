"""Lightweight CPU/mock tests for scripts/benchmark_flux2_colab.py."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import torch

from scripts import benchmark_flux2_colab as bench


def test_default_sweep_defaults() -> None:
    assert bench.DEFAULT_GRIDS == (64, 48, 128)
    assert len(bench.DEFAULT_PROMPTS) == 5
    assert len(bench.DEFAULT_SWEEP_CONFIGS) == 10
    assert len(bench.FULL_GRID_SWEEP) == 16
    assert len({p.tag for p in bench.DEFAULT_SWEEP_CONFIGS}) == len(bench.DEFAULT_SWEEP_CONFIGS)
    assert len({p.tag for p in bench.FULL_GRID_SWEEP}) == len(bench.FULL_GRID_SWEEP)


def test_run_sweep_reuses_stage1_and_writes_zip(tmp_path: Path) -> None:
    encode_calls: list[tuple[str, str]] = []
    stage1_calls: list[tuple[int, int]] = []
    stage2_calls: list[dict] = []

    class _MockBackbone:
        def encode_prompts(self, prompts, negative_prompt: str = ""):
            encode_calls.append((prompts[0], negative_prompt))
            return {"prompt": prompts[0]}

    class _MockPipeline:
        def __init__(self) -> None:
            self.backbone = _MockBackbone()
            self._x0_by_key: dict[tuple[int, int], torch.Tensor] = {}

        def run_stage1(self, prompts, config, seeds, cond=None, progress=False):
            del prompts, progress
            assert cond is not None
            key = (config.grid_size, seeds[0])
            stage1_calls.append(key)
            x0 = torch.full((1, 3, config.height, config.width), 0.25 + 0.01 * seeds[0], dtype=torch.float32)  # (1, 3, H, W)
            self._x0_by_key[key] = x0
            return x0

        def run_stage2(self, image_x0, prompts, config, seeds, cond=None, progress=False):
            del prompts, progress
            assert cond is not None
            key = (config.grid_size, seeds[0])
            assert torch.equal(image_x0, self._x0_by_key[key])
            stage2_calls.append(
                {
                    "grid": config.grid_size,
                    "seed": seeds[0],
                    "flow_shift_2": config.flow_shift_2,
                    "t_start": config.t_start,
                    "k_skip": config.k_skip,
                }
            )
            return {
                "image_x0_pap": image_x0.clone(),  # (1, 3, H, W)
                "image_x_end_pap": (image_x0 * 0.5).clamp(0.0, 1.0),  # (1, 3, H, W)
            }

    prompts = [("pixel slime", 11), ("pixel castle", 22)]
    sweep = (
        bench.SweepPoint(flow_shift_2=6.0, t_start=0.60, k_skip=5),
        bench.SweepPoint(flow_shift_2=12.0, t_start=0.50, k_skip=3),
    )
    out_dir = tmp_path / "out"
    zip_path = tmp_path / "sweep.zip"

    result_zip = bench.run_sweep(
        _MockPipeline(),
        grids=(64, 48, 128),
        prompts_and_seeds=prompts,
        sweep_points=sweep,
        out_dir=out_dir,
        zip_path=zip_path,
        steps=50,
        cfg_scale=4.0,
    )

    assert result_zip == zip_path and zip_path.is_file()
    # Stage 1 & encode_prompts run strictly once per (grid, prompt).
    assert len(encode_calls) == 6
    assert len(stage1_calls) == 6
    assert len(stage2_calls) == 12

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_stage1_runs"] == 6
    assert manifest["total_stage2_runs"] == 12
    assert len(manifest["runs"]) == 12

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
    assert "manifest.json" in names
    assert "summary.csv" in names
    assert any(n.endswith("/x0_stage1.png") for n in names)
    assert any(n.endswith("/x0_direct_pap.png") for n in names)
    assert any(n.endswith("/contact_sheet.png") for n in names)
    assert sum(1 for n in names if "/native/" in n and n.endswith(".png")) == 12
    assert sum(1 for n in names if "/hd/" in n and n.endswith(".png")) == 12


def test_parse_args_defaults() -> None:
    args = bench.parse_args([])
    assert args.grids == [64, 48, 128]
    assert args.num_images == 5
    assert args.steps == 50
    assert args.cfg == 4.0
    assert args.full_grid is False
    assert args.lowvram is False
    assert args.no_download is False
    with pytest.raises(SystemExit):
        bench.parse_args(["--num-images", "abc"])
