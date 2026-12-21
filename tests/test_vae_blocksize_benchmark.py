"""Lightweight CPU/mock unit tests for scripts/benchmark_flux2_vae_blocksize.py."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from scripts import benchmark_flux2_vae_blocksize as vae_bench


def test_generate_block_gaussian_batch_exact_blocks() -> None:
    for p in (1, 3, 4, 5, 7, 8, 13, 16):
        gen1 = torch.Generator(device="cpu").manual_seed(42)
        gen2 = torch.Generator(device="cpu").manual_seed(42)
        batch1 = vae_bench.generate_block_gaussian_batch(2, 64, 64, p, generator=gen1)  # (2, 3, 64, 64)
        batch2 = vae_bench.generate_block_gaussian_batch(2, 64, 64, p, generator=gen2)  # (2, 3, 64, 64)
        assert batch1.shape == (2, 3, 64, 64)
        assert torch.equal(batch1, batch2)
        assert float(batch1.min()) >= 0.0 and float(batch1.max()) <= 1.0
        # Check interior full block [0:p, 0:p] is strictly constant.
        first_block = batch1[:, :, :p, :p]  # (2, 3, p, p)
        assert torch.allclose(first_block, first_block[:, :, :1, :1].expand_as(first_block))

    with pytest.raises(ValueError):
        vae_bench.generate_block_gaussian_batch(1, 64, 64, 0)


def test_evaluate_plot_and_save_mock_flux2_vae(tmp_path: Path) -> None:
    class _DummyLatentDist:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._tensor = tensor  # (B, 32, H/8, W/8)

        def mode(self) -> torch.Tensor:
            return self._tensor  # (B, 32, H/8, W/8)

    class _MockFlux2VAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(batch_norm_eps=1e-4)
            self.bn = SimpleNamespace(
                running_mean=torch.full((128,), 0.25, dtype=torch.float32),
                running_var=torch.full((128,), 4.0, dtype=torch.float32),
            )

        def encode(self, image: torch.Tensor):
            small = torch.nn.functional.avg_pool2d(image, kernel_size=8, stride=8)  # (B, 3, H/8, W/8)
            padded = torch.zeros(
                (image.shape[0], 32, small.shape[2], small.shape[3]),
                dtype=image.dtype,
                device=image.device,
            )  # (B, 32, H/8, W/8)
            padded[:, :3] = small  # (B, 32, H/8, W/8)
            return SimpleNamespace(latent_dist=_DummyLatentDist(padded))

        def decode(self, latent: torch.Tensor, return_dict: bool = False):
            del return_dict
            rgb = latent[:, :3, :, :].clamp(-1.0, 1.0)  # (B, 3, H/8, W/8)
            rgb = torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")  # (B, 3, H, W)
            return (rgb,)

    vae = _MockFlux2VAE()
    results = vae_bench.evaluate_vae_block_sizes(
        vae,
        resolutions=(64, 128),
        block_sizes=(1, 2, 4, 8, 16),
        num_images=4,
        batch_size=2,
        seed=7,
    )
    assert set(results.keys()) == {64, 128}
    mse_by_p = {int(r["block_size"]): float(r["mse_mean"]) for r in results[64]}
    # On an 8x pooling VAE, MSE decreases monotonically toward p=8 and is ~0 at p=8 and p=16.
    assert mse_by_p[1] > mse_by_p[2] > mse_by_p[4] > mse_by_p[8]
    assert mse_by_p[8] < 1e-6
    assert mse_by_p[16] < 1e-6

    json_path, csv_path = vae_bench.save_results_table(results, tmp_path)
    assert json_path.is_file() and csv_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {"64", "128"}

    p64 = vae_bench.plot_resolution_mse(64, results[64], tmp_path / "vae_mse_64.png")
    p128 = vae_bench.plot_resolution_mse(128, results[128], tmp_path / "vae_mse_128.png")
    p_comb = vae_bench.plot_combined_mse(results, tmp_path / "vae_mse_512_vs_1024.png")
    for path in (p64, p128, p_comb):
        assert path.is_file() and path.stat().st_size > 0
        with Image.open(path) as img:
            assert img.size[0] > 400 and img.size[1] > 300


def test_parse_args_defaults() -> None:
    args = vae_bench.parse_args([])
    assert args.resolutions == [512, 1024]
    assert args.min_block == 1
    assert args.max_block == 16
    assert args.num_images == 32
    assert args.batch_size == 8
