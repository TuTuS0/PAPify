#!/usr/bin/env python3
"""FLUX.2 VAE reconstruction MSE benchmark across block sizes p=1..16.

Loads ONLY `AutoencoderKLFlux2` (`subfolder="vae"`, ~320 MB, <1 GiB VRAM) from
`black-forest-labs/FLUX.2-klein-base-4B`, encodes and decodes batches of
synthetic block-constant Gaussian noise images at 512x512 and 1024x1024 for
every block size p in [1, 16], computes RGB MSE and PSNR, saves CSV/JSON tables,
and plots two figures per resolution (Linear MSE +/- std and Log-scale MSE)
plus a combined 512 vs 1024 comparison figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image, ImageDraw, ImageFont

# Allow running directly as `python scripts/benchmark_flux2_vae_blocksize.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from papify.core.config import FLUX2_KLEIN_BASE_MODEL_ID  # noqa: E402

if TYPE_CHECKING:
    import torch

DEFAULT_RESOLUTIONS: tuple[int, ...] = (512, 1024)
DEFAULT_MIN_BLOCK: int = 1
DEFAULT_MAX_BLOCK: int = 16
DEFAULT_NUM_IMAGES: int = 32
DEFAULT_BATCH_SIZE: int = 8
DEFAULT_NOISE_STD: float = 0.25
DEFAULT_SEED: int = 23
DEFAULT_BATCH_NORM_EPS: float = 1e-4
HIGHLIGHT_BLOCKS: tuple[int, ...] = (4, 8, 16)


def generate_block_gaussian_batch(
    batch_size: int,
    height: int,
    width: int,
    block_size: int,
    *,
    noise_std: float = DEFAULT_NOISE_STD,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate (B, 3, H, W) float32 block-constant Gaussian noise images in [0, 1]."""
    import torch

    if batch_size <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"Expected positive (B, H, W), got ({batch_size}, {height}, {width}).")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}.")
    if noise_std <= 0.0:
        raise ValueError(f"noise_std must be positive, got {noise_std}.")

    grid_h = math.ceil(height / block_size)
    grid_w = math.ceil(width / block_size)
    low = torch.randn(
        (batch_size, 3, grid_h, grid_w),
        dtype=torch.float32,
        generator=generator,
        device="cpu",
    )  # (B, 3, ceil(H/p), ceil(W/p))
    low = (0.5 + noise_std * low).clamp(0.0, 1.0)  # (B, 3, grid_h, grid_w)
    if block_size == 1:
        return low[:, :, :height, :width]  # (B, 3, H, W)
    expanded = low.repeat_interleave(block_size, dim=2).repeat_interleave(block_size, dim=3)  # (B, 3, grid_h*p, grid_w*p)
    return expanded[:, :, :height, :width].contiguous()  # (B, 3, H, W)


def flux2_vae_roundtrip(
    vae: Any,
    images: torch.Tensor,
    device: torch.device,
    vae_dtype: torch.dtype,
) -> torch.Tensor:
    """Run exact FLUX.2 VAE encode (.mode() + optional BN/patchify) -> decode to [0, 1] RGB."""
    import torch

    from papify.backbones.flux2_klein import patchify_latents, unpatchify_latents

    vae_input = (2.0 * images - 1.0).to(device=device, dtype=vae_dtype)  # (B, 3, H, W)
    with torch.no_grad():
        latent_dist = vae.encode(vae_input).latent_dist
        encoded = latent_dist.mode() if hasattr(latent_dist, "mode") else latent_dist.sample()  # (B, C, H/8, W/8)

        bn = getattr(vae, "bn", None)
        if bn is not None and hasattr(bn, "running_mean") and hasattr(bn, "running_var"):
            eps = float(getattr(getattr(vae, "config", None), "batch_norm_eps", DEFAULT_BATCH_NORM_EPS))
            bn_mean = bn.running_mean.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)  # (1, 4C, 1, 1)
            bn_var = bn.running_var.view(1, -1, 1, 1).to(device=device, dtype=torch.float32)  # (1, 4C, 1, 1)
            bn_std = torch.sqrt(bn_var + eps)  # (1, 4C, 1, 1)
            patchified = patchify_latents(encoded.float())  # (B, C, H/8, W/8) -> (B, 4C, H/16, W/16)
            normed = (patchified - bn_mean) / bn_std  # (B, 4C, H/16, W/16)
            denormed = normed * bn_std + bn_mean  # (B, 4C, H/16, W/16)
            unpatched = unpatchify_latents(denormed)  # (B, 4C, H/16, W/16) -> (B, C, H/8, W/8)
            vae_latent = unpatched.to(device=device, dtype=vae_dtype)  # (B, C, H/8, W/8)
        else:
            vae_latent = encoded.to(device=device, dtype=vae_dtype)  # (B, C, H/8, W/8)

        decoded = vae.decode(vae_latent, return_dict=False)[0]  # (B, C, H/8, W/8) -> (B, 3, H, W)
    return torch.clamp((decoded.float() + 1.0) / 2.0, min=0.0, max=1.0).cpu()  # (B, 3, H, W)


def evaluate_vae_block_sizes(
    vae: Any,
    *,
    resolutions: Sequence[int] = DEFAULT_RESOLUTIONS,
    block_sizes: Sequence[int] = tuple(range(DEFAULT_MIN_BLOCK, DEFAULT_MAX_BLOCK + 1)),
    num_images: int = DEFAULT_NUM_IMAGES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    noise_std: float = DEFAULT_NOISE_STD,
    seed: int = DEFAULT_SEED,
    device: torch.device | None = None,
    vae_dtype: torch.dtype | None = None,
) -> dict[int, list[dict[str, float]]]:
    """Compute per-resolution RGB MSE and PSNR stats across block_sizes."""
    import torch

    if num_images <= 0:
        raise ValueError(f"num_images must be positive, got {num_images}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if not resolutions:
        raise ValueError("resolutions must be non-empty.")
    if not block_sizes:
        raise ValueError("block_sizes must be non-empty.")

    target_device = device if device is not None else torch.device("cpu")
    target_dtype = vae_dtype if vae_dtype is not None else torch.float32
    results: dict[int, list[dict[str, float]]] = {}

    for res in resolutions:
        res_int = int(res)
        if res_int <= 0 or res_int % 16 != 0:
            raise ValueError(f"Resolution {res_int} must be positive and divisible by 16 for FLUX.2 VAE.")
        eff_batch = max(1, batch_size // 2) if res_int >= 1024 else batch_size
        rows: list[dict[str, float]] = []

        print(f"\n=== Resolution {res_int}x{res_int} (N={num_images}, batch={eff_batch}) ===", flush=True)
        for block_size in block_sizes:
            p = int(block_size)
            generator = torch.Generator(device="cpu").manual_seed(int(seed) + res_int * 100 + p)
            per_img_mse: list[torch.Tensor] = []

            t0 = time.perf_counter()
            remaining = num_images
            while remaining > 0:
                cur_bs = min(eff_batch, remaining)
                imgs = generate_block_gaussian_batch(
                    batch_size=cur_bs,
                    height=res_int,
                    width=res_int,
                    block_size=p,
                    noise_std=noise_std,
                    generator=generator,
                )  # (cur_bs, 3, H, W)
                recon = flux2_vae_roundtrip(vae, imgs, target_device, target_dtype)  # (cur_bs, 3, H, W)
                mse_vals = ((imgs - recon) ** 2).mean(dim=(1, 2, 3))  # (cur_bs, 3, H, W) -> (cur_bs,)
                per_img_mse.append(mse_vals)
                remaining -= cur_bs

            all_mse = torch.cat(per_img_mse, dim=0)  # (N,)
            mse_mean = float(all_mse.mean().item())
            mse_std = float(all_mse.std(unbiased=False).item())
            psnr_db = float(-10.0 * math.log10(max(mse_mean, 1e-12)))
            elapsed = time.perf_counter() - t0

            row = {
                "resolution": float(res_int),
                "block_size": float(p),
                "mse_mean": mse_mean,
                "mse_std": mse_std,
                "psnr_db": psnr_db,
                "num_images": float(num_images),
                "elapsed_s": round(elapsed, 3),
            }
            rows.append(row)
            print(
                f"  p={p:2d} | MSE={mse_mean:.6f} +/- {mse_std:.6f} | PSNR={psnr_db:6.2f} dB | {elapsed:.2f}s",
                flush=True,
            )

        results[res_int] = rows

    return results


def _draw_pil_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    rows: Sequence[dict[str, float]],
    title: str,
    *,
    log_scale: bool = False,
) -> None:
    """Fallback chart renderer when matplotlib is unavailable."""
    x0, y0, x1, y1 = box
    font = ImageFont.load_default()
    pad_l, pad_r, pad_t, pad_b = 70, 24, 38, 42
    px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b

    draw.rectangle([x0, y0, x1, y1], fill=(24, 27, 42), outline=(65, 74, 106), width=1)
    draw.text((x0 + 14, y0 + 10), title, fill=(240, 244, 255), font=font)
    draw.line([(px0, py0), (px0, py1), (px1, py1)], fill=(140, 152, 190), width=2)

    xs = [int(r["block_size"]) for r in rows]
    ys = [float(r["mse_mean"]) for r in rows]
    stds = [float(r["mse_std"]) for r in rows]

    def _transform(val: float) -> float:
        if log_scale:
            return math.log10(max(val, 1e-8))
        return val

    t_lows = [_transform(max(y - s, 1e-8)) for y, s in zip(ys, stds)]
    t_highs = [_transform(y + s) for y, s in zip(ys, stds)]
    y_min = min(t_lows) if log_scale else 0.0
    y_max = max(t_highs)
    if y_max <= y_min:
        y_max = y_min + 1e-6

    x_min, x_max = min(xs), max(xs)
    span_x = max(1, x_max - x_min)

    def _to_xy(bx: float, by: float) -> tuple[float, float]:
        sx = px0 + (bx - x_min) / span_x * (px1 - px0)
        sy = py1 - (_transform(by) - y_min) / (y_max - y_min) * (py1 - py0)
        return sx, sy

    # Grid lines and y ticks
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gy = py1 - frac * (py1 - py0)
        val_t = y_min + frac * (y_max - y_min)
        label_val = 10.0**val_t if log_scale else val_t
        draw.line([(px0, gy), (px1, gy)], fill=(45, 50, 74), width=1)
        draw.text((x0 + 8, gy - 6), f"{label_val:.1e}" if log_scale else f"{label_val:.4f}", fill=(175, 185, 215), font=font)

    # Vertical highlights for p=4, 8, 16
    for hp in HIGHLIGHT_BLOCKS:
        if x_min <= hp <= x_max:
            hx, _ = _to_xy(hp, ys[0])
            draw.line([(hx, py0), (hx, py1)], fill=(250, 180, 70), width=1)

    pts = [_to_xy(x, y) for x, y in zip(xs, ys)]
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=(96, 165, 250), width=3)

    for (x, y), (sx, sy) in zip(zip(xs, ys), pts):
        color = (250, 180, 70) if x in HIGHLIGHT_BLOCKS else (96, 230, 255)
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=color)
        draw.text((sx - 6, py1 + 8), str(x), fill=(210, 220, 245), font=font)


def _plot_with_pil_two_panel(
    resolution: int,
    rows: Sequence[dict[str, float]],
    out_path: Path,
) -> Path:
    img = Image.new("RGB", (1320, 520), color=(15, 17, 28))
    draw = ImageDraw.Draw(img)
    _draw_pil_panel(
        draw,
        (20, 20, 650, 500),
        rows,
        f"FLUX.2 VAE MSE ({resolution}x{resolution}) - Linear (+/- std)",
        log_scale=False,
    )
    _draw_pil_panel(
        draw,
        (670, 20, 1300, 500),
        rows,
        f"FLUX.2 VAE MSE ({resolution}x{resolution}) - Log Scale",
        log_scale=True,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def _plot_with_pil_combined(
    results: dict[int, list[dict[str, float]]],
    out_path: Path,
) -> Path:
    res_list = sorted(results.keys())
    width = 20 + len(res_list) * 650
    img = Image.new("RGB", (width, 520), color=(15, 17, 28))
    draw = ImageDraw.Draw(img)
    for idx, res in enumerate(res_list):
        x0 = 20 + idx * 650
        _draw_pil_panel(
            draw,
            (x0, 20, x0 + 630, 500),
            results[res],
            f"FLUX.2 VAE MSE ({res}x{res}) - p=4,8,16 highlighted",
            log_scale=False,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def plot_resolution_mse(
    resolution: int,
    rows: Sequence[dict[str, float]],
    out_path: str | Path,
) -> Path:
    """Save a 2-panel plot (Linear MSE +/- std and Log MSE) for a single resolution."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return _plot_with_pil_two_panel(resolution, rows, target)

    xs = [int(r["block_size"]) for r in rows]
    means = [float(r["mse_mean"]) for r in rows]
    stds = [float(r["mse_std"]) for r in rows]
    lows = [max(m - s, 1e-8) for m, s in zip(means, stds)]
    highs = [m + s for m, s in zip(means, stds)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=140)
    for ax, log_scale in zip(axes, (False, True)):
        ax.plot(xs, means, marker="o", linewidth=2.2, color="#4f46e5", label="Mean MSE")
        ax.fill_between(xs, lows, highs, color="#6366f1", alpha=0.22, label="±1 std")
        for hp in HIGHLIGHT_BLOCKS:
            if min(xs) <= hp <= max(xs):
                ax.axvline(hp, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.85)
                y_pos = max(highs) if not log_scale else max(highs)
                ax.text(hp + 0.12, y_pos * (0.94 if not log_scale else 0.8), f"p={hp}", color="#b45309", fontsize=9)
        if log_scale:
            ax.set_yscale("log")
            ax.set_title(f"FLUX.2 VAE MSE ({resolution}×{resolution}) — Log Scale")
        else:
            ax.set_ylim(bottom=0.0)
            ax.set_title(f"FLUX.2 VAE MSE ({resolution}×{resolution}) — Linear")
        ax.set_xlabel("Pixel Block Size (p)")
        ax.set_ylabel("Reconstruction MSE (RGB in [0, 1])")
        ax.set_xticks(xs)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_combined_mse(
    results: dict[int, list[dict[str, float]]],
    out_path: str | Path,
) -> Path:
    """Save a side-by-side comparison plot across resolutions (e.g., 512 vs 1024)."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return _plot_with_pil_combined(results, target)

    res_list = sorted(results.keys())
    fig, axes = plt.subplots(1, len(res_list), figsize=(6.5 * len(res_list), 5), dpi=140, sharey=True)
    if len(res_list) == 1:
        axes = [axes]

    for ax, res in zip(axes, res_list):
        rows = results[res]
        xs = [int(r["block_size"]) for r in rows]
        means = [float(r["mse_mean"]) for r in rows]
        stds = [float(r["mse_std"]) for r in rows]
        lows = [max(m - s, 0.0) for m, s in zip(means, stds)]
        highs = [m + s for m, s in zip(means, stds)]

        ax.plot(xs, means, marker="o", linewidth=2.2, color="#0ea5e9", label="Mean MSE")
        ax.fill_between(xs, lows, highs, color="#0ea5e9", alpha=0.22, label="±1 std")
        for hp in HIGHLIGHT_BLOCKS:
            if min(xs) <= hp <= max(xs):
                ax.axvline(hp, color="#d97706", linestyle="--", linewidth=1.2, alpha=0.85)
        ax.set_title(f"{res}×{res}")
        ax.set_xlabel("Pixel Block Size (p)")
        ax.set_xticks(xs)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.legend(loc="upper right")

    axes[0].set_ylabel("Reconstruction MSE (RGB in [0, 1])")
    fig.suptitle("FLUX.2 VAE Reconstruction MSE vs Block Size (Gaussian Noise)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def save_results_table(
    results: dict[int, list[dict[str, float]]],
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write vae_mse_results.json and vae_mse_results.csv inside out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    json_path = target_dir / "vae_mse_results.json"
    json_payload = {str(res): rows for res, rows in sorted(results.items())}
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    csv_path = target_dir / "vae_mse_results.csv"
    flat_rows = [row for res in sorted(results) for row in results[res]]
    if flat_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
    return json_path, csv_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark FLUX.2 VAE reconstruction MSE across block sizes p=1..16."
    )
    parser.add_argument("--model-id", type=str, default=FLUX2_KLEIN_BASE_MODEL_ID, help="Hugging Face model ID containing AutoencoderKLFlux2.")
    parser.add_argument("--resolutions", type=int, nargs="+", default=list(DEFAULT_RESOLUTIONS), help="Canvas resolutions (default: 512 1024).")
    parser.add_argument("--min-block", type=int, default=DEFAULT_MIN_BLOCK, help="Smallest block size p (default: 1).")
    parser.add_argument("--max-block", type=int, default=DEFAULT_MAX_BLOCK, help="Largest block size p (default: 16).")
    parser.add_argument("--num-images", type=int, default=DEFAULT_NUM_IMAGES, help="Gaussian images per (resolution, p) (default: 32).")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size at 512px (halved at >=1024px).")
    parser.add_argument("--noise-std", type=float, default=DEFAULT_NOISE_STD, help="Gaussian std around 0.5 in [0, 1] (default: 0.25).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Base random seed (default: 23).")
    parser.add_argument("--out-dir", type=str, default="outputs_flux2_vae_mse", help="Directory to save plots and CSV/JSON.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (cuda, mps, cpu).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_block < 1 or args.max_block < args.min_block:
        raise ValueError(f"Invalid block range [{args.min_block}, {args.max_block}].")

    import torch
    from diffusers import AutoencoderKLFlux2

    from papify.backbones.flux2_klein import resolve_flux2_dtype
    from papify.utils.vram import detect_device

    device_info = detect_device(preferred=args.device)
    vae_dtype = resolve_flux2_dtype(device_info)
    device = torch.device(device_info.device)

    print(
        f"Loading FLUX.2 VAE only from '{args.model_id}' on {device_info.device} ({vae_dtype})...",
        flush=True,
    )
    vae = AutoencoderKLFlux2.from_pretrained(
        args.model_id,
        subfolder="vae",
        torch_dtype=vae_dtype,
        low_cpu_mem_usage=True,
    )
    vae.to(device)
    vae.eval()

    block_sizes = tuple(range(args.min_block, args.max_block + 1))
    results = evaluate_vae_block_sizes(
        vae,
        resolutions=args.resolutions,
        block_sizes=block_sizes,
        num_images=args.num_images,
        batch_size=args.batch_size,
        noise_std=args.noise_std,
        seed=args.seed,
        device=device,
        vae_dtype=vae_dtype,
    )

    out_dir = Path(args.out_dir)
    json_path, csv_path = save_results_table(results, out_dir)
    for res, rows in sorted(results.items()):
        plot_path = plot_resolution_mse(res, rows, out_dir / f"vae_mse_{res}.png")
        print(f"Saved plot: {plot_path}", flush=True)
    combined_path = plot_combined_mse(results, out_dir / "vae_mse_512_vs_1024.png")
    print(f"Saved combined plot: {combined_path}", flush=True)
    print(f"Saved tables: {csv_path}, {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
