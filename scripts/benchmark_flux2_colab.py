#!/usr/bin/env python3
"""Google Colab (L4) Stage 2 hyperparameter sweep for FLUX.2 Klein Base 4B.

Generates 5 reference images in each grid preset (64x64, 48x48, 128x128) by
running `encode_prompts` and `run_stage1` **exactly once** per (grid, prompt),
then sweeps `run_stage2` across curated `(flow_shift_2, t_start, k_skip)`
combinations while keeping `image_x0`, conditioning, and seed strictly fixed.

Saves per-image native PNGs, nearest-neighbor HD PNGs, `x0_stage1.png`,
`x0_direct_pap.png`, an auto-labeled `contact_sheet.png`, `manifest.json`, and
`summary.csv`, then zips everything and triggers Colab download automatically.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import sys
import time
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

# Allow running directly as `python scripts/benchmark_flux2_colab.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from papify.core.config import FLUX2_KLEIN_BASE_MODEL_ID, GRID_PRESETS, PAPConfig  # noqa: E402
from papify.utils.io import slugify, tensor_to_pil, to_native_pixel_art, upscale_nearest  # noqa: E402

DEFAULT_GRIDS: tuple[int, ...] = (64, 48, 128)
DEFAULT_PROMPTS: tuple[tuple[str, int], ...] = (
    ("a cute red panda wizard holding a glowing wooden staff, pixel art", 23),
    ("a glowing purple cyberpunk city street at night with rain reflections", 42),
    ("cozy isometric medieval tavern interior with warm fireplace and barrels", 77),
    ("tiny armored dungeon knight sprite facing forward on dark stone floor", 101),
    ("retro sci-fi spaceship flying over an alien orange desert canyon", 256),
)


@dataclass(frozen=True)
class SweepPoint:
    """Single Stage 2 hyperparameter configuration."""

    flow_shift_2: float
    t_start: float
    k_skip: int

    def delta_mu(self, flow_shift_1: float = 3.0) -> float:
        """Equivalent exponential shift offset ln(flow_shift_2 / flow_shift_1)."""
        return math.log(float(self.flow_shift_2) / float(flow_shift_1))

    @property
    def tag(self) -> str:
        fs_str = f"{self.flow_shift_2:.1f}".replace(".", "p")
        ts_str = f"{self.t_start:.2f}".replace(".", "p")
        return f"fs2_{fs_str}_ts_{ts_str}_k_{self.k_skip}"

    def label(self, flow_shift_1: float = 3.0) -> str:
        dmu = self.delta_mu(flow_shift_1)
        return f"fs2={self.flow_shift_2:g} (dmu={dmu:+.2f})\nt_start={self.t_start:.2f} | k={self.k_skip}"


DEFAULT_SWEEP_CONFIGS: tuple[SweepPoint, ...] = (
    # Axis 1: flow_shift_2 sweep (fixed t_start=0.60, k_skip=5)
    SweepPoint(flow_shift_2=6.0, t_start=0.60, k_skip=5),
    SweepPoint(flow_shift_2=9.0, t_start=0.60, k_skip=5),
    SweepPoint(flow_shift_2=12.0, t_start=0.60, k_skip=5),
    SweepPoint(flow_shift_2=15.0, t_start=0.60, k_skip=5),
    # Axis 2: t_start sweep
    SweepPoint(flow_shift_2=9.0, t_start=0.50, k_skip=5),
    SweepPoint(flow_shift_2=12.0, t_start=0.50, k_skip=5),
    SweepPoint(flow_shift_2=12.0, t_start=0.55, k_skip=5),
    # Axis 3: k_skip sweep (more frequent PAP projection)
    SweepPoint(flow_shift_2=9.0, t_start=0.60, k_skip=3),
    SweepPoint(flow_shift_2=12.0, t_start=0.60, k_skip=3),
    SweepPoint(flow_shift_2=12.0, t_start=0.60, k_skip=4),
)

FULL_GRID_SWEEP: tuple[SweepPoint, ...] = tuple(
    SweepPoint(flow_shift_2=fs2, t_start=ts, k_skip=k)
    for fs2, ts, k in itertools.product((6.0, 9.0, 12.0, 15.0), (0.50, 0.60), (3, 5))
)


def build_contact_sheet(
    tiles: Sequence[tuple[str, Image.Image]],
    tile_size: int = 256,
    cols: int = 4,
    padding: int = 12,
    header_height: int = 40,
) -> Image.Image:
    """Render a labeled dark-background contact sheet using Nearest-Neighbor scaling."""
    if not tiles:
        raise ValueError("Cannot build a contact sheet with no tiles.")
    cols = max(1, min(cols, len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    cell_w = tile_size
    cell_h = tile_size + header_height
    sheet_w = padding + cols * (cell_w + padding)
    sheet_h = padding + rows * (cell_h + padding)

    canvas = Image.new("RGB", (sheet_w, sheet_h), color=(18, 20, 32))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for idx, (caption, img) in enumerate(tiles):
        row = idx // cols
        col = idx % cols
        x0 = padding + col * (cell_w + padding)
        y0 = padding + row * (cell_h + padding)

        draw.rectangle([x0 - 1, y0 - 1, x0 + cell_w, y0 + cell_h], outline=(60, 68, 96), width=1)
        draw.multiline_text((x0 + 6, y0 + 5), caption, fill=(235, 240, 255), font=font, spacing=2)
        resized = img.convert("RGB").resize((tile_size, tile_size), Image.Resampling.NEAREST)
        canvas.paste(resized, (x0, y0 + header_height))

    return canvas


def _hd_scale_for_grid(grid_size: int, target_size: int = 512) -> int:
    return max(1, target_size // grid_size)


def create_zip_archive(source_dir: Path, zip_path: Path) -> Path:
    """Compress source_dir into zip_path (DEFLATED) and return zip_path."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file() and file_path.resolve() != zip_path.resolve():
                zf.write(file_path, arcname=file_path.relative_to(source_dir).as_posix())
    return zip_path


def maybe_download_colab(zip_path: Path) -> bool:
    """Trigger browser download when running inside Google Colab."""
    try:
        from google.colab import files  # type: ignore[import-not-found]
    except ImportError:
        return False
    files.download(str(zip_path))
    return True


def run_sweep(
    pipeline: Any,
    *,
    grids: Sequence[int] = DEFAULT_GRIDS,
    prompts_and_seeds: Sequence[tuple[str, int]] = DEFAULT_PROMPTS,
    sweep_points: Sequence[SweepPoint] = DEFAULT_SWEEP_CONFIGS,
    out_dir: str | Path = "outputs_flux2_sweep",
    zip_path: str | Path = "papify_flux2_sweep_output.zip",
    steps: int = 50,
    cfg_scale: float = 4.0,
    flow_shift_1: float = 3.0,
    negative_prompt: str = "",
    hd_target_size: int = 512,
    tile_size: int = 256,
    cols: int = 4,
    model_id: str = FLUX2_KLEIN_BASE_MODEL_ID,
) -> Path:
    """Execute Stage 1 once per (grid, prompt) and sweep Stage 2 across sweep_points."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    archive_path = Path(zip_path)

    manifest: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    total_stage1 = len(grids) * len(prompts_and_seeds)
    total_stage2 = total_stage1 * len(sweep_points)
    print(
        f"Starting FLUX.2 sweep: {len(grids)} grids x {len(prompts_and_seeds)} prompts = "
        f"{total_stage1} Stage 1 runs, {total_stage2} Stage 2 runs ({len(sweep_points)} configs/image).",
        flush=True,
    )

    s1_done = 0
    s2_done = 0

    for grid_size in grids:
        if grid_size not in GRID_PRESETS:
            raise ValueError(f"Unsupported grid size {grid_size}. Choose from {sorted(GRID_PRESETS)}.")
        preset = GRID_PRESETS[grid_size]
        hd_scale = _hd_scale_for_grid(grid_size, target_size=hd_target_size)
        grid_dir = out_path / f"{grid_size}x{grid_size}"
        grid_dir.mkdir(parents=True, exist_ok=True)

        for p_idx, (prompt, seed) in enumerate(prompts_and_seeds):
            slug = slugify(prompt, max_len=28, default=f"prompt_{p_idx}")
            img_dir = grid_dir / f"{p_idx:02d}_{slug}_s{seed}"
            native_dir = img_dir / "native"
            hd_dir = img_dir / "hd"
            native_dir.mkdir(parents=True, exist_ok=True)
            hd_dir.mkdir(parents=True, exist_ok=True)

            stage1_cfg = PAPConfig.from_grid_preset(
                grid_size,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                negative_prompt=negative_prompt,
                flow_shift_1=flow_shift_1,
            )

            print(
                f"\n[Stage 1 {s1_done + 1}/{total_stage1}] {grid_size}x{grid_size} | seed={seed} | {prompt[:60]}",
                flush=True,
            )
            t_s1 = time.perf_counter()
            cond = pipeline.backbone.encode_prompts([prompt], negative_prompt=negative_prompt)
            image_x0 = pipeline.run_stage1(
                prompts=[prompt],
                config=stage1_cfg,
                seeds=[seed],
                cond=cond,
                progress=False,
            )  # (1, 3, H, W)
            image_x0_cpu = image_x0.detach().cpu()  # (1, 3, H, W)
            s1_elapsed = time.perf_counter() - t_s1
            s1_done += 1

            x0_pil = tensor_to_pil(image_x0_cpu)
            x0_pil.save(img_dir / "x0_stage1.png", format="PNG")
            print(f"  Stage 1 saved in {s1_elapsed:.1f}s -> {img_dir / 'x0_stage1.png'}", flush=True)

            tiles: list[tuple[str, Image.Image]] = [
                (f"Stage 1 Raw (x0)\n{grid_size}x{grid_size} | seed={seed}", x0_pil),
            ]
            saved_x0_pap = False

            for pt in sweep_points:
                stage2_cfg = PAPConfig.from_grid_preset(
                    grid_size,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    seed=seed,
                    negative_prompt=negative_prompt,
                    flow_shift_1=flow_shift_1,
                    flow_shift_2=pt.flow_shift_2,
                    t_start=pt.t_start,
                    k_skip=pt.k_skip,
                )

                t_s2 = time.perf_counter()
                stage2 = pipeline.run_stage2(
                    image_x0=image_x0_cpu,
                    prompts=[prompt],
                    config=stage2_cfg,
                    seeds=[seed],
                    cond=cond,
                    progress=False,
                )
                s2_elapsed = time.perf_counter() - t_s2
                s2_done += 1

                if not saved_x0_pap:
                    x0_pap_pil = tensor_to_pil(stage2["image_x0_pap"])
                    x0_pap_pil.save(img_dir / "x0_direct_pap.png", format="PNG")
                    tiles.append((f"Direct PAP (x0_pap)\n{preset.default_colors} colors", x0_pap_pil))
                    saved_x0_pap = True

                final_pil = tensor_to_pil(stage2["image_x_end_pap"])
                native_pil = to_native_pixel_art(final_pil, pixel_size=preset.pixel_size)
                hd_pil = upscale_nearest(native_pil, scale=hd_scale)

                native_file = native_dir / f"{pt.tag}.png"
                hd_file = hd_dir / f"{pt.tag}.png"
                native_pil.save(native_file, format="PNG")
                hd_pil.save(hd_file, format="PNG")

                tiles.append((pt.label(flow_shift_1), native_pil))
                manifest.append(
                    {
                        "grid_size": grid_size,
                        "canvas_size": preset.canvas_size,
                        "pixel_size": preset.pixel_size,
                        "prompt_index": p_idx,
                        "prompt": prompt,
                        "seed": seed,
                        "colors": preset.default_colors,
                        "steps": steps,
                        "cfg_scale": cfg_scale,
                        "flow_shift_1": flow_shift_1,
                        "flow_shift_2": pt.flow_shift_2,
                        "delta_mu": round(pt.delta_mu(flow_shift_1), 4),
                        "t_start": pt.t_start,
                        "k_skip": pt.k_skip,
                        "tag": pt.tag,
                        "stage1_s": round(s1_elapsed, 2),
                        "stage2_s": round(s2_elapsed, 2),
                        "native_path": native_file.relative_to(out_path).as_posix(),
                        "hd_path": hd_file.relative_to(out_path).as_posix(),
                    }
                )
                print(
                    f"  [Stage 2 {s2_done}/{total_stage2}] {pt.tag} "
                    f"(dmu={pt.delta_mu(flow_shift_1):+.2f}) in {s2_elapsed:.1f}s",
                    flush=True,
                )

            contact = build_contact_sheet(tiles, tile_size=tile_size, cols=cols)
            contact.save(img_dir / "contact_sheet.png", format="PNG")

    metadata = {
        "model_id": model_id,
        "grids": list(grids),
        "num_prompts": len(prompts_and_seeds),
        "num_sweep_configs": len(sweep_points),
        "total_stage1_runs": s1_done,
        "total_stage2_runs": s2_done,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "runs": manifest,
    }
    (out_path / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    csv_path = out_path / "summary.csv"
    if manifest:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(manifest[0].keys()))
            writer.writeheader()
            writer.writerows(manifest)

    create_zip_archive(out_path, archive_path)
    total_s = metadata["total_elapsed_s"]
    print(f"\nDone in {total_s:.1f}s! Archive written to: {archive_path.resolve()}", flush=True)
    return archive_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FLUX.2 Klein Base 4B Stage 2 sweep (fixed Stage 1 x0) and zip outputs."
    )
    parser.add_argument("--model-id", type=str, default=FLUX2_KLEIN_BASE_MODEL_ID, help="Hugging Face model ID or alias.")
    parser.add_argument("--grids", type=int, nargs="+", default=list(DEFAULT_GRIDS), help="Grid presets (default: 64 48 128).")
    parser.add_argument("--num-images", type=int, default=5, help="Number of prompts per grid (max 5 built-in, default: 5).")
    parser.add_argument("--steps", type=int, default=50, help="Total diffusion steps (default: 50).")
    parser.add_argument("--cfg", type=float, default=4.0, help="CFG scale (default: 4.0).")
    parser.add_argument("--flow-shift-1", type=float, default=3.0, help="Stage 1 SD-reference flow shift (default: 3.0).")
    parser.add_argument("--negative-prompt", type=str, default="", help="Shared negative prompt.")
    parser.add_argument("--full-grid", action="store_true", help="Run full Cartesian sweep (16 configs/image instead of 10).")
    parser.add_argument("--out-dir", type=str, default="outputs_flux2_sweep", help="Output folder before zipping.")
    parser.add_argument("--zip-path", type=str, default="papify_flux2_sweep_output.zip", help="Output ZIP file path.")
    parser.add_argument("--lowvram", action="store_true", help="Force low-VRAM offloading (not needed on L4 24GB).")
    parser.add_argument("--no-download", action="store_true", help="Do not trigger google.colab.files.download.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (cuda, mps, cpu).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    args = parse_args(argv)

    num_images = max(1, min(int(args.num_images), len(DEFAULT_PROMPTS)))
    prompts_and_seeds = DEFAULT_PROMPTS[:num_images]
    sweep_points = FULL_GRID_SWEEP if args.full_grid else DEFAULT_SWEEP_CONFIGS

    from papify.core.pipeline import PAPifyPipeline

    print(f"Loading pipeline '{args.model_id}' (low_vram={args.lowvram})...", flush=True)
    pipeline = PAPifyPipeline.from_pretrained(
        model_id=args.model_id,
        device=args.device,
        low_vram=args.lowvram,
    )

    zip_path = run_sweep(
        pipeline,
        grids=args.grids,
        prompts_and_seeds=prompts_and_seeds,
        sweep_points=sweep_points,
        out_dir=args.out_dir,
        zip_path=args.zip_path,
        steps=args.steps,
        cfg_scale=args.cfg,
        flow_shift_1=args.flow_shift_1,
        negative_prompt=args.negative_prompt,
        model_id=args.model_id,
    )

    if not args.no_download:
        downloaded = maybe_download_colab(zip_path)
        if downloaded:
            print("Triggered Colab browser download.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
