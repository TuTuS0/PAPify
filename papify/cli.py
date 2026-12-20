"""Command-line interface for PAPify V1 (Text-to-Pixel-Art only)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from papify.core.config import (
    DEFAULT_MODEL_ID,
    GRID_PRESETS,
    PAPConfig,
    get_model_spec,
    resolve_model_id,
)
from papify.palettes.presets import get_palette_display_name, list_palettes, resolve_palette
from papify.utils.io import export_pixel_art, save_gif, slugify


def build_parser() -> argparse.ArgumentParser:
    """Build the PAPify V1 CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="papify",
        description=(
            "PAPify — Training-free diffusion for grid- and palette-accurate pixel art. "
            "Run with no command to launch the graphical Web UI."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=False)

    # Graphical Web UI (default when no subcommand is given)
    ui = subparsers.add_parser("ui", help="Launch the graphical Web UI (default).")
    ui.add_argument("--share", action="store_true", help="Create a public Gradio share link (Colab).")
    ui.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the Web UI in your browser.",
    )
    ui_vram_group = ui.add_mutually_exclusive_group()
    ui_vram_group.add_argument("--lowvram", dest="low_vram", action="store_true", default=None, help="Force low-VRAM mode.")
    ui_vram_group.add_argument("--no-lowvram", dest="low_vram", action="store_false", help="Disable low-VRAM mode.")
    ui.add_argument("--use-t5", action="store_true", help="Enable T5-XXL encoder by default (higher VRAM).")
    ui.add_argument("--host", type=str, default=os.environ.get("PAPIFY_HOST", "127.0.0.1"), help="Server bind host.")
    ui.add_argument("--port", type=int, default=int(os.environ.get("PAPIFY_PORT", "7860")), help="Server port.")
    ui.add_argument("--device", type=str, default=None, help="Override compute device (cuda, mps, cpu).")
    ui.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="Hugging Face model repository ID or alias (e.g. flux2-klein-base-4b, lumina2, sd35).")
    ui.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (only needed for gated models like SD 3.5 Medium).")

    # Text-to-Pixel-Art generation
    gen = subparsers.add_parser("gen", help="Generate pixel art from a text prompt.")
    gen.add_argument("prompt", type=str, help="Text prompt describing the pixel art.")
    gen.add_argument(
        "--grid",
        type=int,
        default=64,
        help=f"Target square pixel-art grid side (presets: {', '.join(str(k) for k in sorted(GRID_PRESETS))}).",
    )
    gen.add_argument(
        "--pixel-size",
        type=int,
        default=None,
        help="Pixel block width p (defaults to preset: 16 for 32x32, 8 for 48/64/128).",
    )

    color_group = gen.add_mutually_exclusive_group()
    color_group.add_argument(
        "--colors",
        type=int,
        default=None,
        help="Auto palette color count via FP32 k-means (default: preset count or 16).",
    )
    color_group.add_argument(
        "--palette",
        type=str,
        default=None,
        help="Named palette (e.g. pico8, gameboy, sweetie16, endesga32), hex list, or .pal/.gpl path.",
    )
    color_group.add_argument(
        "--unconstrained",
        action="store_true",
        help="Disable color quantization (block RGB average only).",
    )

    gen.add_argument("--negative-prompt", type=str, default="", help="Negative text prompt.")
    gen.add_argument("--seed", type=int, default=23, help="Random seed for reproducibility.")
    gen.add_argument("--random-seed", action="store_true", help="Use a random seed.")
    gen.add_argument("--steps", type=int, default=None, help="Total diffusion steps (defaults to model preset: 28 for FLUX.2 Klein Base 4B, 30 for Lumina 2.0, 50 for SD 3.5).")
    gen.add_argument("--cfg", type=float, default=None, help="Classifier-free guidance scale (defaults to model preset: 4.0 for FLUX.2 Klein Base 4B / Lumina 2.0, 5.0 for SD 3.5).")
    gen.add_argument("--k-skip", type=int, default=None, help="Apply PAP every k steps in Stage 2 (defaults to model preset: 4 for FLUX.2 Klein Base 4B / Lumina 2.0, 5 for SD 3.5).")
    gen.add_argument("--t-start", type=float, default=0.6, help="Stage 2 start sigma in Stage 1 scale (default: 0.6).")
    gen.add_argument("--flow-shift-1", type=float, default=3.0, help="Stage 1 DiscreteFlow shift (default: 3.0).")
    gen.add_argument("--flow-shift-2", type=float, default=None, help="Stage 2 shift (default: 1.5 * pixel_size).")
    gen.add_argument("--upscale", type=int, default=8, help="Nearest-Neighbor HD export scale (default: 8).")
    gen.add_argument("--out-dir", type=str, default="outputs", help="Output directory (default: outputs).")
    gen.add_argument("--name", type=str, default=None, help="Optional output filename stem.")
    gen.add_argument("--save-intermediates", action="store_true", help="Also save x0, x0_pap, and x_end PNGs.")
    gen.add_argument("--gif", action="store_true", help="Save Stage 2 progression GIF.")
    gen.add_argument("--use-t5", action="store_true", help="Enable T5-XXL encoder (higher VRAM).")

    vram_group = gen.add_mutually_exclusive_group()
    vram_group.add_argument("--lowvram", dest="low_vram", action="store_true", default=None, help="Force low-VRAM mode.")
    vram_group.add_argument("--no-lowvram", dest="low_vram", action="store_false", help="Disable low-VRAM mode.")

    gen.add_argument("--device", type=str, default=None, help="Override compute device (cuda, mps, cpu).")
    gen.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="Hugging Face model repository ID or alias (e.g. flux2-klein-base-4b, lumina2, sd35).")
    gen.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (only needed for gated models like SD 3.5 Medium).")

    # Palette listing
    subparsers.add_parser("palettes", help="List built-in pixel art palettes.")

    return parser


def _resolve_cli_palette(args: argparse.Namespace) -> int | list[tuple[int, int, int]] | None:
    if args.unconstrained:
        return None
    if args.palette is not None:
        return resolve_palette(args.palette)
    if args.colors is not None:
        return resolve_palette(args.colors)
    preset = GRID_PRESETS.get(args.grid)
    return preset.default_colors if preset is not None else 16


def _cmd_palettes() -> int:
    for name, count in list_palettes().items():
        label = get_palette_display_name(name)
        print(f"{name:<15} {label:<18} ({count} colors)")
    return 0


def _cmd_gen(args: argparse.Namespace) -> int:
    from papify.core.pipeline import PAPifyPipeline

    resolved_model_id = resolve_model_id(args.model_id)
    spec = get_model_spec(resolved_model_id)
    steps = args.steps if args.steps is not None else (spec.default_steps if spec is not None else 50)
    cfg_scale = args.cfg if args.cfg is not None else (spec.default_cfg_scale if spec is not None else 5.0)
    k_skip = args.k_skip if args.k_skip is not None else (spec.default_k_skip if spec is not None else 5)

    palette_spec = _resolve_cli_palette(args)
    seed_mode = "rand" if args.random_seed else "fixed"
    config = PAPConfig(
        grid_size=args.grid,
        pixel_size=args.pixel_size,
        palette=palette_spec,
        steps=steps,
        cfg_scale=cfg_scale,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        seed_mode=seed_mode,
        t_start=args.t_start,
        k_skip=k_skip,
        flow_shift_1=args.flow_shift_1,
        flow_shift_2=args.flow_shift_2,
        record_gif=args.gif,
        save_intermediates=args.save_intermediates,
    )

    pipeline = PAPifyPipeline.from_pretrained(
        model_id=resolved_model_id,
        device=args.device,
        low_vram=args.low_vram,
        use_t5=args.use_t5,
        hf_token=args.hf_token,
    )
    result = pipeline.generate_one(args.prompt, config=config, progress=True)

    out_dir = Path(args.out_dir)
    stem = args.name if args.name else f"{slugify(args.prompt, max_len=40, default='papify_output')}_s{result.seed}_{config.grid_size}x{config.grid_size}"
    native_path, hd_path = export_pixel_art(result.native_image, out_dir, stem, upscale_factor=args.upscale)
    print(f"Saved native ({result.native_image.size[0]}x{result.native_image.size[1]}): {native_path}")
    print(f"Saved HD (x{args.upscale}): {hd_path}")

    if args.save_intermediates:
        for key, img in (("x0", result.x0), ("x0_pap", result.x0_pap), ("x_end", result.x_end)):
            if img is not None:
                inter_path = out_dir / f"{stem}_{key}.png"
                img.save(inter_path, format="PNG")
                print(f"Saved intermediate ({key}): {inter_path}")

    if args.gif and result.gif_pred:
        gif_path = save_gif(result.gif_pred, out_dir / f"{stem}_progress.gif")
        print(f"Saved progression GIF: {gif_path}")

    return 0


def _load_app_main():
    """Lazily import `app.main`, falling back to loading root `app.py` by path."""
    try:
        import app as app_module

        return app_module.main
    except ImportError:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        if not app_path.is_file():
            raise RuntimeError(f"Could not locate Web UI entrypoint at {app_path}.")
        spec = importlib.util.spec_from_file_location("papify_app", app_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load Web UI module from {app_path}.")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.main


def _cmd_ui(args: argparse.Namespace) -> int:
    app_args: list[str] = []
    if args.command == "ui":
        if args.share:
            app_args.append("--share")
        if args.no_browser:
            app_args.append("--no-browser")
        if args.low_vram is True:
            app_args.append("--lowvram")
        elif args.low_vram is False:
            app_args.append("--no-lowvram")
        if args.use_t5:
            app_args.append("--use-t5")
        if args.host:
            app_args.extend(["--host", str(args.host)])
        if args.port is not None:
            app_args.extend(["--port", str(args.port)])
        if args.device:
            app_args.extend(["--device", str(args.device)])
        if args.model_id:
            app_args.extend(["--model-id", str(args.model_id)])
        if args.hf_token:
            app_args.extend(["--hf-token", str(args.hf_token)])

    app_main = _load_app_main()
    app_main(app_args)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (launches the graphical Web UI when invoked with no command)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None or args.command == "ui":
        return _cmd_ui(args)
    if args.command == "palettes":
        return _cmd_palettes()
    if args.command == "gen":
        return _cmd_gen(args)
    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
