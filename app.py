"""PAPify V1 Web UI (Gradio 5+) — Text-to-Pixel-Art only (3 tabs).

Tabs:
1. Text-to-Pixel-Art
2. Batch Prompts
3. Comparateur

Supports conditional Hugging Face Spaces ZeroGPU (`@spaces.GPU`) when running
inside a Space (`SPACE_ID` env var set).
"""

from __future__ import annotations

import argparse
import html
import inspect
import os
import re
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from papify.core.config import (
    DEFAULT_MODEL_ID,
    FLUX2_KLEIN_BASE_MODEL_ID,
    GRID_PRESETS,
    LUMINA2_MODEL_ID,
    SD35_MODEL_ID,
    PAPConfig,
    get_model_display_name,
    get_model_spec,
    model_requires_hf_token,
    resolve_model_id,
)
from papify.palettes.presets import (
    RGBColor,
    get_palette,
    get_palette_display_name,
    list_palettes,
    load_palette_file,
    parse_hex_palette,
    render_palette_swatch,
)
from papify.utils.cache import PipelineCache, release_all_caches
from papify.utils.io import export_batch_zip, export_pixel_art, save_gif, slugify, upscale_nearest

MODEL_LABEL_FLUX2_KLEIN = "FLUX.2 Klein Base 4B (No HF Token • Multi-Step)"
MODEL_LABEL_LUMINA2 = "Lumina-Image 2.0 (No HF Token • Lightweight 2.6B)"
MODEL_LABEL_SD35 = "SD 3.5 Medium (Paper Default • HF Token)"
MODEL_LABEL_TO_ID: dict[str, str] = {
    MODEL_LABEL_FLUX2_KLEIN: FLUX2_KLEIN_BASE_MODEL_ID,
    MODEL_LABEL_LUMINA2: LUMINA2_MODEL_ID,
    MODEL_LABEL_SD35: SD35_MODEL_ID,
}
MODEL_ID_TO_LABEL: dict[str, str] = {
    model_id: label for label, model_id in MODEL_LABEL_TO_ID.items()
}
MODEL_CHOICES: list[str] = list(MODEL_LABEL_TO_ID.keys())

GRID_CHOICES: list[str] = ["32×32", "48×48", "64×64", "128×128"]
UPSCALE_CHOICES: list[str] = ["×4", "×8", "×16"]
COLOR_MODE_AUTO = "Auto (N colors)"
COLOR_MODE_FIXED = "Fixed Palette"
COLOR_MODE_UNCONSTRAINED = "Unconstrained"
COLOR_MODES: list[str] = [COLOR_MODE_AUTO, COLOR_MODE_FIXED, COLOR_MODE_UNCONSTRAINED]
CUSTOM_PALETTE_LABEL = "Custom (Hex / .pal / .gpl)"

COMPARE_RAW_VS_FINAL = "Stage 1 Raw (x0) vs PAPify Final"
COMPARE_PAP_VS_FINAL = "Direct PAP (x0_pap) vs PAPify Final"
COMPARE_RAW_VS_PAP = "Stage 1 Raw (x0) vs Direct PAP (x0_pap)"
COMPARE_MODES: list[str] = [COMPARE_RAW_VS_FINAL, COMPARE_PAP_VS_FINAL, COMPARE_RAW_VS_PAP]

PALETTE_DISPLAY_TO_KEY: dict[str, str] = {
    get_palette_display_name(name): name for name in list_palettes()
}
PALETTE_CHOICES: list[str] = [*PALETTE_DISPLAY_TO_KEY.keys(), CUSTOM_PALETTE_LABEL]

EXAMPLE_PROMPTS: list[list[Any]] = [
    ["a glowing purple cyberpunk city at night, rain reflections", "64×64", COLOR_MODE_AUTO, 16, "PICO-8"],
    ["a cute red panda wizard holding a wooden staff", "64×64", COLOR_MODE_FIXED, 16, "Sweetie-16"],
    ["cozy isometric medieval tavern interior with fireplace", "64×64", COLOR_MODE_AUTO, 16, "Endesga 32"],
    ["tiny armored dungeon knight sprite on dark stone floor", "32×32", COLOR_MODE_FIXED, 4, "GameBoy 4"],
    ["retro sci-fi spaceship flying over an alien desert", "48×48", COLOR_MODE_FIXED, 16, "DawnBringer 16"],
]

CUSTOM_CSS = """
.papify-header {
    padding: 1.1rem 1.4rem;
    border-radius: 14px;
    background: linear-gradient(135deg, #1b1f3a 0%, #2d2659 55%, #163a5f 100%);
    color: #f4f6ff;
    margin-bottom: 0.75rem;
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.papify-header h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: 0.02em;
}
.papify-header p {
    margin: 0;
    font-size: 0.95rem;
    opacity: 0.9;
}
.papify-badge {
    display: inline-block;
    margin-left: 0.5rem;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    background: rgba(115, 239, 247, 0.18);
    color: #73eff7;
    border: 1px solid rgba(115, 239, 247, 0.4);
    vertical-align: middle;
}
.pixel-art-preview img,
.pixel-art-preview canvas {
    image-rendering: pixelated !important;
    image-rendering: crisp-edges !important;
}
.hf-setup-banner {
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.75rem;
    border-radius: 12px;
    border: 1px solid rgba(245, 158, 11, 0.45);
    background: rgba(245, 158, 11, 0.08);
}
.model-selector-card {
    padding: 0.55rem 0.95rem 0.65rem 0.95rem;
    margin-bottom: 0.75rem;
    border-radius: 12px;
    border: 1px solid rgba(99, 102, 241, 0.3);
    background: rgba(25, 30, 56, 0.55);
}
.model-picker-view {
    max-width: 760px;
    margin: 1.5rem auto 1rem auto;
    padding: 1.4rem 1.6rem;
    border-radius: 14px;
    border: 1px solid rgba(99, 102, 241, 0.38);
    background: rgba(25, 30, 56, 0.72);
}
.active-model-bar {
    align-items: center;
    padding: 0.45rem 0.9rem;
    margin-bottom: 0.65rem;
    border-radius: 10px;
    border: 1px solid rgba(99, 102, 241, 0.3);
    background: rgba(25, 30, 56, 0.6);
}
.model-status-card {
    padding: 0.75rem 1.05rem;
    margin-bottom: 0.75rem;
    border-radius: 12px;
    border: 1px solid rgba(99, 102, 241, 0.35);
    background: rgba(25, 30, 56, 0.85);
    color: #f4f6ff;
    font-size: 0.92rem;
}
.model-status-card.ready {
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.12);
    color: #d1fae5;
    padding: 0.5rem 0.95rem;
}
.model-status-card.waiting {
    border-color: rgba(245, 158, 11, 0.4);
    background: rgba(245, 158, 11, 0.08);
}
.model-status-card.error {
    border-color: rgba(239, 68, 68, 0.5);
    background: rgba(239, 68, 68, 0.12);
    color: #fee2e2;
}
.model-status-title {
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.model-status-sub {
    font-size: 0.82rem;
    opacity: 0.85;
}
.model-progress-track {
    width: 100%;
    height: 7px;
    margin-top: 0.55rem;
    border-radius: 999px;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.12);
}
.model-progress-bar {
    width: 38%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #6366f1 0%, #22d3ee 100%);
    animation: papify-loading-slide 1.35s ease-in-out infinite;
}
@keyframes papify-loading-slide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(300%); }
}
"""


def resolve_ui_model_id(choice: str, fallback_model_id: str = DEFAULT_MODEL_ID) -> str:
    """Resolve a UI model radio label or alias into a canonical Hugging Face model ID."""
    cleaned = (choice or "").strip()
    if not cleaned:
        return resolve_model_id(fallback_model_id)
    if cleaned in MODEL_LABEL_TO_ID:
        return MODEL_LABEL_TO_ID[cleaned]
    return resolve_model_id(cleaned)


def model_label_for_id(model_id: str) -> str:
    """Return the UI radio label matching a model ID or alias."""
    resolved = resolve_model_id(model_id)
    return MODEL_ID_TO_LABEL.get(resolved, resolved)


def model_defaults_for_choice(choice: str) -> tuple[int, float, int, bool]:
    """Return (steps, cfg_scale, k_skip, supports_t5) defaults for a UI model choice."""
    spec = get_model_spec(resolve_ui_model_id(choice))
    if spec is None:
        return 50, 5.0, 5, True
    return spec.default_steps, spec.default_cfg_scale, spec.default_k_skip, spec.supports_t5


def model_schedule_defaults_for_choice(choice: str, grid_label: str = "64×64") -> tuple[float, float, float]:
    """Return (t_start, flow_shift_1, flow_shift_2) defaults for a UI model choice and grid preset."""
    spec = get_model_spec(resolve_ui_model_id(choice))
    t_start = spec.default_t_start if spec is not None else 0.6
    flow_shift_1 = spec.default_flow_shift_1 if spec is not None else 3.0
    preset = GRID_PRESETS[parse_grid_choice(grid_label)]
    return float(t_start), float(flow_shift_1), float(preset.flow_shift_2)


def should_show_hf_banner(model_id: str, token: str | None) -> bool:
    """Return True only when the selected model is gated and no HF token is available."""
    return model_requires_hf_token(model_id) and (token is None)


def plan_model_selection(
    picked_choice: str,
    active_model_id: str | None,
    fallback_model_id: str = DEFAULT_MODEL_ID,
) -> tuple[str, bool]:
    """Resolve picked choice and return (model_id, changed) relative to the active model."""
    picked_id = resolve_ui_model_id(picked_choice, fallback_model_id=fallback_model_id)
    if active_model_id is None:
        return picked_id, True
    return picked_id, resolve_model_id(active_model_id) != picked_id


def format_active_model_md(model_id: str) -> str:
    """Format the compact active-model indicator shown inside the workspace bar."""
    resolved = resolve_model_id(model_id)
    display_name = get_model_display_name(resolved)
    return f"**Active Model:** `{display_name}` (`{resolved}`)"


def render_model_status_html(
    status: str,
    message: str,
    elapsed_s: float | None = None,
    model_name: str | None = None,
) -> str:
    """Render an HTML status card + animated progress bar for model loading state."""
    safe_msg = html.escape(message or "")
    safe_name = html.escape(model_name or "Model")
    if status == "loading":
        elapsed_label = f" ({int(elapsed_s)}s)" if elapsed_s is not None else ""
        return (
            f'<div class="model-status-card loading">'
            f'<div class="model-status-title">&#x23F3; Loading {safe_name}...{elapsed_label}</div>'
            f'<div class="model-status-sub">{safe_msg} — Generation buttons are disabled until loading finishes.</div>'
            f'<div class="model-progress-track"><div class="model-progress-bar"></div></div>'
            f'</div>'
        )
    if status == "waiting_token":
        return (
            f'<div class="model-status-card waiting">'
            f'<div class="model-status-title">&#x1F512; Waiting for Hugging Face token</div>'
            f'<div class="model-status-sub">{safe_msg} Generation unlocks automatically once the model finishes loading.</div>'
            f'</div>'
        )
    if status == "ready":
        return (
            f'<div class="model-status-card ready">'
            f'&#x2705; <strong>Model ready</strong> &#x2014; {safe_name} is loaded and ready to generate.'
            f'</div>'
        )
    if status == "error":
        return (
            f'<div class="model-status-card error">'
            f'<div class="model-status-title">&#x26A0;&#xFE0F; Could not preload {safe_name}</div>'
            f'<div class="model-status-sub">{safe_msg} Check your Hugging Face license/token and try generating again.</div>'
            f'</div>'
        )
    return ""


def detect_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve an available Hugging Face token from arg, env, or local hub cache."""
    if explicit_token and explicit_token.strip():
        return explicit_token.strip()
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_name)
        if value and value.strip():
            return value.strip()
    try:
        from huggingface_hub import get_token

        cached = get_token()
    except Exception:
        return None
    if cached and cached.strip():
        return cached.strip()
    return None


def save_hf_token(raw_token: str) -> tuple[bool, str]:
    """Validate and persist a Hugging Face token locally without echoing it."""
    cleaned = raw_token.strip() if isinstance(raw_token, str) else ""
    if not cleaned:
        return False, "Please paste your Hugging Face token (`hf_...`)."
    try:
        from huggingface_hub import login

        login(token=cleaned, add_to_git_credential=False)
    except Exception as exc:
        return (
            False,
            f"Could not verify/save token: {type(exc).__name__}. Check that the token is valid and try again.",
        )
    os.environ["HF_TOKEN"] = cleaned
    return True, "Connected! Token saved locally — you won't need to enter it again."


def should_open_browser(share: bool, no_browser: bool, host: str) -> bool:
    """Return True when launching locally and opening a browser tab makes sense."""
    if no_browser or share:
        return False
    if os.environ.get("SPACE_ID") or os.environ.get("COLAB_RELEASE_TAG"):
        return False
    if host == "0.0.0.0":
        return False
    if Path("/.dockerenv").exists():
        return False
    return True


def estimate_single_gpu_duration(grid_label: str, steps: int = 50) -> int:
    """Estimate ZeroGPU duration (seconds) for a single generation based on grid and step count."""
    try:
        grid_size = parse_grid_choice(grid_label)
    except ValueError:
        grid_size = 64
    base = 90 if grid_size >= 128 else 45
    step_count = max(1, int(steps))
    if step_count > 50:
        base = int(round(base * (step_count / 50.0)))
    return max(30, min(180, base))


def estimate_batch_gpu_duration(raw_prompts: str, grid_label: str) -> int:
    """Estimate ZeroGPU duration (seconds) for a batch prompt run."""
    count = len([line for line in (raw_prompts or "").splitlines() if line.strip()])
    count = max(1, count)
    per_item = estimate_single_gpu_duration(grid_label, steps=50)
    return max(45, min(300, count * per_item))


def _single_gpu_duration(*args: Any, **kwargs: Any) -> int:
    grid_label = str(kwargs.get("grid_label", args[3] if len(args) > 3 else "64×64"))
    steps_raw = kwargs.get("steps", args[14] if len(args) > 14 else 50)
    try:
        steps = int(steps_raw)
    except (TypeError, ValueError):
        steps = 50
    return estimate_single_gpu_duration(grid_label, steps=steps)


def _batch_gpu_duration(*args: Any, **kwargs: Any) -> int:
    raw_prompts = str(kwargs.get("raw_prompts", args[1] if len(args) > 1 else ""))
    grid_label = str(kwargs.get("grid_label", args[3] if len(args) > 3 else "64×64"))
    return estimate_batch_gpu_duration(raw_prompts, grid_label)


def _compare_gpu_duration(*args: Any, **kwargs: Any) -> int:
    grid_label = str(kwargs.get("grid_label", args[2] if len(args) > 2 else "64×64"))
    return estimate_single_gpu_duration(grid_label, steps=50)


def zero_gpu(duration: int | Callable[..., int] = 120) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Conditionally wrap a function with Hugging Face Spaces @spaces.GPU."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        if not os.environ.get("SPACE_ID"):
            return fn
        try:
            import spaces  # type: ignore[import-not-found]
        except ImportError:
            return fn
        gpu_decorator = getattr(spaces, "GPU", None)
        if gpu_decorator is None:
            return fn
        return gpu_decorator(duration=duration)(fn)

    return decorator


def parse_grid_choice(label: str) -> int:
    """Parse a UI grid label like '64×64' or '64x64' into its integer side length."""
    cleaned = label.strip().lower().replace("×", "x")
    part = cleaned.split("x", 1)[0].strip()
    if not part.isdigit():
        raise ValueError(f"Invalid grid choice: {label!r}.")
    size = int(part)
    if size not in GRID_PRESETS:
        raise ValueError(f"Unsupported grid preset: {size}. Expected one of {sorted(GRID_PRESETS)}.")
    return size


def preset_defaults_for_grid(label: str) -> tuple[int, int, float]:
    """Return (pixel_size, default_colors, flow_shift_2) for a grid preset label."""
    preset = GRID_PRESETS[parse_grid_choice(label)]
    return preset.pixel_size, preset.default_colors, preset.flow_shift_2


def parse_upscale_choice(label: str) -> int:
    """Parse an upscale choice label ('×4', '×8', '×16', or '8') into an integer scale."""
    digits = re.sub(r"[^0-9]", "", str(label))
    if not digits:
        raise ValueError(f"Invalid upscale choice: {label!r}.")
    scale = int(digits)
    if scale < 1:
        raise ValueError(f"Upscale factor must be >= 1, got {scale}.")
    return scale


def resolve_ui_palette(
    color_mode: str,
    num_colors: int,
    palette_choice: str,
    custom_hex: str = "",
    palette_file: str | Path | None = None,
) -> int | list[RGBColor] | None:
    """Convert UI palette controls into a validated PAPConfig palette specification."""
    if color_mode == COLOR_MODE_UNCONSTRAINED:
        return None
    if color_mode == COLOR_MODE_AUTO:
        count = int(num_colors)
        if count < 2:
            raise ValueError(f"Color count must be >= 2, got {count}.")
        return count
    if color_mode == COLOR_MODE_FIXED:
        if palette_file is not None and str(palette_file).strip():
            return load_palette_file(palette_file)
        if palette_choice == CUSTOM_PALETTE_LABEL:
            if not custom_hex.strip():
                raise ValueError("Provide hex colors (e.g. #1a1c2c, #f4f4f4) or upload a .pal/.gpl file.")
            return parse_hex_palette(custom_hex)
        key = PALETTE_DISPLAY_TO_KEY.get(palette_choice, palette_choice)
        return get_palette(key)
    raise ValueError(f"Unknown color mode: {color_mode!r}.")


def build_ui_config(
    grid_label: str,
    color_mode: str,
    num_colors: int,
    palette_choice: str,
    custom_hex: str = "",
    palette_file: str | Path | None = None,
    negative_prompt: str = "",
    seed: int = 23,
    random_seed: bool = False,
    seed_mode: str | None = None,
    pixel_size: int | None = None,
    k_skip: int = 5,
    steps: int = 50,
    t_start: float = 0.6,
    flow_shift_1: float = 3.0,
    flow_shift_2: float | None = None,
    cfg_scale: float = 5.0,
    record_gif: bool = False,
    save_intermediates: bool = True,
) -> PAPConfig:
    """Build a validated PAPConfig from Web UI control values."""
    grid_size = parse_grid_choice(grid_label)
    palette = resolve_ui_palette(
        color_mode=color_mode,
        num_colors=num_colors,
        palette_choice=palette_choice,
        custom_hex=custom_hex,
        palette_file=palette_file,
    )
    resolved_seed_mode = seed_mode if seed_mode is not None else ("rand" if random_seed else "fixed")
    return PAPConfig(
        grid_size=grid_size,
        pixel_size=int(pixel_size) if pixel_size is not None else None,
        palette=palette,
        steps=int(steps),
        cfg_scale=float(cfg_scale),
        negative_prompt=negative_prompt.strip(),
        seed=int(seed),
        seed_mode=resolved_seed_mode,
        t_start=float(t_start),
        k_skip=int(k_skip),
        flow_shift_1=float(flow_shift_1),
        flow_shift_2=float(flow_shift_2) if flow_shift_2 is not None else None,
        record_gif=bool(record_gif),
        save_intermediates=bool(save_intermediates),
    )


def parse_batch_prompts(raw_text: str) -> list[str]:
    """Parse newline-separated prompts, dropping blank lines."""
    prompts = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not prompts:
        raise ValueError("Enter at least one prompt (one per line).")
    return prompts


def select_comparison_pair(
    state: dict[str, Any] | None,
    mode: str,
) -> tuple[Image.Image | None, Image.Image | None]:
    """Select (before_image, after_image) for the Comparateur tab slider."""
    if not state:
        return None, None
    x0 = state.get("x0")
    x0_pap = state.get("x0_pap")
    final = state.get("final")
    if mode == COMPARE_RAW_VS_FINAL:
        return x0, final
    if mode == COMPARE_PAP_VS_FINAL:
        return x0_pap, final
    if mode == COMPARE_RAW_VS_PAP:
        return x0, x0_pap
    raise ValueError(f"Unknown comparison mode: {mode!r}.")


def preview_palette_swatch(
    color_mode: str,
    palette_choice: str,
    custom_hex: str,
    palette_file: str | None,
) -> Image.Image | None:
    """Render a swatch preview for Fixed Palette mode, or None otherwise."""
    if color_mode != COLOR_MODE_FIXED:
        return None
    try:
        resolved = resolve_ui_palette(
            color_mode=color_mode,
            num_colors=16,
            palette_choice=palette_choice,
            custom_hex=custom_hex,
            palette_file=palette_file,
        )
    except Exception:
        return None
    if isinstance(resolved, list) and resolved:
        return render_palette_swatch(resolved, width=320, height=40)
    return None


def parse_app_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI launch flags for the PAPify Gradio Web UI."""
    parser = argparse.ArgumentParser(
        prog="papify-ui",
        description="Launch the PAPify V1 Gradio Web UI (Text-to-Pixel-Art).",
    )
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (Colab).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the Web UI in your browser.",
    )
    parser.add_argument(
        "--no-inline",
        action="store_true",
        help="Do not embed the Web UI inline in notebooks (Colab).",
    )
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Disable automatic background model preloading at startup.",
    )
    vram_group = parser.add_mutually_exclusive_group()
    vram_group.add_argument("--lowvram", dest="low_vram", action="store_true", default=None, help="Force low-VRAM mode.")
    vram_group.add_argument("--no-lowvram", dest="low_vram", action="store_false", help="Disable low-VRAM mode.")
    parser.add_argument("--use-t5", action="store_true", help="Enable T5-XXL encoder by default (higher VRAM).")
    default_host = "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"
    parser.add_argument("--host", type=str, default=os.environ.get("PAPIFY_HOST", default_host), help="Server bind host.")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PAPIFY_PORT", "7860")), help="Server port.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (cuda, mps, cpu).")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="Hugging Face model repository ID or alias.")
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (only needed for gated models like SD 3.5 Medium).")
    return parser.parse_args(argv)


def _format_metadata(
    prompt: str,
    seed: int,
    grid_size: tuple[int, int],
    pixel_size: int,
    palette: list[RGBColor] | None,
    upscale_factor: int,
    elapsed_s: float,
    model_name: str | None = None,
) -> str:
    pal_label = f"{len(palette)} colors" if palette else "Unconstrained RGB"
    canvas_w = grid_size[0] * pixel_size
    canvas_h = grid_size[1] * pixel_size
    model_part = f"**Model:** `{model_name}` | " if model_name else ""
    return (
        f"{model_part}**Seed:** `{seed}` | **Native:** `{grid_size[0]}×{grid_size[1]} px` | "
        f"**Canvas:** `{canvas_w}×{canvas_h}` (`p={pixel_size}`) | "
        f"**HD Export:** `×{upscale_factor}` | **Palette:** `{pal_label}` | "
        f"**Time:** `{elapsed_s:.1f}s`\n\n"
        f"*Prompt:* {prompt.strip()}"
    )


def build_app(
    model_id: str = DEFAULT_MODEL_ID,
    default_low_vram: bool = False,
    default_use_t5: bool = False,
    device: str | None = None,
    hf_token: str | None = None,
    auto_preload: bool = False,
) -> Any:
    """Build and return the Gradio 5+ Blocks application (3 V1 tabs only)."""
    import gradio as gr

    initial_model_id = resolve_model_id(model_id)
    initial_model_label = model_label_for_id(initial_model_id)
    model_choices = list(MODEL_CHOICES)
    if initial_model_label not in model_choices:
        model_choices.insert(0, initial_model_label)
    initial_steps, initial_cfg, initial_k_skip, initial_supports_t5 = model_defaults_for_choice(
        initial_model_label
    )
    initial_t_start, initial_flow_shift_1, initial_flow_shift_2 = model_schedule_defaults_for_choice(
        initial_model_label,
        "64×64",
    )

    is_space = bool(os.environ.get("SPACE_ID"))
    preload_enabled = bool(auto_preload) and not is_space
    if preload_enabled:
        release_all_caches()
    cache = PipelineCache()
    export_root = Path(tempfile.mkdtemp(prefix="papify_ui_"))
    has_image_slider = hasattr(gr, "ImageSlider")
    initial_token = detect_hf_token(hf_token)

    if is_space and os.environ.get("PAPIFY_ZEROGPU_SKIP_PRELOAD") != "1":
        cache.get(
            model_id=initial_model_id,
            use_t5=False,
            low_vram=False,
            device=device,
            hf_token=initial_token,
        )

    def _status_outputs() -> tuple[Any, Any, Any, Any, Any]:
        snap = cache.get_status()
        status_str = str(snap["status"])
        model_name = str(snap.get("model_name") or "") or get_model_display_name(initial_model_id)
        html_str = render_model_status_html(
            status_str,
            str(snap["message"]),
            snap["elapsed_s"],
            model_name=model_name,
        )
        can_generate = (not preload_enabled) or (status_str in {"ready", "error", "idle"})
        keep_polling = preload_enabled and (status_str == "loading")
        return (
            gr.update(value=html_str, visible=bool(html_str)),
            gr.update(interactive=can_generate),
            gr.update(interactive=can_generate),
            gr.update(interactive=can_generate),
            gr.Timer(active=keep_polling),
        )

    def _on_confirm_model(
        picked_choice: str,
        active_model_id: str | None,
        use_t5: bool,
        low_vram: bool,
        grid_label: str = "64×64",
    ) -> tuple[Any, ...]:
        picked_id, changed = plan_model_selection(
            picked_choice,
            active_model_id,
            fallback_model_id=initial_model_id,
        )
        if not changed:
            status_html_u, btn1_u, btn2_u, btn3_u, timer_u = _status_outputs()
            return (
                active_model_id,
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                status_html_u,
                btn1_u,
                btn2_u,
                btn3_u,
                timer_u,
            )

        steps_def, cfg_def, k_skip_def, supports_t5 = model_defaults_for_choice(picked_choice)
        t_start_def, flow_shift_1_def, flow_shift_2_def = model_schedule_defaults_for_choice(
            picked_choice,
            grid_label,
        )
        active_token = detect_hf_token(hf_token)
        show_banner = should_show_hf_banner(picked_id, active_token)

        if preload_enabled:
            if show_banner:
                cache.set_waiting_token(model_id=picked_id)
            else:
                cache.start_preload(
                    model_id=picked_id,
                    use_t5=bool(use_t5) if supports_t5 else False,
                    low_vram=bool(low_vram),
                    device=device,
                    hf_token=active_token,
                )

        status_html_u, btn1_u, btn2_u, btn3_u, timer_u = _status_outputs()
        return (
            picked_id,
            gr.update(visible=False),
            gr.update(visible=True),
            format_active_model_md(picked_id),
            gr.update(visible=show_banner),
            gr.update(visible=False),
            steps_def,
            cfg_def,
            k_skip_def,
            t_start_def,
            flow_shift_1_def,
            flow_shift_2_def,
            gr.update(visible=supports_t5, value=bool(use_t5) if supports_t5 else False),
            status_html_u,
            btn1_u,
            btn2_u,
            btn3_u,
            timer_u,
        )

    def _on_open_model_picker(active_model_id: str | None) -> tuple[Any, Any, Any, str]:
        current_id = resolve_model_id(active_model_id or initial_model_id)
        return (
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(visible=True),
            model_label_for_id(current_id),
        )

    def _on_cancel_model_change(active_model_id: str | None) -> tuple[Any, Any, str]:
        current_id = resolve_model_id(active_model_id or initial_model_id)
        return (
            gr.update(visible=False),
            gr.update(visible=True),
            model_label_for_id(current_id),
        )

    def _on_save_hf_token(token_val: str, active_model_id: str | None) -> tuple[Any, ...]:
        selected_id = resolve_model_id(active_model_id or initial_model_id)
        _, _, _, supports_t5 = model_defaults_for_choice(model_label_for_id(selected_id))
        ok, message = save_hf_token(token_val)
        if ok:
            if preload_enabled:
                cache.start_preload(
                    model_id=selected_id,
                    use_t5=default_use_t5 if supports_t5 else False,
                    low_vram=default_low_vram,
                    device=device,
                    hf_token=detect_hf_token(hf_token),
                )
            status_html_u, btn1_u, btn2_u, btn3_u, timer_u = _status_outputs()
            return (
                gr.update(visible=False),
                "",
                "",
                gr.update(value=f"✅ {message}", visible=True),
                status_html_u,
                btn1_u,
                btn2_u,
                btn3_u,
                timer_u,
            )
        status_html_u, btn1_u, btn2_u, btn3_u, timer_u = _status_outputs()
        return (
            gr.update(visible=True),
            "",
            f"⚠️ {message}",
            gr.update(visible=False),
            status_html_u,
            btn1_u,
            btn2_u,
            btn3_u,
            timer_u,
        )

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="cyan",
        neutral_hue="slate",
    )

    def _on_grid_change(grid_label: str) -> tuple[int, int, float]:
        return preset_defaults_for_grid(grid_label)

    def _sync_palette_controls(
        mode: str,
        choice: str,
        custom_hex: str,
        pal_file: str | None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        is_auto = mode == COLOR_MODE_AUTO
        is_fixed = mode == COLOR_MODE_FIXED
        is_custom = is_fixed and choice == CUSTOM_PALETTE_LABEL
        swatch = preview_palette_swatch(mode, choice, custom_hex, pal_file)
        return (
            gr.update(visible=is_auto),
            gr.update(visible=is_fixed),
            gr.update(visible=is_custom),
            gr.update(visible=is_custom),
            swatch,
        )

    @zero_gpu(duration=_single_gpu_duration)
    def _run_single_generation(
        model_choice: str,
        prompt: str,
        negative_prompt: str,
        grid_label: str,
        color_mode: str,
        num_colors: int,
        palette_choice: str,
        custom_hex: str,
        palette_file: str | None,
        seed: int,
        random_seed: bool,
        upscale_label: str,
        pixel_size: int,
        k_skip: int,
        steps: int,
        t_start: float,
        flow_shift_1: float,
        flow_shift_2: float,
        cfg_scale: float,
        record_gif: bool,
        use_t5: bool,
        low_vram: bool,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[Any, ...]:
        if not prompt or not prompt.strip():
            raise gr.Error("Please enter a prompt.")
        selected_model_id = resolve_ui_model_id(model_choice, fallback_model_id=initial_model_id)
        _, _, _, supports_t5 = model_defaults_for_choice(model_choice)
        try:
            config = build_ui_config(
                grid_label=grid_label,
                color_mode=color_mode,
                num_colors=num_colors,
                palette_choice=palette_choice,
                custom_hex=custom_hex,
                palette_file=palette_file,
                negative_prompt=negative_prompt,
                seed=seed,
                random_seed=random_seed,
                pixel_size=pixel_size,
                k_skip=k_skip,
                steps=steps,
                t_start=t_start,
                flow_shift_1=flow_shift_1,
                flow_shift_2=flow_shift_2,
                cfg_scale=cfg_scale,
                record_gif=record_gif,
                save_intermediates=True,
            )
            upscale_factor = parse_upscale_choice(upscale_label)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        t0 = time.perf_counter()
        try:
            active_token = detect_hf_token(hf_token)
            pipeline = cache.get(
                model_id=selected_model_id,
                use_t5=bool(use_t5) if supports_t5 else False,
                low_vram=low_vram,
                device=device,
                hf_token=active_token,
            )

            def on_progress(stage: str, step: int, total: int) -> None:
                if stage == "stage1":
                    progress(0.55 * (step / max(total, 1)), desc=f"Stage 1 (Reference) {step}/{total}")
                else:
                    progress(0.55 + 0.43 * (step / max(total, 1)), desc=f"Stage 2 (PAP Refine) {step}/{total}")

            result = pipeline.generate_one(prompt.strip(), config=config, stage_callback=on_progress)
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        elapsed = time.perf_counter() - t0
        req_dir = Path(tempfile.mkdtemp(prefix="req_", dir=export_root))
        stem = f"{slugify(prompt, max_len=36)}_s{result.seed}_{result.grid_size[0]}x{result.grid_size[1]}"
        native_path, hd_path = export_pixel_art(result.native_image, req_dir, stem, upscale_factor=upscale_factor)
        hd_preview = upscale_nearest(result.native_image, scale=upscale_factor)
        swatch = render_palette_swatch(result.palette, width=320, height=40) if result.palette else None

        gif_path: str | None = None
        if record_gif and result.gif_pred:
            gif_path = str(save_gif(result.gif_pred, req_dir / f"{stem}_progress.gif"))

        meta_md = _format_metadata(
            prompt=prompt,
            seed=result.seed,
            grid_size=result.grid_size,
            pixel_size=result.pixel_size,
            palette=result.palette,
            upscale_factor=upscale_factor,
            elapsed_s=elapsed,
            model_name=get_model_display_name(selected_model_id),
        )

        compare_state = {
            "x0": result.x0,
            "x0_pap": result.x0_pap,
            "final": result.image,
            "meta": meta_md,
        }
        return (
            hd_preview,
            gr.update(value=str(native_path), visible=True),
            gr.update(value=str(hd_path), visible=True),
            swatch,
            meta_md,
            gr.update(value=gif_path, visible=gif_path is not None),
            compare_state,
            result.x0,
            result.x0_pap,
            result.image,
            (result.x0, result.image) if has_image_slider else None,
        )

    @zero_gpu(duration=_batch_gpu_duration)
    def _run_batch(
        model_choice: str,
        raw_prompts: str,
        negative_prompt: str,
        grid_label: str,
        color_mode: str,
        num_colors: int,
        palette_choice: str,
        seed: int,
        seed_mode: str,
        upscale_label: str,
        use_t5: bool,
        low_vram: bool,
        progress: gr.Progress = gr.Progress(),
    ) -> tuple[list[tuple[Image.Image, str]], Any, str]:
        selected_model_id = resolve_ui_model_id(model_choice, fallback_model_id=initial_model_id)
        steps_def, cfg_def, k_skip_def, supports_t5 = model_defaults_for_choice(model_choice)
        try:
            prompts = parse_batch_prompts(raw_prompts)
            upscale_factor = parse_upscale_choice(upscale_label)
            base_cfg = build_ui_config(
                grid_label=grid_label,
                color_mode=color_mode,
                num_colors=num_colors,
                palette_choice=palette_choice,
                negative_prompt=negative_prompt,
                seed=seed,
                seed_mode=seed_mode,
                steps=steps_def,
                cfg_scale=cfg_def,
                k_skip=k_skip_def,
                save_intermediates=False,
            )
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        t0 = time.perf_counter()
        gallery_items: list[tuple[Image.Image, str]] = []
        zip_entries: list[tuple[str, Image.Image, Image.Image]] = []

        try:
            active_token = detect_hf_token(hf_token)
            pipeline = cache.get(
                model_id=selected_model_id,
                use_t5=bool(use_t5) if supports_t5 else False,
                low_vram=low_vram,
                device=device,
                hf_token=active_token,
            )
            for idx, prompt in enumerate(prompts):
                progress(idx / len(prompts), desc=f"Batch {idx + 1}/{len(prompts)}")
                item_seed = int(seed) + idx if seed_mode == "roll" else int(seed)
                item_cfg = PAPConfig(
                    grid_size=base_cfg.grid_size,
                    pixel_size=base_cfg.pixel_size,
                    width=base_cfg.width,
                    height=base_cfg.height,
                    palette=base_cfg.palette,
                    steps=base_cfg.steps,
                    cfg_scale=base_cfg.cfg_scale,
                    negative_prompt=base_cfg.negative_prompt,
                    seed=item_seed,
                    seed_mode="rand" if seed_mode == "rand" else "fixed",
                    t_start=base_cfg.t_start,
                    t_end=base_cfg.t_end,
                    k_skip=base_cfg.k_skip,
                    flow_shift_1=base_cfg.flow_shift_1,
                    flow_shift_2=base_cfg.flow_shift_2,
                    save_intermediates=False,
                )
                result = pipeline.generate_one(prompt, config=item_cfg)
                hd_img = upscale_nearest(result.native_image, scale=upscale_factor)
                stem = f"{idx:03d}_{slugify(prompt, max_len=28)}_s{result.seed}"
                gallery_items.append((hd_img, f"{idx + 1}. {prompt[:45]} (s={result.seed})"))
                zip_entries.append((stem, result.native_image, hd_img))
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        req_dir = Path(tempfile.mkdtemp(prefix="req_", dir=export_root))
        zip_path = export_batch_zip(zip_entries, req_dir / f"papify_batch_{int(time.time())}.zip")
        elapsed = time.perf_counter() - t0
        model_name = get_model_display_name(selected_model_id)
        status = (
            f"Generated **{len(zip_entries)}** sprites with **{model_name}** "
            f"in **{elapsed:.1f}s** (Native + ×{upscale_factor} HD in ZIP)."
        )
        return gallery_items, gr.update(value=str(zip_path), visible=True), status

    def _update_slider(state: dict[str, Any] | None, mode: str) -> Any:
        before, after = select_comparison_pair(state, mode)
        if before is None or after is None:
            return None
        return (before, after)

    @zero_gpu(duration=_compare_gpu_duration)
    def _run_compare(
        model_choice: str,
        prompt: str,
        grid_label: str,
        color_mode: str,
        num_colors: int,
        palette_choice: str,
        seed: int,
        compare_mode: str,
        use_t5: bool,
        low_vram: bool,
    ) -> tuple[Any, ...]:
        if not prompt or not prompt.strip():
            raise gr.Error("Please enter a prompt for comparison.")
        selected_model_id = resolve_ui_model_id(model_choice, fallback_model_id=initial_model_id)
        steps_def, cfg_def, k_skip_def, supports_t5 = model_defaults_for_choice(model_choice)
        try:
            cfg = build_ui_config(
                grid_label=grid_label,
                color_mode=color_mode,
                num_colors=num_colors,
                palette_choice=palette_choice,
                seed=seed,
                steps=steps_def,
                cfg_scale=cfg_def,
                k_skip=k_skip_def,
                save_intermediates=True,
            )
            active_token = detect_hf_token(hf_token)
            pipeline = cache.get(
                model_id=selected_model_id,
                use_t5=bool(use_t5) if supports_t5 else False,
                low_vram=low_vram,
                device=device,
                hf_token=active_token,
            )
            t0 = time.perf_counter()
            result = pipeline.generate_one(prompt.strip(), config=cfg)
            elapsed = time.perf_counter() - t0
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        meta = _format_metadata(
            prompt=prompt,
            seed=result.seed,
            grid_size=result.grid_size,
            pixel_size=result.pixel_size,
            palette=result.palette,
            upscale_factor=1,
            elapsed_s=elapsed,
            model_name=get_model_display_name(selected_model_id),
        )
        state = {"x0": result.x0, "x0_pap": result.x0_pap, "final": result.image, "meta": meta}
        before, after = select_comparison_pair(state, compare_mode)
        slider_val = (before, after) if (has_image_slider and before is not None and after is not None) else None
        return state, slider_val, result.x0, result.x0_pap, result.image, meta

    blocks_kwargs: dict[str, Any] = {"title": "PAPify — Pixel Art Generator"}
    blocks_sig = inspect.signature(gr.Blocks.__init__)
    if "theme" in blocks_sig.parameters:
        blocks_kwargs["theme"] = theme
    if "css" in blocks_sig.parameters:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="papify-header">
              <h1>PAPify <span class="papify-badge">V1 • Text-to-Pixel-Art</span></h1>
              <p>Training-free diffusion for grid- and palette-accurate pixel art • FLUX.2 Klein Base 4B, Lumina-Image 2.0 &amp; SD 3.5 Medium • Free Colab T4 Ready</p>
            </div>
            """
        )

        active_model_state = gr.State(value=initial_model_id if is_space else None)
        latest_compare_state = gr.State(value=None)
        model_status_timer = gr.Timer(value=1.0, active=False)

        with gr.Group(visible=not is_space, elem_classes=["model-picker-view"]) as model_picker_view:
            gr.Markdown(
                "### Choose Your Diffusion Model\n"
                "Select a model to load before entering the workspace. "
                "Nothing downloads until you click **Confirm & Load Model**.\n\n"
                "- **FLUX.2 Klein Base 4B** — Apache 2.0, **no HF token**, 50 steps, CFG 4.0, k_skip=5 (`~16 GB`)\n"
                "- **Lumina-Image 2.0** — Apache 2.0, **no HF token**, lightweight 2.6B (`~10.5 GB`)\n"
                "- **SD 3.5 Medium** — Paper default, requires free HF token (`~6.8 GB`)"
            )
            model_choice_in = gr.Radio(
                choices=model_choices,
                value=initial_model_label,
                label="Diffusion Model",
            )
            with gr.Row():
                confirm_model_btn = gr.Button("Confirm & Load Model", variant="primary", size="lg", scale=2)
                back_to_workspace_btn = gr.Button(
                    "← Back",
                    variant="secondary",
                    size="lg",
                    scale=1,
                    visible=False,
                )

        initial_can_generate = not preload_enabled

        with gr.Group(visible=is_space, elem_classes=["workspace-view"]) as workspace_view:
            with gr.Row(elem_classes=["active-model-bar"]):
                active_model_md = gr.Markdown(format_active_model_md(initial_model_id), scale=4)
                change_model_btn = gr.Button("Change Model", variant="secondary", scale=0)

            with gr.Group(visible=False, elem_classes=["hf-setup-banner"]) as hf_setup_group:
                gr.Markdown(
                    "### First-Time Setup — Connect Hugging Face (one-time, SD 3.5 Medium only)\n"
                    "1. Accept the free license on "
                    "[stabilityai/stable-diffusion-3.5-medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium).\n"
                    "2. Create a free **Read** token at "
                    "[huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) "
                    "and paste it below (saved once locally — no terminal needed)."
                )
                with gr.Row():
                    hf_token_in = gr.Textbox(
                        label="Hugging Face Token",
                        placeholder="hf_...",
                        type="password",
                        scale=4,
                    )
                    hf_save_btn = gr.Button("Connect & Save", variant="primary", scale=1)
                hf_status_md = gr.Markdown("")

            hf_connected_md = gr.Markdown("", visible=False)
            model_status_html = gr.HTML(value="", visible=False)

            with gr.Tabs():
                # TAB 1: Text-to-Pixel-Art
                with gr.Tab("Text-to-Pixel-Art"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=5):
                            prompt_in = gr.Textbox(
                                label="Prompt",
                                placeholder="a red panda wizard casting a fireball, pixel art",
                                lines=3,
                            )
                            neg_prompt_in = gr.Textbox(
                                label="Negative Prompt",
                                placeholder="blurry, anti-aliased, 3d render, watermark",
                                lines=1,
                            )
                            grid_in = gr.Radio(
                                choices=GRID_CHOICES,
                                value="64×64",
                                label="Grid Preset (1-click)",
                            )
                            color_mode_in = gr.Radio(
                                choices=COLOR_MODES,
                                value=COLOR_MODE_AUTO,
                                label="Color Mode",
                            )
                            num_colors_in = gr.Slider(
                                minimum=4,
                                maximum=64,
                                value=16,
                                step=1,
                                label="Auto Colors (K-means)",
                                visible=True,
                            )
                            palette_choice_in = gr.Dropdown(
                                choices=PALETTE_CHOICES,
                                value="PICO-8",
                                label="Palette Preset",
                                visible=False,
                            )
                            custom_hex_in = gr.Textbox(
                                label="Custom Hex Colors",
                                placeholder="#1a1c2c, #5d275d, #b13e53, #ef7d57, #ffcd75",
                                visible=False,
                            )
                            palette_file_in = gr.File(
                                label="Upload Palette (.pal / .gpl / .hex / .json)",
                                file_types=[".pal", ".gpl", ".hex", ".txt", ".json"],
                                type="filepath",
                                visible=False,
                            )
                            with gr.Row():
                                seed_in = gr.Number(value=23, precision=0, label="Seed", scale=2)
                                rand_seed_in = gr.Checkbox(value=False, label="Random Seed", scale=1)
                                upscale_in = gr.Radio(choices=UPSCALE_CHOICES, value="×8", label="HD Upscale", scale=2)

                            with gr.Accordion("Advanced Settings", open=False):
                                with gr.Row():
                                    pixel_size_in = gr.Number(value=8, precision=0, label="Pixel Block Size (p)")
                                    k_skip_in = gr.Slider(
                                        minimum=1,
                                        maximum=15,
                                        value=initial_k_skip,
                                        step=1,
                                        label="k_skip (PAP freq)",
                                    )
                                with gr.Row():
                                    steps_in = gr.Slider(
                                        minimum=4,
                                        maximum=100,
                                        value=initial_steps,
                                        step=1,
                                        label="Steps",
                                    )
                                    cfg_in = gr.Slider(
                                        minimum=1.0,
                                        maximum=12.0,
                                        value=initial_cfg,
                                        step=0.5,
                                        label="CFG Scale",
                                    )
                                with gr.Row():
                                    t_start_in = gr.Slider(
                                        minimum=0.1,
                                        maximum=1.0,
                                        value=initial_t_start,
                                        step=0.05,
                                        label="t_start",
                                    )
                                    flow_shift_1_in = gr.Number(
                                        value=initial_flow_shift_1,
                                        step=0.5,
                                        label="flow_shift_1",
                                        info="SD-scale ref — auto-adapted to model native shift/μ",
                                    )
                                    flow_shift_2_in = gr.Number(
                                        value=initial_flow_shift_2,
                                        step=0.5,
                                        label="flow_shift_2",
                                        info="Stage 2 PAP shift — k = shift_2 / shift_1 (Δμ = ln(k) on FLUX)",
                                    )
                                with gr.Row():
                                    gif_in = gr.Checkbox(value=False, label="Record Stage 2 GIF")
                                    use_t5_in = gr.Checkbox(
                                        value=default_use_t5 if initial_supports_t5 else False,
                                        label="Enable T5-XXL (more VRAM)",
                                        visible=initial_supports_t5,
                                    )
                                    low_vram_in = gr.Checkbox(value=default_low_vram, label="Low VRAM Mode")

                            generate_btn = gr.Button(
                                "Generate Pixel Art",
                                variant="primary",
                                size="lg",
                                interactive=initial_can_generate,
                            )

                        with gr.Column(scale=5):
                            output_preview = gr.Image(
                                label="Result (Nearest-Neighbor Preview)",
                                type="pil",
                                interactive=False,
                                elem_classes=["pixel-art-preview"],
                            )
                            with gr.Row():
                                native_dl = gr.DownloadButton("Download Native PNG", visible=False)
                                hd_dl = gr.DownloadButton("Download HD PNG", visible=False)
                            swatch_out = gr.Image(
                                label="Active Palette",
                                type="pil",
                                interactive=False,
                                height=52,
                            )
                            meta_out = gr.Markdown("Ready. Enter a prompt and click **Generate Pixel Art**.")
                            gif_out = gr.File(label="Stage 2 Progression GIF", visible=False)

                    gr.Examples(
                        examples=EXAMPLE_PROMPTS,
                        inputs=[prompt_in, grid_in, color_mode_in, num_colors_in, palette_choice_in],
                        label="Example Prompts",
                    )

                    grid_in.change(
                        fn=_on_grid_change,
                        inputs=[grid_in],
                        outputs=[pixel_size_in, num_colors_in, flow_shift_2_in],
                    )
                    for trigger in (color_mode_in, palette_choice_in):
                        trigger.change(
                            fn=_sync_palette_controls,
                            inputs=[color_mode_in, palette_choice_in, custom_hex_in, palette_file_in],
                            outputs=[num_colors_in, palette_choice_in, custom_hex_in, palette_file_in, swatch_out],
                        )
                    for trigger in (custom_hex_in, palette_file_in):
                        trigger.change(
                            fn=preview_palette_swatch,
                            inputs=[color_mode_in, palette_choice_in, custom_hex_in, palette_file_in],
                            outputs=[swatch_out],
                        )

                # TAB 2: Batch Prompts
                with gr.Tab("Batch Prompts"):
                    with gr.Row():
                        with gr.Column(scale=5):
                            batch_prompts_in = gr.Textbox(
                                label="Prompts (one per line)",
                                placeholder="a cozy woodland cottage\na pixel art treasure chest\na glowing mana potion bottle",
                                lines=8,
                            )
                            batch_neg_in = gr.Textbox(label="Shared Negative Prompt", lines=1)
                            with gr.Row():
                                batch_grid_in = gr.Radio(choices=GRID_CHOICES, value="64×64", label="Grid Preset")
                                batch_upscale_in = gr.Radio(choices=UPSCALE_CHOICES, value="×8", label="HD Upscale")
                            with gr.Row():
                                batch_color_mode_in = gr.Radio(choices=COLOR_MODES, value=COLOR_MODE_AUTO, label="Color Mode")
                                batch_colors_in = gr.Slider(minimum=4, maximum=64, value=16, step=1, label="Colors (K)")
                            batch_palette_in = gr.Dropdown(
                                choices=PALETTE_CHOICES,
                                value="PICO-8",
                                label="Palette Preset",
                                visible=False,
                            )
                            with gr.Row():
                                batch_seed_in = gr.Number(value=23, precision=0, label="Base Seed")
                                batch_seed_mode_in = gr.Radio(choices=["roll", "fixed", "rand"], value="roll", label="Seed Mode")
                            batch_run_btn = gr.Button(
                                "Run Batch & Export ZIP",
                                variant="primary",
                                size="lg",
                                interactive=initial_can_generate,
                            )
                        with gr.Column(scale=5):
                            batch_gallery = gr.Gallery(
                                label="Generated Sprites",
                                columns=3,
                                object_fit="contain",
                                elem_classes=["pixel-art-preview"],
                            )
                            batch_zip_dl = gr.DownloadButton("Download Batch ZIP (Native + HD)", visible=False)
                            batch_status_md = gr.Markdown("Paste prompts (one per line) to generate a sprite pack.")

                    batch_color_mode_in.change(
                        fn=lambda m: (gr.update(visible=m == COLOR_MODE_AUTO), gr.update(visible=m == COLOR_MODE_FIXED)),
                        inputs=[batch_color_mode_in],
                        outputs=[batch_colors_in, batch_palette_in],
                    )
                    batch_run_btn.click(
                        fn=_run_batch,
                        inputs=[
                            active_model_state,
                            batch_prompts_in,
                            batch_neg_in,
                            batch_grid_in,
                            batch_color_mode_in,
                            batch_colors_in,
                            batch_palette_in,
                            batch_seed_in,
                            batch_seed_mode_in,
                            batch_upscale_in,
                            use_t5_in,
                            low_vram_in,
                        ],
                        outputs=[batch_gallery, batch_zip_dl, batch_status_md],
                    )

                # TAB 3: Comparateur
                with gr.Tab("Comparateur"):
                    compare_mode_in = gr.Radio(
                        choices=COMPARE_MODES,
                        value=COMPARE_RAW_VS_FINAL,
                        label="Comparison Pair",
                    )
                    if has_image_slider:
                        compare_slider: Any = gr.ImageSlider(
                            label="Before / After Slider",
                            type="pil",
                            interactive=False,
                            elem_classes=["pixel-art-preview"],
                        )
                    else:
                        compare_slider = gr.State(value=None)

                    with gr.Row():
                        cmp_x0 = gr.Image(
                            label="Stage 1 Raw (x0)",
                            type="pil",
                            interactive=False,
                            elem_classes=["pixel-art-preview"],
                        )
                        cmp_x0_pap = gr.Image(
                            label="Direct PAP (x0_pap)",
                            type="pil",
                            interactive=False,
                            elem_classes=["pixel-art-preview"],
                        )
                        cmp_final = gr.Image(
                            label="PAPify Final (x_end_PAP)",
                            type="pil",
                            interactive=False,
                            elem_classes=["pixel-art-preview"],
                        )
                    cmp_meta_md = gr.Markdown("Generate in **Text-to-Pixel-Art** or run a quick comparison below.")

                    with gr.Accordion("Run a New Comparison Directly", open=False):
                        with gr.Row():
                            cmp_prompt_in = gr.Textbox(label="Prompt", placeholder="isometric pixel art castle", scale=3)
                            cmp_grid_in = gr.Radio(choices=GRID_CHOICES, value="64×64", label="Grid", scale=2)
                        with gr.Row():
                            cmp_color_mode_in = gr.Radio(choices=COLOR_MODES, value=COLOR_MODE_AUTO, label="Color Mode")
                            cmp_colors_in = gr.Slider(minimum=4, maximum=64, value=16, step=1, label="Colors (K)")
                            cmp_palette_in = gr.Dropdown(choices=PALETTE_CHOICES, value="PICO-8", label="Palette")
                            cmp_seed_in = gr.Number(value=23, precision=0, label="Seed")
                        cmp_run_btn = gr.Button(
                            "Generate Comparison",
                            variant="primary",
                            interactive=initial_can_generate,
                        )

                    compare_mode_in.change(
                        fn=_update_slider,
                        inputs=[latest_compare_state, compare_mode_in],
                        outputs=[compare_slider],
                    )
                    cmp_run_btn.click(
                        fn=_run_compare,
                        inputs=[
                            active_model_state,
                            cmp_prompt_in,
                            cmp_grid_in,
                            cmp_color_mode_in,
                            cmp_colors_in,
                            cmp_palette_in,
                            cmp_seed_in,
                            compare_mode_in,
                            use_t5_in,
                            low_vram_in,
                        ],
                        outputs=[latest_compare_state, compare_slider, cmp_x0, cmp_x0_pap, cmp_final, cmp_meta_md],
                    )

        generate_btn.click(
            fn=_run_single_generation,
            inputs=[
                active_model_state,
                prompt_in,
                neg_prompt_in,
                grid_in,
                color_mode_in,
                num_colors_in,
                palette_choice_in,
                custom_hex_in,
                palette_file_in,
                seed_in,
                rand_seed_in,
                upscale_in,
                pixel_size_in,
                k_skip_in,
                steps_in,
                t_start_in,
                flow_shift_1_in,
                flow_shift_2_in,
                cfg_in,
                gif_in,
                use_t5_in,
                low_vram_in,
            ],
            outputs=[
                output_preview,
                native_dl,
                hd_dl,
                swatch_out,
                meta_out,
                gif_out,
                latest_compare_state,
                cmp_x0,
                cmp_x0_pap,
                cmp_final,
                compare_slider,
            ],
        )

        confirm_model_btn.click(
            fn=_on_confirm_model,
            inputs=[model_choice_in, active_model_state, use_t5_in, low_vram_in, grid_in],
            outputs=[
                active_model_state,
                model_picker_view,
                workspace_view,
                active_model_md,
                hf_setup_group,
                hf_connected_md,
                steps_in,
                cfg_in,
                k_skip_in,
                t_start_in,
                flow_shift_1_in,
                flow_shift_2_in,
                use_t5_in,
                model_status_html,
                generate_btn,
                batch_run_btn,
                cmp_run_btn,
                model_status_timer,
            ],
        )

        change_model_btn.click(
            fn=_on_open_model_picker,
            inputs=[active_model_state],
            outputs=[model_picker_view, workspace_view, back_to_workspace_btn, model_choice_in],
        )

        back_to_workspace_btn.click(
            fn=_on_cancel_model_change,
            inputs=[active_model_state],
            outputs=[model_picker_view, workspace_view, model_choice_in],
        )

        hf_save_btn.click(
            fn=_on_save_hf_token,
            inputs=[hf_token_in, active_model_state],
            outputs=[
                hf_setup_group,
                hf_token_in,
                hf_status_md,
                hf_connected_md,
                model_status_html,
                generate_btn,
                batch_run_btn,
                cmp_run_btn,
                model_status_timer,
            ],
        )
        status_poll_outputs = [
            model_status_html,
            generate_btn,
            batch_run_btn,
            cmp_run_btn,
            model_status_timer,
        ]
        model_status_timer.tick(fn=_status_outputs, outputs=status_poll_outputs)
        demo.load(fn=_status_outputs, outputs=status_poll_outputs)

    return demo


def main(argv: Sequence[str] | None = None, *, prevent_thread_lock: bool = False) -> Any:
    """Launch the PAPify Gradio Web UI and return Gradio's launch tuple."""
    args = parse_app_args(argv)
    low_vram = bool(args.low_vram) if args.low_vram is not None else False
    demo = build_app(
        model_id=args.model_id,
        default_low_vram=low_vram,
        default_use_t5=bool(args.use_t5),
        device=args.device,
        hf_token=args.hf_token,
        auto_preload=not bool(args.no_preload),
    )
    launch_kwargs: dict[str, Any] = {
        "share": bool(args.share),
        "server_name": args.host,
        "server_port": int(args.port),
        "inbrowser": should_open_browser(
            share=bool(args.share),
            no_browser=bool(args.no_browser),
            host=args.host,
        ),
    }
    if args.no_inline:
        launch_kwargs["inline"] = False
    if prevent_thread_lock:
        launch_kwargs["prevent_thread_lock"] = True
    import gradio as gr

    launch_sig = inspect.signature(demo.launch)
    if "ssr_mode" in launch_sig.parameters:
        launch_kwargs["ssr_mode"] = False
    if "theme" in launch_sig.parameters and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="indigo", secondary_hue="cyan", neutral_hue="slate")
    if "css" in launch_sig.parameters and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    return demo.queue().launch(**launch_kwargs)


if __name__ == "__main__":
    main()
