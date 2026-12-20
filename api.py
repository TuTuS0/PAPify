"""Lightweight FastAPI REST server for PAPify V1 (Text-to-Pixel-Art only).

Endpoints:
- GET  /health
- GET  /palettes
- POST /generate
"""

from __future__ import annotations

import base64
import io
import os
from collections.abc import Callable
from typing import Any, Literal

from PIL import Image

from papify import __version__
from papify.core.config import DEFAULT_MODEL_ID, PAPConfig, resolve_model_id
from papify.palettes.presets import RGBColor, get_palette_display_name, list_palettes
from papify.utils.cache import PipelineCache
from papify.utils.io import upscale_nearest


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def encode_png_bytes(image: Image.Image) -> bytes:
    """Encode a PIL image as RGB PNG bytes."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def encode_png_base64(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG string."""
    return base64.b64encode(encode_png_bytes(image)).decode("ascii")


def build_api_config(payload: dict[str, Any]) -> PAPConfig:
    """Build a validated PAPConfig from a request dictionary."""
    random_seed = bool(payload.get("random_seed", False))
    seed_mode = "rand" if random_seed else str(payload.get("seed_mode", "fixed"))
    return PAPConfig(
        grid_size=int(payload.get("grid_size", 64)),
        pixel_size=payload.get("pixel_size"),
        palette=payload.get("palette", 16),
        steps=int(payload.get("steps", 50)),
        cfg_scale=float(payload.get("cfg_scale", 5.0)),
        negative_prompt=str(payload.get("negative_prompt", "")),
        seed=int(payload.get("seed", 23)),
        seed_mode=seed_mode,
        t_start=float(payload.get("t_start", 0.6)),
        t_end=float(payload.get("t_end", 0.0)),
        k_skip=int(payload.get("k_skip", 5)),
        flow_shift_1=float(payload.get("flow_shift_1", 3.0)),
        flow_shift_2=payload.get("flow_shift_2"),
        save_intermediates=bool(payload.get("include_intermediates", False)),
    )


def _get_env_pipeline(cache: PipelineCache, model_id: str | None = None) -> Any:
    low_vram_env = os.environ.get("PAPIFY_LOW_VRAM")
    resolved_id = resolve_model_id(model_id or os.environ.get("PAPIFY_MODEL_ID", DEFAULT_MODEL_ID))
    return cache.get(
        model_id=resolved_id,
        device=os.environ.get("PAPIFY_DEVICE") or None,
        low_vram=_env_bool("PAPIFY_LOW_VRAM") if low_vram_env is not None else None,
        use_t5=_env_bool("PAPIFY_USE_T5", default=False),
        hf_token=os.environ.get("HF_TOKEN") or None,
    )


def _is_auth_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(k in msg for k in ("access denied", "gated", "hf_token", "401", "403"))


try:
    from pydantic import BaseModel, Field

    class HealthResponse(BaseModel):
        status: str
        version: str
        model_id: str
        scope: str

    class PaletteInfo(BaseModel):
        name: str
        display_name: str
        num_colors: int

    class PalettesResponse(BaseModel):
        palettes: list[PaletteInfo]

    class GenerateRequest(BaseModel):
        prompt: str = Field(..., min_length=1, description="Text prompt describing the pixel art.")
        negative_prompt: str = Field(default="", description="Optional negative prompt.")
        model_id: str | None = Field(
            default=None,
            description="Optional Hugging Face model ID or alias (flux2-klein-base-4b, lumina2, sd35).",
        )
        grid_size: int = Field(default=64, gt=0, description="Target square grid side (32, 48, 64, 128).")
        pixel_size: int | None = Field(default=None, gt=0, description="Block width p.")
        palette: int | str | list[list[int]] | None = Field(
            default=16,
            description="Color count K (int), preset name, hex string, RGB list, or null for unconstrained.",
        )
        seed: int = Field(default=23, description="Random seed.")
        random_seed: bool = Field(default=False, description="Sample a random seed.")
        steps: int = Field(default=50, ge=2, le=150, description="Total diffusion steps.")
        cfg_scale: float = Field(default=5.0, ge=1.0, le=20.0, description="Classifier-free guidance scale.")
        k_skip: int = Field(default=5, ge=1, le=50, description="Apply PAP every k steps in Stage 2.")
        t_start: float = Field(default=0.6, gt=0.0, le=1.0, description="Stage 2 start sigma.")
        t_end: float = Field(default=0.0, ge=0.0, lt=1.0, description="Stage 2 end sigma.")
        flow_shift_1: float = Field(default=3.0, gt=0.0, description="Stage 1 flow shift.")
        flow_shift_2: float | None = Field(default=None, gt=0.0, description="Stage 2 flow shift.")
        upscale: int = Field(default=8, ge=1, le=32, description="Nearest-Neighbor HD upscale factor.")
        response_format: Literal["json", "native_png", "hd_png"] = Field(
            default="json",
            description="Return JSON with base64 PNGs or raw PNG image bytes.",
        )
        include_intermediates: bool = Field(
            default=False,
            description="Include Stage 1 x0 and Direct PAP x0_pap base64 PNGs in JSON response.",
        )

    class GenerateResponse(BaseModel):
        native_png_base64: str
        hd_png_base64: str
        seed: int
        grid_size: tuple[int, int]
        pixel_size: int
        upscale: int
        palette: list[RGBColor] | None
        x0_png_base64: str | None = None
        x0_pap_png_base64: str | None = None
except ImportError:
    pass


def create_app(pipeline_provider: Callable[[], Any] | None = None) -> Any:
    """Create the FastAPI application (accepts a custom provider for tests)."""
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import Response

    cache = PipelineCache()

    api = FastAPI(
        title="PAPify API",
        version=__version__,
        description="Training-free diffusion API for grid- and palette-accurate pixel art (V1: Text-to-Pixel-Art).",
    )

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            model_id=resolve_model_id(os.environ.get("PAPIFY_MODEL_ID", DEFAULT_MODEL_ID)),
            scope="text-to-pixel-art",
        )

    @api.get("/palettes", response_model=PalettesResponse)
    def palettes() -> PalettesResponse:
        items = [
            PaletteInfo(
                name=name,
                display_name=get_palette_display_name(name),
                num_colors=count,
            )
            for name, count in list_palettes().items()
        ]
        return PalettesResponse(palettes=items)

    @api.post("/generate")
    def generate(req: GenerateRequest) -> Any:
        try:
            config = build_api_config(req.model_dump())
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            if pipeline_provider is not None:
                pipeline = pipeline_provider()
            else:
                pipeline = _get_env_pipeline(cache, model_id=req.model_id)
            result = pipeline.generate_one(req.prompt.strip(), config=config)
        except Exception as exc:
            status = 503 if _is_auth_error(exc) else 500
            raise HTTPException(status_code=status, detail=str(exc)) from exc

        hd_image = upscale_nearest(result.native_image, scale=req.upscale)
        headers = {
            "X-PAPify-Seed": str(result.seed),
            "X-PAPify-Grid": f"{result.grid_size[0]}x{result.grid_size[1]}",
        }

        if req.response_format == "native_png":
            return Response(content=encode_png_bytes(result.native_image), media_type="image/png", headers=headers)
        if req.response_format == "hd_png":
            return Response(content=encode_png_bytes(hd_image), media_type="image/png", headers=headers)

        return GenerateResponse(
            native_png_base64=encode_png_base64(result.native_image),
            hd_png_base64=encode_png_base64(hd_image),
            seed=result.seed,
            grid_size=result.grid_size,
            pixel_size=result.pixel_size,
            upscale=req.upscale,
            palette=result.palette,
            x0_png_base64=encode_png_base64(result.x0) if (req.include_intermediates and result.x0 is not None) else None,
            x0_pap_png_base64=(
                encode_png_base64(result.x0_pap)
                if (req.include_intermediates and result.x0_pap is not None)
                else None
            ),
        )

    return api


try:
    app = create_app()
except ImportError:
    app = None


if __name__ == "__main__":
    import uvicorn

    if app is None:
        raise RuntimeError("FastAPI is not installed. Run: pip install -e '.[api]'")
    uvicorn.run(
        "api:app",
        host=os.environ.get("PAPIFY_HOST", "0.0.0.0"),
        port=int(os.environ.get("PAPIFY_PORT", "8000")),
    )
