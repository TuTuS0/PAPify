"""Lightweight tests for API helpers, FastAPI endpoints, Colab notebook, scripts, and Docker files."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

import api as papify_api
from papify.core.config import PAPifyOutput

ROOT = Path(__file__).resolve().parent.parent


def test_colab_notebook_structure() -> None:
    nb_path = ROOT / "notebooks" / "PAPify_Colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [cell for cell in nb["cells"] if cell.get("cell_type") == "code"]
    assert len(code_cells) == 1
    src = "".join(code_cells[0].get("source", []))
    assert src.strip()
    assert "getpass" not in src
    assert "app.main" in src and "--share" in src and "--lowvram" in src
    assert "--no-inline" in src and "window.open" in src
    # Guard against Colab swallowing subprocess stdout (hiding the gradio.live link & UI).
    assert '"app.py"' not in src


def test_launcher_scripts_and_line_endings() -> None:
    win = ROOT / "scripts" / "run_windows.bat"
    win_gui = ROOT / "scripts" / "launcher_windows.ps1"
    sh = ROOT / "scripts" / "run_linux.sh"
    assert win.is_file() and win.stat().st_size > 0
    assert win_gui.is_file() and win_gui.stat().st_size > 0
    assert "launcher_windows.ps1" in win.read_text(encoding="utf-8")
    assert sh.is_file() and sh.stat().st_size > 0

    sh_bytes = sh.read_bytes()
    assert b"\r\n" not in sh_bytes, "run_linux.sh must use LF line endings"
    assert sh_bytes.startswith(b"#!/usr/bin/env bash\n")


def test_dockerfile_and_compose() -> None:
    dockerfile_lines = (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines()
    copy_lines = [line for line in dockerfile_lines if line.strip().startswith("COPY ")]
    assert any("pyproject.toml" in line and "README.md" in line for line in copy_lines)

    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert isinstance(compose, dict) and isinstance(compose.get("services"), dict) and compose["services"]


def test_api_pure_python_helpers() -> None:
    img = Image.new("RGB", (8, 8), (12, 34, 56))
    raw = papify_api.encode_png_bytes(img)
    assert raw.startswith(b"\x89PNG")
    b64 = papify_api.encode_png_base64(img)
    assert base64.b64decode(b64) == raw

    cfg = papify_api.build_api_config(
        {"grid_size": 32, "palette": "pico8", "seed": 99, "include_intermediates": True}
    )
    assert (cfg.width, cfg.height, cfg.pixel_size, cfg.seed) == (512, 512, 16, 99)
    assert cfg.save_intermediates is True
    assert isinstance(cfg.palette, list) and len(cfg.palette) == 16


def test_fastapi_endpoints_if_installed() -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    class _MockPipeline:
        def generate_one(self, prompt: str, config):
            del prompt
            native = Image.new("RGB", (config.grid_size, config.grid_size), (255, 0, 77))
            full = native.resize((config.width, config.height), Image.Resampling.NEAREST)
            return PAPifyOutput(
                image=full,
                native_image=native,
                seed=config.seed,
                palette=[(255, 0, 77), (0, 0, 0)],
                grid_size=(config.grid_size, config.grid_size),
                pixel_size=config.pixel_size,
                x0=full,
                x0_pap=full,
            )

    client = TestClient(papify_api.create_app(pipeline_provider=lambda: _MockPipeline()))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["scope"] == "text-to-pixel-art"

    palettes = client.get("/palettes")
    assert palettes.status_code == 200
    names = {p["name"] for p in palettes.json()["palettes"]}
    assert {"gameboy", "pico8", "sweetie16"}.issubset(names)

    res_json = client.post(
        "/generate",
        json={"prompt": "a pixel sword", "grid_size": 32, "palette": "pico8", "upscale": 4, "include_intermediates": True},
    )
    assert res_json.status_code == 200
    body = res_json.json()
    assert body["grid_size"] == [32, 32]
    assert body["upscale"] == 4
    assert base64.b64decode(body["native_png_base64"]).startswith(b"\x89PNG")
    assert base64.b64decode(body["hd_png_base64"]).startswith(b"\x89PNG")
    assert body["x0_png_base64"] is not None

    res_native = client.post("/generate", json={"prompt": "a coin", "grid_size": 32, "response_format": "native_png"})
    assert res_native.status_code == 200
    assert res_native.headers["content-type"] == "image/png"
    assert res_native.content.startswith(b"\x89PNG")

    res_hd = client.post("/generate", json={"prompt": "a coin", "grid_size": 32, "upscale": 4, "response_format": "hd_png"})
    assert res_hd.status_code == 200
    assert res_hd.content.startswith(b"\x89PNG")

    # Strict V1 scope: no Image-to-Pixel-Art endpoint.
    assert client.post("/pixelize").status_code == 404
