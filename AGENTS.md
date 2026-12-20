# PAPify — Agent Instructions

## Project Identity & Scope (V1)

- **Project:** **PAPify** — *Image Diffusion Models Are Training-Free Pixel Art Generators If Constrained* (`arXiv:2611.40102v1`).
- **Target GitHub Repo:** `https://github.com/TuTuS0/PAPify`
- **Strict V1 Scope:** **Text-to-Pixel-Art ONLY**.
  - Do NOT implement Image-to-Pixel-Art (pixelization): no UI tab, no CLI command, no API endpoint, and no ComfyUI node.
  - Keep `run_stage1` and `run_stage2` decoupled in `papify/core/pipeline.py` so Image-to-Pixel-Art plugs in cleanly in V2 (listed as *Coming Soon* in the Roadmap).

## Technical Golden Rules

- **Strict Math Preservation:** Do not alter or reinvent the PAPify algorithm:
  - **PAP Operator:** Block-averaged projection (`F.avg_pool2d` + nearest-neighbor `F.interpolate`) with RGB+HSV perceptual palette matching: `score = rgb_dist + 4.0 * hue_strength * hue_dist + 1.0 * sat_dist`.
  - **Auto Palette (K-means):** FP32 diversity-weighted k-means on pixel-art blocks (`8x8x8` RGB bins via `(pixels / 32).long()`, `diversity=0.8`, deterministic luminance-quantile initialization, `20` iterations).
  - **Stage 1 (Reference Generation):** Euler 50 steps, CFG `5.0`, `flow_shift_1 = 3.0`, Skip Layer Guidance (`layers=[7, 8, 9]`, `scale=2.5`, active `1%-20%`, Stage 1 only).
  - **Stage 2 (PAP Refinement):** Noise Scale Adaptation Eq. 10 (`convert_sigma_shift`), `flow_shift_2 = 1.5 * pixel_size`, slice `[t_start=0.6, t_end=0.0]`, **Full PAP Update** `(1 - sigma_next) * denoised + sigma_next * noise` reusing the Stage 2 initial `noise` every `k_skip=5` steps, standard Rectified Flow Euler otherwise, no SLG, final PAP projection.
- **Primary V1 Backbone (Option A):** `diffusers` `StableDiffusion3Pipeline` (`stabilityai/stable-diffusion-3.5-medium`), `torch.float16`, `enable_model_cpu_offload()` by default, T5-XXL disabled by default (`text_encoder_3=None` / `max_sequence_length=77` + zero conditioning `(B, 77, 4096)`), optional `--lowvram` auto-enabled if VRAM < 10 GiB.
- **Grid Presets (V1):**
  - `32x32` -> `512x512` RGB canvas (`p=16`, `flow_shift_2=24.0`)
  - `48x48` -> `384x384` RGB canvas (`p=8`, `flow_shift_2=12.0`)
  - `64x64` -> `512x512` RGB canvas (`p=8`, `flow_shift_2=12.0`)
  - `128x128` -> `1024x1024` RGB canvas (`p=8`, `flow_shift_2=12.0`)

## Coding Conventions (Mainstream PAPify)

- Write idiomatic, typed Python 3.10+ with clean default values and explicit validation on public boundaries (CLI, UI, API, config).
- `pathlib` is allowed; never hardcode absolute paths.
- Avoid unnecessary variable aliases (e.g., `model_inputs = inputs`).
- Keep `torch` imports lazy in package `__init__.py`, CLI, and PIL-only I/O modules.
- End every line involving tensor operations that create or change shapes with a shape comment (e.g., `# (B, 3, H, W) -> (B, 3, H//p, W//p)`).
- Never read, print, or commit secrets (`token`, `.env`).
- **Execution Environment:** `uv` or conda env with PyTorch/diffusers. Never load heavy diffusion model weights in shell commands or unit tests (use lightweight synthetic tensors and mocks).

## Project Structure

```text
PAPify/
├── papify/                         # Core pip-installable package (V1)
│   ├── __init__.py
│   ├── cli.py                      # CLI entrypoint (`papify gen ...`, `papify palettes`)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── backbone.py             # Minimal DiffusionBackbone protocol (model-agnostic)
│   │   ├── config.py               # Typed configs & grid presets
│   │   ├── pap_operator.py         # Block-avg PAP (RGB+HSV) & FP32 k-means
│   │   ├── sampler.py              # DiscreteFlow shift, Eq. 10, Full PAP Update
│   │   └── pipeline.py             # Model-agnostic decoupled run_stage1 / run_stage2
│   ├── backbones/
│   │   ├── __init__.py
│   │   └── sd35.py                 # SD 3.5 Medium (diffusers) adapter, SLG, T5-off
│   ├── palettes/
│   │   ├── __init__.py
│   │   └── presets.py              # Built-in palettes + Hex/.pal/.gpl parser
│   └── utils/
│       ├── __init__.py
│       ├── vram.py                 # Device/VRAM detection, FP16, CPU offload
│       └── io.py                   # Native PNG + Nearest-Neighbor HD export, ZIP/GIF
├── tests/                          # Lightweight CPU/mock unit tests
├── app.py                          # Gradio 5+ Web UI (3 tabs V1, HF ZeroGPU ready)
├── api.py                          # FastAPI REST server (/health, /palettes, /generate)
├── cli.py                          # Root CLI wrapper
├── comfyui_node/                   # ComfyUI Custom Nodes (PAPifySampler, PAPifyPalette)
├── notebooks/
│   └── PAPify_Colab.ipynb          # 2-cell Google Colab launcher
├── scripts/
│   ├── run_windows.bat             # Auto-venv Windows launcher
│   └── run_linux.sh                # Auto-venv Linux/macOS launcher
├── assets/                         # README Hero visuals, GIFs, comparisons
├── Dockerfile                      # CUDA runtime image
├── docker-compose.yml              # Web UI (:7860) + API (:8000) + HF cache volume
├── LICENSE                         # MIT License
├── pyproject.toml                  # Compatible with `uv` and `pip`
└── README.md                       # Product showcase & BibTeX
```
