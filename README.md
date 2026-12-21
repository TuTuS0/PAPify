---
title: PAPify
emoji: 🎨
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
preload_from_hub:
  - black-forest-labs/FLUX.2-klein-base-4B
---

<div align="center">

# PAPify

**Training-free diffusion for grid- and palette-accurate pixel art.**  
*Exact grids (`32×32` to `128×128`), exact palettes, runs on 6 GB VRAM & Free Google Colab.*

<p>
  <a href="https://colab.research.google.com/github/TuTuS0/PAPify/blob/main/notebooks/PAPify_Colab.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab">
  </a>
  <a href="https://huggingface.co/spaces/TuTuS0/PAPify">
    <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Space-yellow" alt="Hugging Face Space">
  </a>
  <a href="https://arxiv.org/abs/2611.40102">
    <img src="https://img.shields.io/badge/arXiv-2611.40102-b31b1b.svg" alt="arXiv Paper">
  </a>
  <a href="#comfyui-custom-nodes">
    <img src="https://img.shields.io/badge/ComfyUI-Custom%20Nodes-1f6feb" alt="ComfyUI Custom Nodes">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  </a>
</p>

<img src="assets/hero_banner.jpg" alt="PAPify Pixel Art Showcase" width="100%">

</div>

---

## Why PAPify?

Most AI pixel-art tools either blur pixels off-grid (standard T2I models), degrade details with pure post-processing (*PixelOE*), or require slow per-image gradient optimization (*SD-πXL*).

**PAPify** (*Image Diffusion Models Are Training-Free Pixel Art Generators If Constrained*, [arXiv:2611.40102v1](https://arxiv.org/abs/2611.40102)) projects diffusion predictions directly onto your exact pixel grid and color palette during sampling — **zero training, zero LoRAs**:

- **Exact grid & palette control:** Native `32×32`, `48×48`, `64×64`, and `128×128` grids with **Auto K-means**, **15 built-in palettes** (`GameBoy 4`, `PICO-8`, `Sweetie-16`, `DawnBringer 16`, `Endesga 32/64`, `AAP-64`, `Resurrect 64`, `LEGO`, `Minecraft`, etc.), custom **Hex / `.pal` / `.gpl`**, or unconstrained RGB.
- **Proven quality:** **93.3%** pairwise aesthetic win rate vs SD 3.5 Medium + direct PAP in generation (**87.0%** vs direct PAP in pixelization).
- **Triple backbone support (selectable at top of UI):**
  - **FLUX.2 Klein Base 4B (`black-forest-labs/FLUX.2-klein-base-4B`, default):** Apache 2.0, ungated (**no Hugging Face token required**), undistilled multi-step Rectified Flow (`50` steps, `CFG 4.0`, `k_skip=5`) with exact exponential dynamic shift $\mu_{\text{PAP}} = \mu_{\text{ref}} + \ln(k)$ matching SD 3.5's ~17-step Stage 2 refinement across resolutions, plus T4 FP16, sequential CFG, and leaf-level offloading for Qwen3-4B.
  - **Lumina-Image 2.0 (`Alpha-VLLM/Lumina-Image-2.0`):** Apache 2.0, ungated (**no Hugging Face token required**), lightweight 2.6B Rectified Flow DiT (`30` steps, `CFG 4.0`, `k_skip=4`, 8× 16-ch VAE, ~10.5 GB) with T4 FP16 clamp hooks and Gemma-2-2B kept in BF16 on CPU.
  - **SD 3.5 Medium (`stabilityai/stable-diffusion-3.5-medium`):** Paper default (`50` steps, `CFG 5.0`, `k_skip=5`, SLG) with FP16 + CPU offloading + T5-XXL disabled by default (**~32.5 s** `64×64`, **6.01 GiB** reserved on a free **Tesla T4**).
- **Model-agnostic core:** Clean `papify/core/` algorithm decoupled from `Flux2KleinBackbone`, `Lumina2Backbone`, and `SD35Backbone` adapters — plug in another diffusion model in 1 small file.
- **Graphical Web UI everywhere:** Gradio 5+ interface launches by default locally, on Google Colab (1 click), and on Hugging Face Spaces (zero setup) — with optional CLI, FastAPI/Docker, and ComfyUI nodes for developers.

> **V1 Scope:** This release focuses on **Text-to-Pixel-Art**. **Image-to-Pixel-Art (pixelization)** is coming soon in **V2**.

---

## Quick Start (Web UI Everywhere)

### 1. Online — Zero Setup (Hugging Face Space)
Click the **Hugging Face Space** badge above and start generating directly in your browser — **no installation, no token, no GPU required**.

### 2. Google Colab — 1 Click (Free T4 GPU)
Click the **Open In Colab** badge above (`notebooks/PAPify_Colab.ipynb`), press **Run (▶)** on the single cell, and open the generated Gradio public link.

### 3. Local (Windows / Linux / macOS)
- **Windows:** double-click `scripts/run_windows.bat` to open the **PAPify GUI launcher** (auto-installs, shows live startup progress, and opens the Web UI in your browser — pass `--console` for terminal mode).
- **Linux / macOS:** run `./scripts/run_linux.sh` (auto-creates `.venv`, detects CUDA / MPS / CPU, and opens the Web UI in your browser).
- **Python / `uv`:**
  ```bash
  git clone https://github.com/TuTuS0/PAPify.git
  cd PAPify
  pip install -e . && papify    # or: uv pip install -e . && papify
  ```
  Running `papify` (or `papify ui` / `python app.py`) automatically opens the Web UI at `http://127.0.0.1:7860` (pass `--no-browser` to disable auto-open).

> **No Token Needed for Default Models:** `FLUX.2-klein-base-4B` and `Lumina-Image-2.0` are Apache 2.0 and ungated — you can generate immediately with **no Hugging Face token**. If you switch to **SD 3.5 Medium** using the model selector at the top of the Web UI, a built-in **2-step setup banner** appears to save your free Hugging Face Read token once locally.

---

## Web UI Overview (3 Tabs)

- **`Text-to-Pixel-Art`:** Prompt, 1-click grid presets (`32×32` to `128×128`), live palette swatch preview, closed `Advanced Settings` accordion, **dual download buttons** (`Native PNG` exact grid + `HD PNG` Nearest-Neighbor `×4`/`×8`/`×16`).
- **`Batch Prompts`:** Multi-line prompt list with sprite gallery and **ZIP export** (`native/` + `hd/`).
- **`Comparateur`:** Interactive Before/After slider comparing Stage 1 raw (`x0`) vs Direct PAP (`x0_pap`) vs PAPify final (`x_end_PAP`).

Supports **Hugging Face Spaces ZeroGPU** automatically (`@spaces.GPU` activates when `SPACE_ID` is set).

---

<details>
<summary><b>Advanced / Developer Integrations (CLI, REST API, Docker, ComfyUI)</b></summary>

### CLI (`papify`)
Running `papify` with no arguments (or `papify ui`) launches the Web UI. You can also script generations directly:
```bash
# List built-in palettes
papify palettes

# Generate a 64x64 PICO-8 sprite (saves exact 64x64 native PNG + 512x512 HD PNG)
papify gen "a cute red panda wizard holding a wooden staff" --grid 64 --palette pico8 --upscale 8

# Auto 16-color k-means palette with intermediates + progression GIF
papify gen "purple cyberpunk city at night" --grid 64 --colors 16 --save-intermediates --gif
```

### Docker & FastAPI REST Server
```bash
HF_TOKEN=hf_... docker compose up --build
```
- Web UI: `http://localhost:7860`
- REST API: `http://localhost:8000` (`GET /health`, `GET /palettes`, `POST /generate`)
- Persistent Hugging Face cache mounted at `hf_cache:/root/.cache/huggingface`

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"tiny dungeon knight sprite","grid_size":32,"palette":"gameboy","upscale":8}'
```

### ComfyUI Custom Nodes
Clone into `ComfyUI/custom_nodes/` and install the core package:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/TuTuS0/PAPify.git
pip install -e ./PAPify
```
Provides **`PAPify Palette`** (`PAPifyPalette`) and **`PAPify Sampler (Text-to-Pixel-Art)`** (`PAPifySampler`) — see [comfyui_node/README.md](comfyui_node/README.md).

</details>

---

## Grid Presets & Performance (Table E1)

### V1 Grid Presets (SD 3.5 Medium)
| Grid | RGB Canvas | Block Width `p` | Default Colors | `flow_shift_2` |
| :--- | :--- | :---: | :---: | :---: |
| `32×32` | `512×512` | `16` | `10` | `24.0` |
| `48×48` | `384×384` | `8` | `10` | `12.0` |
| `64×64` | `512×512` | `8` | `16` | `12.0` |
| `128×128` | `1024×1024` | `8` | `32` | `12.0` |

### Text-to-Pixel-Art Runtime & VRAM (`p = 8`, FP16 + CPU Offload)
| GPU | Grid | RGB Canvas | Time (s) | VRAM Alloc. (GiB) | VRAM Reserv. (GiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Tesla T4 | `48×48` | `384×384` | `20.79 ± 0.79` | `5.25` | `5.51` |
| Tesla T4 | `64×64` | `512×512` | `32.51 ± 0.31` | `5.60` | `6.01` |
| Tesla T4 | `128×128` | `1024×1024` | `150.55 ± 0.64` | `7.97` | `9.30` |
| A100-SXM4 80 GB | `128×128` | `1024×1024` | `20.53 ± 0.28` | `7.97` | `9.29` |

*Source: Table E1 of [arXiv:2611.40102v1](https://arxiv.org/abs/2611.40102).*

---

<details>
<summary><b>Technical Details (Algorithm Overview)</b></summary>

PAPify runs a two-stage training-free Rectified Flow schedule:

1. **Stage 1 — Reference Generation:** Standard Euler sampling (`50` steps, CFG `5.0`, `flow_shift_1 = 3.0`) with Skip Layer Guidance (`layers=[7, 8, 9]`, `scale=2.5`, active `1%–20%`, Stage 1 only) to produce a clean semantic reference `x0`.
2. **Initial PAP Projection & Auto Palette:**
   - **PAP Operator (`papify/core/pap_operator.py`):** Block averaging (`F.avg_pool2d`) + nearest-neighbor upsampling (`F.interpolate`) with perceptual RGB+HSV palette matching:
     $$\text{score} = d_{\text{RGB}} + 4.0 \cdot (s_p \cdot s_c) \cdot d_H + 1.0 \cdot |s_p - s_c|$$
   - **FP32 Diversity-Weighted K-Means:** When given an integer color budget `K`, clusters pixel-art blocks in `8×8×8` RGB bins (`diversity=0.8`, deterministic luminance-quantile initialization, `20` iterations).
3. **Stage 2 — PAP-Constrained Refinement (`papify/core/sampler.py`):**
   - **Noise Scale Adaptation (Eq. 10):** Maps `[t_start=0.6, t_end=0.0]` from `flow_shift_1` to `flow_shift_2 = 1.5 * p` to compensate for block-averaging variance reduction.
   - **Full PAP Update (every `k_skip=5` steps):**
     $$x_{\text{next}} = (1 - \sigma_{\text{next}}) \cdot E(\text{PAP}(D(\hat{z}_0))) + \sigma_{\text{next}} \cdot \varepsilon_{\text{stage2}}$$
     reusing the exact same Stage 2 initial noise `ε_stage2`. Standard Rectified Flow Euler runs between constrained steps (no SLG).
   - **Final Projection:** Applies PAP once more after Stage 2 decoding to guarantee exact grid and palette compliance.

</details>

---

## Plug Your Own Diffusion Model

`papify/core/` contains **only** the PAPify algorithm — **zero** SD 3.5 or `diffusers` code. All model-specific logic lives in `papify/backbones/`.

To adapt PAPify to another latent diffusion model (e.g. **FLUX**, **SDXL**, **Sana**, **AuraFlow**), implement the 6-member [`DiffusionBackbone`](papify/core/backbone.py) protocol in a new file under `papify/backbones/` and pass it to `PAPifyPipeline`.

For models with a different native flow shift or dynamic shifting (exponential `mu` like FLUX.2 Klein, linear `mu`, or custom static `shift` like Lumina-Image 2.0), optionally implement two hooks so PAPify automatically rescales shifts and matches Stable Diffusion 3.5's exact refinement trajectory without changing `papify/core/`:

- `native_flow_shift(width: int, height: int, steps: int) -> float`: return the model's native Stage 1 multiplicative shift (e.g. `exp(mu_ref)` via `resolve_scheduler_native_shift`).
- `build_sigmas(sampling, steps, device) -> torch.Tensor`: delegate to `build_diffusers_flow_sigmas(pipe.scheduler, steps, sampling.shift, device=device)`.

```python
from papify import DiffusionBackbone, PAPConfig, PAPifyPipeline

class MyModelBackbone:
    @property
    def execution_device(self): ...
    def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]: ...
    def encode_prompts(self, prompts, negative_prompt: str = ""): ...
    def make_denoiser(self, cond, sampling, cfg_scale, steps, stage, skip_layer_config=None): ...
    def encode_image(self, image): ...
    def decode_latent(self, latent): ...
    # Optional hooks for universal SD-equivalent flow-shift adaptation:
    def native_flow_shift(self, width: int, height: int, steps: int) -> float: ...
    def build_sigmas(self, sampling, steps: int, device="cpu"): ...

pipe = PAPifyPipeline(backbone=MyModelBackbone())
out = pipe.generate_one("isometric crystal shrine", config=PAPConfig.from_grid_preset(64))
out.native_image.save("shrine_64x64.png")
```

See [papify/backbones/flux2_klein.py](papify/backbones/flux2_klein.py) and [papify/backbones/sd35.py](papify/backbones/sd35.py) for reference adapters.

---

## Roadmap

- [x] **V1 Text-to-Pixel-Art Core** (model-agnostic `papify/` + `SD35Backbone`, FP16 + CPU offload)
- [x] **CLI** (`papify gen`, `papify palettes`) & unit tests
- [x] **Gradio 5+ Web UI** (3 tabs, dual Native/HD export, Batch ZIP, Comparateur, ZeroGPU ready)
- [x] **Multi-Platform Deployment** (2-cell Colab, `.bat` / `.sh` launchers, FastAPI, Docker Compose)
- [x] **ComfyUI Custom Nodes** (`PAPifyPalette`, `PAPifySampler`)
- [ ] **Image-to-Pixel-Art / Pixelization — *Coming Soon (V2)***
- [ ] Additional backbones (`SDXL`, `FLUX`)
- [ ] Aseprite `.ase` export & sprite-sheet helpers
- [ ] Craft modes (Embroidery, LEGO mosaic, Minecraft block maps)

---

## Citation

If you use PAPify in your research or projects, please cite:

```bibtex
@article{desenneville2026papify,
  title   = {Image Diffusion Models Are Training-Free Pixel Art Generators If Constrained},
  author  = {de Senneville, Arthus and de Senneville, Adhemar},
  journal = {arXiv preprint arXiv:2611.40102},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.40102}
}
```

## License

Released under the [MIT License](LICENSE). Model weights (`stabilityai/stable-diffusion-3.5-medium`) remain subject to Stability AI's own license terms.
