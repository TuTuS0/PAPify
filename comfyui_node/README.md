# PAPify ComfyUI Custom Nodes (V1)

Training-free diffusion nodes for grid- and palette-accurate **Text-to-Pixel-Art** inside ComfyUI.

## Installation

1. Clone this repository into `ComfyUI/custom_nodes/`:
   ```bash
   cd ComfyUI/custom_nodes
   git clone https://github.com/TuTuS0/PAPify.git
   ```
2. Install the core package into ComfyUI's Python environment:
   ```bash
   pip install -e ./PAPify
   ```
3. Accept the license for [`stabilityai/stable-diffusion-3.5-medium`](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) and export your Hugging Face token before starting ComfyUI:
   ```bash
   export HF_TOKEN=hf_...
   ```

## Nodes Included (V1)

- **`PAPify Palette`** (`PAPifyPalette`): Choose `auto` (FP32 k-means `N` colors), `preset` (GameBoy 4, PICO-8, Sweetie-16, Endesga 32, etc.), `custom_hex`, or `unconstrained`.
- **`PAPify Sampler (Text-to-Pixel-Art)`** (`PAPifySampler`): Runs the two-stage PAPify pipeline (FP16 + CPU offload + T5-XXL disabled by default) and returns:
  - `native_image`: Exact pixel-art grid (e.g. `64×64`)
  - `hd_image`: Crisp Nearest-Neighbor upscaled image
  - `stage1_raw`: Unconstrained Stage 1 reference (`x0`)
  - `stage1_pap`: Direct PAP projection (`x0_pap`)
  - `palette_json`: Active RGB palette as JSON

## Example Wiring

```text
[PAPify Palette] ──(palette)──▶ [PAPify Sampler] ──(native_image)──▶ [SaveImage]
                                                 ──(hd_image)──────▶ [PreviewImage]
```

> **Note:** Image-to-Pixel-Art (pixelization) is planned for **V2**.
