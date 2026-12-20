"""Lightweight tests for I/O helpers, configs, backbone protocol, mocked pipeline, and V1 CLI."""

from __future__ import annotations

import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from papify import DiffusionBackbone
from papify.cli import build_parser
from papify.core.config import GRID_PRESETS, PAPConfig
from papify.palettes import get_palette
from papify.utils.io import (
    export_batch_zip,
    export_pixel_art,
    pil_to_tensor,
    save_gif,
    tensor_to_pil,
    to_native_pixel_art,
    upscale_nearest,
)


def test_diffusion_backbone_protocol_importable() -> None:
    for method in (
        "execution_device",
        "latent_shape",
        "encode_prompts",
        "make_denoiser",
        "encode_image",
        "decode_latent",
    ):
        assert hasattr(DiffusionBackbone, method)


def test_io_pil_exports(tmp_path: Path) -> None:
    img = Image.new("RGB", (64, 64), color=(12, 140, 220))
    native = to_native_pixel_art(img, pixel_size=8)
    assert native.size == (8, 8)
    hd = upscale_nearest(native, scale=8)
    assert hd.size == (64, 64)

    native_path, hd_path = export_pixel_art(native, tmp_path / "out", "sprite", upscale_factor=8)
    assert native_path.is_file() and Image.open(native_path).size == (8, 8)
    assert hd_path.is_file() and Image.open(hd_path).size == (64, 64)

    zip_path = export_batch_zip([("sprite", native, hd)], tmp_path / "batch.zip")
    with zipfile.ZipFile(zip_path) as zf:
        assert sorted(zf.namelist()) == ["hd/sprite.png", "native/sprite.png"]

    gif_path = save_gif([native, native], tmp_path / "anim.gif", duration_ms=100)
    assert gif_path.is_file() and gif_path.stat().st_size > 0


def test_io_tensor_roundtrip() -> None:
    pytest.importorskip("torch")
    img = Image.new("RGB", (64, 64), color=(12, 140, 220))
    tensor = pil_to_tensor(img)  # (1, 3, 64, 64)
    assert tensor.shape == (1, 3, 64, 64)
    recovered = tensor_to_pil(tensor)
    assert recovered.size == (64, 64)
    assert recovered.getpixel((10, 10)) == (12, 140, 220)


def test_pap_config_presets_and_validation() -> None:
    assert set(GRID_PRESETS.keys()) == {32, 48, 64, 128}
    cfg32 = PAPConfig.from_grid_preset(32)
    assert (cfg32.width, cfg32.height, cfg32.pixel_size, cfg32.flow_shift_2) == (512, 512, 16, 24.0)
    cfg48 = PAPConfig.from_grid_preset(48)
    assert (cfg48.width, cfg48.height, cfg48.pixel_size, cfg48.flow_shift_2) == (384, 384, 8, 12.0)
    cfg64 = PAPConfig.from_grid_preset(64)
    assert (cfg64.width, cfg64.height, cfg64.pixel_size, cfg64.flow_shift_2) == (512, 512, 8, 12.0)
    cfg128 = PAPConfig.from_grid_preset(128)
    assert (cfg128.width, cfg128.height, cfg128.pixel_size, cfg128.flow_shift_2) == (1024, 1024, 8, 12.0)

    with pytest.raises(ValueError):
        PAPConfig(grid_size=64, pixel_size=8, width=500, height=512)
    with pytest.raises(ValueError):
        PAPConfig(t_start=0.4, t_end=0.5)


def test_mocked_pipeline_end_to_end() -> None:
    torch = pytest.importorskip("torch")
    from papify.backbones.sd35 import SD35Backbone
    from papify.core.pipeline import PAPifyPipeline
    from papify.utils.vram import DeviceInfo

    class _DummyLatentDist:
        def __init__(self, tensor):
            self._tensor = tensor  # (B, 16, H/8, W/8)

        def mode(self):
            return self._tensor  # (B, 16, H/8, W/8)

        def sample(self):
            raise AssertionError("SD35Backbone.encode_image must prefer deterministic .mode() over .sample().")

    class _DummyVAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(scaling_factor=1.5305, shift_factor=0.0609)
            self.dtype = torch.float32

        def decode(self, latent, return_dict: bool = False):
            del return_dict
            rgb = latent[:, :3, :, :].clamp(-1.0, 1.0)  # (B, 3, H/8, W/8)
            rgb = torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")  # (B, 3, H, W)
            return (rgb,)

        def encode(self, image):
            small = torch.nn.functional.avg_pool2d(image, kernel_size=8, stride=8)  # (B, 3, H/8, W/8)
            padded = torch.zeros(
                (image.shape[0], 16, small.shape[2], small.shape[3]),
                dtype=image.dtype,
                device=image.device,
            )  # (B, 16, H/8, W/8)
            padded[:, :3] = small  # (B, 16, H/8, W/8)
            return SimpleNamespace(latent_dist=_DummyLatentDist(padded))

    class _DummyTransformer:
        dtype = torch.float32

        def forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            pooled_projections,
            skip_layers: list[int] | None = None,
            return_dict: bool = False,
        ):
            del timestep, encoder_hidden_states, pooled_projections, return_dict
            vel = torch.full_like(hidden_states, 0.1 if skip_layers else 0.05)  # (N, 16, H/8, W/8)
            return (vel,)

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _DummyPipe:
        def __init__(self) -> None:
            self._execution_device = torch.device("cpu")
            self.vae = _DummyVAE()
            self.transformer = _DummyTransformer()

        def encode_prompt(self, prompt, **kwargs):
            del kwargs
            batch = len(prompt)
            embeds = torch.zeros((batch, 77, 4096), dtype=torch.float32)  # (B, 77, 4096)
            pooled = torch.zeros((batch, 2048), dtype=torch.float32)  # (B, 2048)
            return embeds, embeds.clone(), pooled, pooled.clone()

    # 1. Default SD35Backbone adapter plugged into PAPifyPipeline.
    pipe = _DummyPipe()
    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    sd35_backbone = SD35Backbone(pipe=pipe, device_info=dev, use_t5=False)
    assert isinstance(sd35_backbone, DiffusionBackbone)

    papify_pipe = PAPifyPipeline(backbone=sd35_backbone)
    cfg = PAPConfig(
        grid_size=8,
        pixel_size=8,
        palette=6,
        steps=10,
        seed=42,
        save_intermediates=True,
        record_gif=True,
    )
    out = papify_pipe.generate_one("a red panda wizard", config=cfg)
    out_repeat = papify_pipe.generate_one("a red panda wizard", config=cfg)

    assert out.native_image.tobytes() == out_repeat.native_image.tobytes()
    assert out.image.size == (64, 64)
    assert out.native_image.size == (8, 8)
    assert out.palette is not None and len(out.palette) == 6
    assert out.x0 is not None and out.x0.size == (64, 64)
    assert out.x0_pap is not None and out.x0_pap.size == (64, 64)
    assert out.x_end is not None and out.x_end.size == (64, 64)
    assert len(out.gif_pred) > 0

    # 2. Custom minimal DiffusionBackbone plugged directly into PAPifyPipeline.
    class _MinimalBackbone:
        @property
        def execution_device(self):
            return torch.device("cpu")

        def latent_shape(self, batch_size: int, width: int, height: int) -> tuple[int, int, int, int]:
            return (batch_size, 3, height // 4, width // 4)

        def encode_prompts(self, prompts, negative_prompt: str = ""):
            del negative_prompt
            return list(prompts)

        def make_denoiser(self, cond, sampling, cfg_scale, steps, stage, skip_layer_config=None):
            del cond, sampling, cfg_scale, steps, stage, skip_layer_config
            return lambda x, sigma: torch.full_like(x, 0.5)  # (B, 3, H/4, W/4)

        def encode_image(self, image):
            return torch.nn.functional.avg_pool2d(image, kernel_size=4, stride=4)  # (B, 3, H/4, W/4)

        def decode_latent(self, latent):
            return torch.nn.functional.interpolate(latent, scale_factor=4, mode="nearest").clamp(0.0, 1.0)  # (B, 3, H, W)

    custom_backbone = _MinimalBackbone()
    assert isinstance(custom_backbone, DiffusionBackbone)
    custom_pipe = PAPifyPipeline(backbone=custom_backbone)
    x0 = custom_pipe.run_stage1(["castle"], cfg, [42])  # (1, 3, 64, 64)
    cfg_fixed = PAPConfig(grid_size=8, pixel_size=8, palette=get_palette("gameboy"), steps=10, seed=42)
    stage2 = custom_pipe.run_stage2(x0, ["castle"], cfg_fixed, [42])
    assert stage2["image_x_end_pap"].shape == (1, 3, 64, 64)


def test_vram_direct_gpu_load_and_memory_config() -> None:
    torch = pytest.importorskip("torch")
    from papify.utils.vram import DeviceInfo, configure_pipeline_memory, should_direct_load_gpu

    t4 = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=True, device_name="Tesla T4")
    small = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=8.0, low_vram=True, device_name="RTX 3070")
    cuda1 = DeviceInfo(device="cuda:1", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    cpu = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    mps = DeviceInfo(device="mps", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="Apple MPS")

    assert should_direct_load_gpu(t4, use_t5=False) is True
    assert should_direct_load_gpu(t4, use_t5=True) is False
    assert should_direct_load_gpu(small, use_t5=False) is False
    assert should_direct_load_gpu(cuda1, use_t5=False) is False
    assert should_direct_load_gpu(cpu, use_t5=False) is False
    assert should_direct_load_gpu(mps, use_t5=False) is False

    class _MockVAE:
        def __init__(self) -> None:
            self.slicing = False
            self.tiling = False

        def enable_slicing(self) -> None:
            self.slicing = True

        def enable_tiling(self) -> None:
            self.tiling = True

    class _MockPipe:
        def __init__(self) -> None:
            self.offloaded = False
            self.vae = _MockVAE()

        def enable_model_cpu_offload(self) -> None:
            self.offloaded = True

    p_direct = _MockPipe()
    configure_pipeline_memory(p_direct, t4, already_on_device=True)
    assert p_direct.offloaded is False
    assert p_direct.vae.slicing is True
    assert p_direct.vae.tiling is True

    p_offload = _MockPipe()
    configure_pipeline_memory(p_offload, small, already_on_device=False)
    assert p_offload.offloaded is True
    assert p_offload.vae.slicing is True
    assert p_offload.vae.tiling is True


def test_split_cfg_and_text_encoder_offload() -> None:
    torch = pytest.importorskip("torch")
    from papify.backbones.sd35 import DiffusersSD3Denoiser, SD35Backbone
    from papify.core.sampler import ModelSamplingDiscreteFlow
    from papify.utils.vram import DeviceInfo

    class _CountingTransformer:
        dtype = torch.float32

        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def forward(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            pooled_projections,
            return_dict: bool = False,
        ):
            del timestep, pooled_projections, return_dict
            self.batch_sizes.append(int(hidden_states.shape[0]))
            vel = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1).expand_as(hidden_states)  # (N, 16, H, W)
            return (vel,)

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    sampling = ModelSamplingDiscreteFlow(shift=3.0)
    x = torch.randn((1, 16, 128, 128), dtype=torch.float32)  # (1, 16, 128, 128)
    sigma = torch.tensor([0.5], dtype=torch.float32)  # (1,)
    pos_emb = torch.full((1, 4, 8), 1.0, dtype=torch.float32)  # (1, 4, 8)
    neg_emb = torch.full((1, 4, 8), -0.5, dtype=torch.float32)  # (1, 4, 8)
    pooled = torch.zeros((1, 2048), dtype=torch.float32)  # (1, 2048)

    tr_batched = _CountingTransformer()
    d_batched = DiffusersSD3Denoiser(tr_batched, sampling, pos_emb, pooled, neg_emb, pooled, 5.0, 50, split_cfg=False)
    out_batched = d_batched(x, sigma)  # (1, 16, 128, 128)

    tr_split = _CountingTransformer()
    d_split = DiffusersSD3Denoiser(tr_split, sampling, pos_emb, pooled, neg_emb, pooled, 5.0, 50, split_cfg=True)
    out_split = d_split(x, sigma)  # (1, 16, 128, 128)

    assert tr_batched.batch_sizes == [2]
    assert tr_split.batch_sizes == [1, 1]
    assert torch.allclose(out_batched, out_split, atol=1e-6)

    class _MockEncoder:
        def __init__(self) -> None:
            self.moves: list[str] = []

        def to(self, device):
            self.moves.append(str(device))
            return self

    class _MockPipe:
        def __init__(self) -> None:
            self._execution_device = torch.device("cpu")
            self.text_encoder = _MockEncoder()
            self.text_encoder_2 = _MockEncoder()
            self.text_encoder_3 = None

        def encode_prompt(self, prompt, **kwargs):
            del kwargs
            b = len(prompt)
            emb = torch.zeros((b, 77, 4096), dtype=torch.float32)  # (B, 77, 4096)
            pool = torch.zeros((b, 2048), dtype=torch.float32)  # (B, 2048)
            return emb, emb.clone(), pool, pool.clone()

    mock_pipe = _MockPipe()
    dev = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=True, device_name="Tesla T4")
    backbone = SD35Backbone(pipe=mock_pipe, device_info=dev, use_t5=False, offload_text_encoders=True)
    assert backbone.execution_device == torch.device("cuda")
    backbone.encode_prompts(["a tiny slime"])
    assert mock_pipe.text_encoder.moves == ["cuda", "cpu"]
    assert mock_pipe.text_encoder_2.moves == ["cuda", "cpu"]


def test_cli_parser_v1_scope() -> None:
    parser = build_parser()

    default_args = parser.parse_args([])
    assert default_args.command is None

    ui_args = parser.parse_args(["ui", "--share", "--port", "7862", "--no-browser"])
    assert ui_args.command == "ui"
    assert ui_args.share is True
    assert ui_args.port == 7862
    assert ui_args.no_browser is True

    args = parser.parse_args(["gen", "a red panda", "--grid", "64", "--palette", "pico8", "--upscale", "8"])
    assert args.command == "gen"
    assert args.grid == 64
    assert args.palette == "pico8"
    assert args.upscale == 8

    pal_args = parser.parse_args(["palettes"])
    assert pal_args.command == "palettes"

    from papify.core.config import (
        FLUX2_KLEIN_BASE_MODEL_ID,
        FLUX2_KLEIN_MODEL_ID,
        LUMINA2_MODEL_ID,
        SD35_MODEL_ID,
        resolve_model_id,
    )

    default_flux_args = parser.parse_args(["gen", "a slime", "--model-id", "flux"])
    assert resolve_model_id(default_flux_args.model_id) == FLUX2_KLEIN_BASE_MODEL_ID
    assert default_flux_args.steps is None and default_flux_args.cfg is None and default_flux_args.k_skip is None

    distilled_args = parser.parse_args(["gen", "a slime", "--model-id", "flux2-klein-4b"])
    assert resolve_model_id(distilled_args.model_id) == FLUX2_KLEIN_MODEL_ID

    lumina_args = parser.parse_args(["gen", "a slime", "--model-id", "lumina2"])
    assert resolve_model_id(lumina_args.model_id) == LUMINA2_MODEL_ID

    sd_args = parser.parse_args(["gen", "a slime", "--model-id", "sd35"])
    assert resolve_model_id(sd_args.model_id) == SD35_MODEL_ID

    # Strict V1 scope: Image-to-Pixel-Art (`pixelize`) must not exist.
    with pytest.raises(SystemExit):
        parser.parse_args(["pixelize", "input.png"])
