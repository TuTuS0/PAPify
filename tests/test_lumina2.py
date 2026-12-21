"""Lightweight CPU/mock unit tests for Lumina-Image 2.0 backbone."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from papify import DiffusionBackbone
from papify.backbones.lumina2 import (
    DEFAULT_LUMINA2_VAE_SCALE,
    DEFAULT_LUMINA2_VAE_SHIFT,
    FP16_SAFE_LIMIT,
    DiffusersLumina2Denoiser,
    Lumina2Backbone,
    _attach_fp16_clamp_hooks,
    calculate_lumina2_shift,
    resolve_lumina2_dtype,
)
from papify.core.config import (
    LUMINA2_MODEL_ID,
    PAPConfig,
    get_model_display_name,
    get_model_spec,
    infer_backbone_type,
    model_requires_hf_token,
    resolve_model_id,
)
from papify.core.pipeline import PAPifyPipeline
from papify.core.sampler import ModelSamplingDiscreteFlow
from papify.utils.vram import DeviceInfo


def test_lumina2_registry_and_aliases() -> None:
    assert resolve_model_id("lumina") == LUMINA2_MODEL_ID
    assert resolve_model_id("lumina2") == LUMINA2_MODEL_ID
    assert resolve_model_id("lumina-2.0") == LUMINA2_MODEL_ID
    assert resolve_model_id("lumina-image-2.0") == LUMINA2_MODEL_ID

    assert infer_backbone_type(LUMINA2_MODEL_ID) == "lumina2"
    assert infer_backbone_type("org/custom-lumina-tune") == "lumina2"
    assert model_requires_hf_token(LUMINA2_MODEL_ID) is False

    spec = get_model_spec("lumina2")
    assert spec is not None
    assert (spec.default_steps, spec.default_cfg_scale, spec.default_k_skip) == (30, 4.0, 4)
    assert spec.supports_t5 is False
    assert get_model_display_name(LUMINA2_MODEL_ID) == "Lumina-Image 2.0"


def test_lumina2_latent_shape_and_validation() -> None:
    pipe = SimpleNamespace(transformer=SimpleNamespace(config=SimpleNamespace(in_channels=16)))
    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Lumina2Backbone(pipe=pipe, device_info=dev)
    assert isinstance(backbone, DiffusionBackbone)

    assert backbone.latent_shape(1, 512, 512) == (1, 16, 64, 64)
    assert backbone.latent_shape(2, 384, 384) == (2, 16, 48, 48)
    assert backbone.latent_shape(1, 1024, 1024) == (1, 16, 128, 128)

    with pytest.raises(ValueError):
        backbone.latent_shape(1, 500, 512)
    with pytest.raises(ValueError):
        backbone.latent_shape(1, 512, 504)


def test_lumina2_denoiser_reversed_time_negated_vel_and_cfg_norm() -> None:
    x0_true = torch.randn((1, 16, 8, 8), dtype=torch.float32)  # (1, 16, 8, 8)
    noise = torch.randn((1, 16, 8, 8), dtype=torch.float32)  # (1, 16, 8, 8)
    sigma = torch.tensor([0.6], dtype=torch.float32)  # (1,)
    x_t = sigma.view(1, 1, 1, 1) * noise + (1.0 - sigma.view(1, 1, 1, 1)) * x0_true  # (1, 16, 8, 8)

    seen_timesteps: list[float] = []

    class _ExactLuminaTransformer:
        dtype = torch.float32

        def __call__(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            return_dict: bool = False,
        ):
            del encoder_hidden_states, encoder_attention_mask, return_dict
            seen_timesteps.append(float(timestep[0]))
            # Lumina predicts u = x0 - noise.
            return (x0_true - noise,)

    sampling = ModelSamplingDiscreteFlow(shift=3.0)
    pos_emb = torch.full((1, 6, 8), 1.0, dtype=torch.float32)  # (1, 6, 8)
    neg_emb = torch.full((1, 6, 8), -0.5, dtype=torch.float32)  # (1, 6, 8)
    mask = torch.ones((1, 6), dtype=torch.long)  # (1, 6)

    denoiser_no_cfg = DiffusersLumina2Denoiser(
        _ExactLuminaTransformer(), sampling, pos_emb, mask, neg_emb, mask, cfg_scale=1.0
    )
    recovered = denoiser_no_cfg(x_t, sigma)  # (1, 16, 8, 8)
    assert math.isclose(seen_timesteps[0], 0.4, rel_tol=1e-6)  # 1.0 - 0.6
    assert torch.allclose(recovered, x0_true, atol=1e-5)

    # Check norm-preserving CFG and split_cfg parity.
    class _CondDependentTransformer:
        dtype = torch.float32

        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def __call__(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            return_dict: bool = False,
        ):
            del timestep, encoder_attention_mask, return_dict
            self.batch_sizes.append(int(hidden_states.shape[0]))
            scale = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1, 1)  # (N, 1, 1, 1)
            return (hidden_states * 0.1 + scale,)  # (N, 16, 8, 8)

    tr_batched = _CondDependentTransformer()
    d_batched = DiffusersLumina2Denoiser(
        tr_batched, sampling, pos_emb, mask, neg_emb, mask, cfg_scale=4.0, cfg_normalization=True, split_cfg=False
    )
    out_batched = d_batched(x_t, sigma)  # (1, 16, 8, 8)

    tr_split = _CondDependentTransformer()
    d_split = DiffusersLumina2Denoiser(
        tr_split, sampling, pos_emb, mask, neg_emb, mask, cfg_scale=4.0, cfg_normalization=True, split_cfg=True
    )
    out_split = d_split(x_t, sigma)  # (1, 16, 8, 8)

    assert tr_batched.batch_sizes == [2]
    assert tr_split.batch_sizes == [1, 1]
    assert torch.allclose(out_batched, out_split, atol=1e-6)

    # Verify cfg_normalization matches conditional velocity norm along dim=-1.
    raw_cond = x_t * 0.1 + 1.0  # (1, 16, 8, 8)
    recovered_vel = (x_t - out_split) / sigma.view(1, 1, 1, 1)  # (1, 16, 8, 8)
    assert torch.allclose(
        torch.norm(recovered_vel, dim=-1),
        torch.norm(raw_cond, dim=-1),
        atol=1e-5,
    )

    # make_denoiser auto-enables split_cfg on 15 GiB Tesla T4 even with low_vram=False.
    t4_dev = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    t4_backbone = Lumina2Backbone(pipe=SimpleNamespace(transformer=tr_split), device_info=t4_dev)
    t4_denoiser = t4_backbone.make_denoiser((pos_emb, mask, neg_emb, mask), sampling, 4.0, 30, stage=1)
    assert isinstance(t4_denoiser, DiffusersLumina2Denoiser)
    assert t4_denoiser.split_cfg is True


def test_lumina2_mocked_pipeline_end_to_end() -> None:
    class _DummyLatentDist:
        def __init__(self, tensor):
            self._tensor = tensor  # (B, 16, H/8, W/8)

        def mode(self):
            return self._tensor  # (B, 16, H/8, W/8)

        def sample(self):
            raise AssertionError("Lumina2Backbone.encode_image must use deterministic .mode().")

    class _DummyVAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(
                scaling_factor=DEFAULT_LUMINA2_VAE_SCALE,
                shift_factor=DEFAULT_LUMINA2_VAE_SHIFT,
            )
            self.dtype = torch.float32

        def encode(self, image):
            small = torch.nn.functional.avg_pool2d(image, kernel_size=8, stride=8)  # (B, 3, H/8, W/8)
            padded = torch.zeros(
                (image.shape[0], 16, small.shape[2], small.shape[3]),
                dtype=image.dtype,
                device=image.device,
            )  # (B, 16, H/8, W/8)
            padded[:, :3] = small  # (B, 16, H/8, W/8)
            return SimpleNamespace(latent_dist=_DummyLatentDist(padded))

        def decode(self, latent, return_dict: bool = False):
            del return_dict
            rgb = latent[:, :3, :, :].clamp(-1.0, 1.0)  # (B, 3, H/8, W/8)
            rgb = torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")  # (B, 3, H, W)
            return (rgb,)

    class _DummyTransformer:
        dtype = torch.float32
        config = SimpleNamespace(in_channels=16)

        def __call__(
            self,
            hidden_states,
            timestep,
            encoder_hidden_states,
            encoder_attention_mask,
            return_dict: bool = False,
        ):
            del timestep, encoder_hidden_states, encoder_attention_mask, return_dict
            return (torch.full_like(hidden_states, 0.05),)  # (N, 16, H/8, W/8)

    class _DummyPipe:
        def __init__(self) -> None:
            self.vae = _DummyVAE()
            self.transformer = _DummyTransformer()

        def encode_prompt(self, prompt, do_classifier_free_guidance=True, negative_prompt=None, device=None):
            del do_classifier_free_guidance, negative_prompt, device
            b = len(prompt)
            emb = torch.zeros((b, 6, 16), dtype=torch.float32)  # (B, 6, 16)
            mask = torch.ones((b, 6), dtype=torch.long)  # (B, 6)
            return emb, mask, emb.clone(), mask.clone()

    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Lumina2Backbone(pipe=_DummyPipe(), device_info=dev)

    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)  # (1, 3, 64, 64)
    encoded = backbone.encode_image(img)  # (1, 16, 8, 8)
    decoded = backbone.decode_latent(encoded)  # (1, 3, 64, 64)
    expected = torch.nn.functional.interpolate(
        torch.nn.functional.avg_pool2d(img, kernel_size=8, stride=8),
        scale_factor=8,
        mode="nearest",
    )  # (1, 3, 64, 64)
    assert torch.allclose(decoded, expected, atol=1e-5)

    papify_pipe = PAPifyPipeline(backbone=backbone)
    cfg = PAPConfig(
        grid_size=8,
        pixel_size=8,
        palette=6,
        steps=10,
        cfg_scale=4.0,
        k_skip=2,
        seed=11,
        save_intermediates=True,
        record_gif=True,
    )
    out1 = papify_pipe.generate_one("a cozy pixel tavern", config=cfg)
    out2 = papify_pipe.generate_one("a cozy pixel tavern", config=cfg)
    assert out1.native_image.tobytes() == out2.native_image.tobytes()
    assert out1.native_image.size == (8, 8)
    assert out1.image.size == (64, 64)
    assert out1.palette is not None and len(out1.palette) == 6
    assert out1.x0 is not None and out1.x0_pap is not None and out1.x_end is not None
    assert len(out1.gif_pred) > 0


def test_lumina2_fp16_clamp_hook_and_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    class Lumina2TransformerBlock(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * 100.0

    block = Lumina2TransformerBlock()
    wrapper = torch.nn.Sequential(block)
    assert _attach_fp16_clamp_hooks(wrapper) == 1
    out_fp16 = wrapper(torch.tensor([1000.0], dtype=torch.float16))  # (1,)
    assert float(out_fp16.item()) == FP16_SAFE_LIMIT

    cuda_dev = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_lumina2_dtype(cuda_dev) == torch.float16
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_lumina2_dtype(cuda_dev) == torch.bfloat16
    assert resolve_lumina2_dtype(DeviceInfo("cpu", torch.float32, None, False, "CPU")) == torch.float32


def test_lumina2_t4_loading_and_pipeline_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    events: list[str] = []

    class _FakeModule:
        def __init__(self, name: str) -> None:
            self.name = name

        def to(self, device):
            events.append(f"{self.name}.to({device})")
            return self

        def enable_slicing(self) -> None:
            events.append(f"{self.name}.enable_slicing")

        def enable_tiling(self) -> None:
            events.append(f"{self.name}.enable_tiling")

        def named_modules(self):
            return []

    class _FakeTransformer:
        @classmethod
        def from_pretrained(cls, model_id, subfolder=None, **kwargs):
            events.append(f"transformer.load({model_id},{subfolder},{kwargs.get('torch_dtype')})")
            return _FakeModule("transformer")

    class _FakeVAE:
        @classmethod
        def from_pretrained(cls, model_id, subfolder=None, **kwargs):
            events.append(f"vae.load({model_id},{subfolder},{kwargs.get('torch_dtype')})")
            return _FakeModule("vae")

    class _FakeLumina2Pipe:
        def __init__(self, transformer, vae) -> None:
            self.transformer = transformer
            self.vae = vae
            self.text_encoder = _FakeModule("text_encoder")

        @classmethod
        def from_pretrained(cls, model_id, transformer=None, vae=None, **kwargs):
            events.append(
                f"pipe.load({model_id},has_tr={transformer is not None},has_vae={vae is not None},dtype={kwargs.get('torch_dtype')})"
            )
            assert "token" not in kwargs
            return cls(transformer, vae)

        def encode_prompt(self, prompt, do_classifier_free_guidance=True, negative_prompt=None, device=None):
            del do_classifier_free_guidance, negative_prompt
            events.append(f"encode_prompt(device={device})")
            b = len(prompt)
            emb = torch.full((b, 4, 8), 100000.0, dtype=torch.bfloat16)  # tests FP16 clamp
            mask = torch.ones((b, 4), dtype=torch.long)
            return emb, mask, emb.clone(), mask.clone()

    fake_diffusers = types.SimpleNamespace(
        AutoencoderKL=_FakeVAE,
        Lumina2Pipeline=_FakeLumina2Pipe,
        Lumina2Transformer2DModel=_FakeTransformer,
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    import papify.backbones.lumina2 as lum_mod

    t4 = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    monkeypatch.setattr(lum_mod, "detect_device", lambda preferred=None, low_vram=None: t4)
    monkeypatch.setattr(lum_mod, "flush_vram", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    backbone = Lumina2Backbone.from_pretrained(LUMINA2_MODEL_ID)
    assert backbone.device_info.dtype == torch.float16
    assert backbone._text_encoder_on_cpu is True
    assert f"transformer.load({LUMINA2_MODEL_ID},transformer,torch.float16)" in events
    assert "transformer.to(cuda)" in events
    assert f"vae.load({LUMINA2_MODEL_ID},vae,torch.float16)" in events
    assert "vae.to(cuda)" in events
    assert "vae.enable_slicing" in events
    assert "vae.enable_tiling" in events
    assert f"pipe.load({LUMINA2_MODEL_ID},has_tr=True,has_vae=True,dtype=torch.bfloat16)" in events

    # Verify _cast_embeds clamps overflowed Gemma-2-2B outputs safely to FP16_SAFE_LIMIT.
    cpu_fp16 = DeviceInfo(device="cpu", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Mock T4")
    cpu_backbone = Lumina2Backbone(pipe=backbone.pipe, device_info=cpu_fp16, text_encoder_on_cpu=True)
    clamped = cpu_backbone._cast_embeds(torch.full((1, 4, 8), 100000.0, dtype=torch.bfloat16))  # (1, 4, 8)
    assert clamped.dtype == torch.float16
    assert torch.isfinite(clamped).all()
    assert float(clamped.max().item()) == FP16_SAFE_LIMIT
    cpu_backbone.encode_prompts(["a pixel castle"])
    assert "encode_prompt(device=cpu)" in events

    # Verify PAPifyPipeline.from_pretrained auto-dispatch routes 'lumina2' -> Lumina2Backbone.
    routed: list[str] = []
    monkeypatch.setattr(
        lum_mod.Lumina2Backbone,
        "from_pretrained",
        classmethod(lambda cls, **kw: routed.append(f"lumina2:{kw['model_id']}") or backbone),
    )
    PAPifyPipeline.from_pretrained("lumina2")
    assert routed == [f"lumina2:{LUMINA2_MODEL_ID}"]


def test_lumina2_native_flow_shift_adaptation() -> None:
    diffusers_lum = pytest.importorskip("diffusers.pipelines.lumina2.pipeline_lumina2")
    sched_mod = pytest.importorskip("diffusers.schedulers")

    for seq in (256, 576, 1024, 4096):
        assert math.isclose(
            calculate_lumina2_shift(seq),
            diffusers_lum.calculate_shift(seq),
            rel_tol=1e-7,
        )

    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")

    # 1. Static shift scheduler (shift=6.0 -> Stage 2 p=8 scales to 24.0)
    static_sched = sched_mod.FlowMatchEulerDiscreteScheduler(shift=6.0, use_dynamic_shifting=False)
    b_static = Lumina2Backbone(pipe=SimpleNamespace(scheduler=static_sched), device_info=dev)
    p_static = PAPifyPipeline(backbone=b_static)
    cfg = PAPConfig.from_grid_preset(64, steps=50, cfg_scale=4.0, k_skip=5)
    assert math.isclose(b_static.native_flow_shift(512, 512, 50), 6.0, rel_tol=1e-6)
    s1, s2 = p_static._resolve_backbone_shifts(cfg)
    assert (round(s1, 6), round(s2, 6)) == (6.0, 24.0)

    # 2. Dynamic shifting scheduler
    dyn_sched = sched_mod.FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        time_shift_type="exponential",
        base_image_seq_len=256,
        max_image_seq_len=4096,
        base_shift=0.5,
        max_shift=1.15,
    )
    b_dyn = Lumina2Backbone(pipe=SimpleNamespace(scheduler=dyn_sched), device_info=dev)
    expected_mu = calculate_lumina2_shift((512 // 16) * (512 // 16))
    assert math.isclose(b_dyn.native_flow_shift(512, 512, 50), math.exp(expected_mu), rel_tol=1e-6)

    # 3. Mock fallback without scheduler returns SD reference shift 3.0
    b_mock = Lumina2Backbone(pipe=SimpleNamespace(), device_info=dev)
    assert math.isclose(b_mock.native_flow_shift(512, 512, 50), 3.0, rel_tol=1e-6)
