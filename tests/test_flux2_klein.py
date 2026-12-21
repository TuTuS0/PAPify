"""Lightweight CPU/mock unit tests for FLUX.2 Klein 4B backbone and model registry."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from papify import DiffusionBackbone
from papify.backbones.flux2_klein import (
    DiffusersFlux2KleinDenoiser,
    Flux2KleinBackbone,
    compute_flux2_empirical_mu,
    pack_latents,
    patchify_latents,
    prepare_latent_ids,
    resolve_flux2_dtype,
    unpack_latents,
    unpatchify_latents,
)
from papify.core.config import (
    DEFAULT_MODEL_ID,
    FLUX2_KLEIN_BASE_MODEL_ID,
    FLUX2_KLEIN_MODEL_ID,
    SD35_MODEL_ID,
    PAPConfig,
    get_model_display_name,
    get_model_spec,
    infer_backbone_type,
    model_requires_hf_token,
    resolve_model_id,
)
from papify.core.pipeline import PAPifyPipeline
from papify.core.sampler import ModelSamplingDiscreteFlow, build_stage2_sigmas, convert_sigma_shift
from papify.utils.vram import DeviceInfo


def test_model_registry_and_aliases() -> None:
    assert DEFAULT_MODEL_ID == FLUX2_KLEIN_BASE_MODEL_ID
    assert resolve_model_id("flux") == FLUX2_KLEIN_BASE_MODEL_ID
    assert resolve_model_id("flux2-klein-4b") == FLUX2_KLEIN_MODEL_ID
    assert resolve_model_id("flux-base") == FLUX2_KLEIN_BASE_MODEL_ID
    assert resolve_model_id("flux2-klein-base-4b") == FLUX2_KLEIN_BASE_MODEL_ID
    assert resolve_model_id("sd35") == SD35_MODEL_ID
    assert resolve_model_id("sd3.5") == SD35_MODEL_ID
    assert resolve_model_id("org/custom-repo") == "org/custom-repo"

    assert infer_backbone_type(FLUX2_KLEIN_MODEL_ID) == "flux2_klein"
    assert infer_backbone_type(FLUX2_KLEIN_BASE_MODEL_ID) == "flux2_klein"
    assert infer_backbone_type(SD35_MODEL_ID) == "sd35"

    assert model_requires_hf_token(FLUX2_KLEIN_MODEL_ID) is False
    assert model_requires_hf_token(FLUX2_KLEIN_BASE_MODEL_ID) is False
    assert model_requires_hf_token(SD35_MODEL_ID) is True

    spec_base = get_model_spec("flux")
    assert spec_base is not None
    assert (spec_base.default_steps, spec_base.default_cfg_scale, spec_base.default_k_skip) == (50, 4.0, 5)
    assert spec_base.supports_t5 is False
    assert get_model_display_name(FLUX2_KLEIN_BASE_MODEL_ID) == "FLUX.2 Klein Base 4B"

    spec_distilled = get_model_spec("flux2-klein-4b")
    assert spec_distilled is not None
    assert (spec_distilled.default_steps, spec_distilled.default_cfg_scale, spec_distilled.default_k_skip) == (6, 1.0, 1)


def test_patchify_pack_and_latent_ids_roundtrip() -> None:
    x = torch.arange(2 * 32 * 8 * 6, dtype=torch.float32).reshape(2, 32, 8, 6)  # (2, 32, 8, 6)
    patchified = patchify_latents(x)  # (2, 128, 4, 3)
    assert patchified.shape == (2, 128, 4, 3)
    assert torch.equal(unpatchify_latents(patchified), x)

    packed = pack_latents(patchified)  # (2, 12, 128)
    assert packed.shape == (2, 12, 128)
    assert torch.equal(unpack_latents(packed, 4, 3), patchified)

    ids = prepare_latent_ids(batch_size=2, height=4, width=3, device=torch.device("cpu"))  # (2, 12, 4)
    assert ids.shape == (2, 12, 4)
    assert ids[0, 0].tolist() == [0, 0, 0, 0]
    assert ids[0, 1].tolist() == [0, 0, 1, 0]
    assert ids[0, 3].tolist() == [0, 1, 0, 0]
    assert ids[0, -1].tolist() == [0, 3, 2, 0]

    with pytest.raises(ValueError):
        patchify_latents(torch.zeros((1, 32, 7, 8)))
    with pytest.raises(ValueError):
        unpatchify_latents(torch.zeros((1, 30, 4, 4)))


def test_flux2_latent_shape_and_validation() -> None:
    pipe = SimpleNamespace(
        config=SimpleNamespace(is_distilled=True),
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=128)),
    )
    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Flux2KleinBackbone(pipe=pipe, device_info=dev)
    assert isinstance(backbone, DiffusionBackbone)

    assert backbone.latent_shape(1, 512, 512) == (1, 128, 32, 32)
    assert backbone.latent_shape(2, 384, 384) == (2, 128, 24, 24)
    assert backbone.latent_shape(1, 1024, 1024) == (1, 128, 64, 64)

    with pytest.raises(ValueError):
        backbone.latent_shape(1, 500, 512)
    with pytest.raises(ValueError):
        backbone.latent_shape(1, 512, 504)


def test_flux2_stage2_sigma_schedule_exact_6_steps() -> None:
    pipe = SimpleNamespace(config=SimpleNamespace(is_distilled=True))
    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Flux2KleinBackbone(pipe=pipe, device_info=dev)

    s1 = ModelSamplingDiscreteFlow(shift=3.0)
    sigmas1 = backbone.build_sigmas(s1, steps=6)  # (7,)
    assert sigmas1.shape == (7,)
    assert float(sigmas1[-1]) == 0.0
    # t = 2/6 = 1/3 under shift=3.0 maps to exactly 0.6.
    assert math.isclose(float(sigmas1[4]), 0.6, rel_tol=1e-6)

    for flow_shift_2 in (12.0, 24.0):
        s2 = ModelSamplingDiscreteFlow(shift=flow_shift_2)
        sigmas2 = backbone.build_sigmas(s2, steps=6)  # (7,)
        passage = build_stage2_sigmas(
            sigmas2,
            t_start_ref=0.6,
            t_end_ref=0.0,
            flow_shift_1=3.0,
            flow_shift_2=flow_shift_2,
        )  # (3,)
        assert passage.numel() == 3  # 2 real denoising steps: t=2/6 -> 1/6 -> 0
        expected_start = convert_sigma_shift(0.6, 3.0, flow_shift_2)
        assert math.isclose(float(passage[0]), expected_start, rel_tol=1e-5)
        assert float(passage[-1]) == 0.0


def test_flux2_denoiser_timestep_distilled_and_split_cfg() -> None:
    class _RecordingTransformer:
        dtype = torch.float32

        def __init__(self) -> None:
            self.calls: list[dict] = []

        def __call__(
            self,
            hidden_states,
            timestep,
            guidance,
            encoder_hidden_states,
            txt_ids,
            img_ids,
            return_dict: bool = False,
        ):
            del txt_ids, img_ids, return_dict
            self.calls.append(
                {
                    "batch": int(hidden_states.shape[0]),
                    "timestep": timestep.clone(),
                    "guidance": guidance,
                }
            )
            vel = encoder_hidden_states.mean(dim=(1, 2)).view(-1, 1, 1).expand_as(hidden_states)  # (N, S, C)
            return (vel,)

    sampling = ModelSamplingDiscreteFlow(shift=3.0)
    x = torch.randn((1, 128, 64, 64), dtype=torch.float32)  # (1, 128, 64, 64)
    sigma = torch.tensor([0.6], dtype=torch.float32)  # (1,)
    pos_emb = torch.full((1, 4, 8), 1.0, dtype=torch.float32)  # (1, 4, 8)
    neg_emb = torch.full((1, 4, 8), -0.5, dtype=torch.float32)  # (1, 4, 8)
    txt_ids = torch.zeros((1, 4, 4), dtype=torch.long)  # (1, 4, 4)

    # Distilled mode: 1 pass even with cfg_scale=4.0, timestep is sigma in [0, 1], guidance is None.
    tr_dist = _RecordingTransformer()
    denoiser_dist = DiffusersFlux2KleinDenoiser(
        tr_dist, sampling, pos_emb, txt_ids, neg_emb, txt_ids, cfg_scale=4.0, is_distilled=True
    )
    _ = denoiser_dist(x, sigma)  # (1, 128, 64, 64)
    assert len(tr_dist.calls) == 1
    assert tr_dist.calls[0]["batch"] == 1
    assert tr_dist.calls[0]["guidance"] is None
    assert math.isclose(float(tr_dist.calls[0]["timestep"][0]), 0.6, rel_tol=1e-6)

    # Undistilled base mode: split_cfg=True matches batched CFG=False.
    tr_batched = _RecordingTransformer()
    d_batched = DiffusersFlux2KleinDenoiser(
        tr_batched, sampling, pos_emb, txt_ids, neg_emb, txt_ids, cfg_scale=4.0, is_distilled=False, split_cfg=False
    )
    out_batched = d_batched(x, sigma)  # (1, 128, 64, 64)

    tr_split = _RecordingTransformer()
    d_split = DiffusersFlux2KleinDenoiser(
        tr_split, sampling, pos_emb, txt_ids, neg_emb, txt_ids, cfg_scale=4.0, is_distilled=False, split_cfg=True
    )
    out_split = d_split(x, sigma)  # (1, 128, 64, 64)

    assert [c["batch"] for c in tr_batched.calls] == [2]
    assert [c["batch"] for c in tr_split.calls] == [1, 1]
    assert torch.allclose(out_batched, out_split, atol=1e-6)

    # Even at 512x512 (32x32 patchified latents), split_cfg runs cond/uncond sequentially.
    x_512 = torch.randn((1, 128, 32, 32), dtype=torch.float32)  # (1, 128, 32, 32)
    tr_split_512 = _RecordingTransformer()
    d_split_512 = DiffusersFlux2KleinDenoiser(
        tr_split_512, sampling, pos_emb, txt_ids, neg_emb, txt_ids, cfg_scale=4.0, is_distilled=False, split_cfg=True
    )
    _ = d_split_512(x_512, sigma)  # (1, 128, 32, 32)
    assert [c["batch"] for c in tr_split_512.calls] == [1, 1]

    # Flux2KleinBackbone.make_denoiser auto-enables split_cfg on 15 GiB Tesla T4 even with low_vram=False.
    t4_dev = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    t4_pipe = SimpleNamespace(config=SimpleNamespace(is_distilled=False), transformer=tr_split_512)
    t4_backbone = Flux2KleinBackbone(pipe=t4_pipe, device_info=t4_dev, model_id=FLUX2_KLEIN_BASE_MODEL_ID)
    t4_denoiser = t4_backbone.make_denoiser((pos_emb, txt_ids, neg_emb, txt_ids), sampling, 4.0, 28, stage=1)
    assert isinstance(t4_denoiser, DiffusersFlux2KleinDenoiser)
    assert t4_denoiser.split_cfg is True


def test_flux2_mocked_pipeline_end_to_end() -> None:
    class _DummyLatentDist:
        def __init__(self, tensor):
            self._tensor = tensor  # (B, 32, H/8, W/8)

        def mode(self):
            return self._tensor  # (B, 32, H/8, W/8)

        def sample(self):
            raise AssertionError("Flux2KleinBackbone.encode_image must use deterministic .mode().")

    class _DummyFlux2VAE:
        def __init__(self) -> None:
            self.config = SimpleNamespace(batch_norm_eps=1e-4)
            self.dtype = torch.float32
            self.bn = SimpleNamespace(
                running_mean=torch.full((128,), 0.25, dtype=torch.float32),
                running_var=torch.full((128,), 4.0, dtype=torch.float32),
            )

        def encode(self, image):
            small = torch.nn.functional.avg_pool2d(image, kernel_size=8, stride=8)  # (B, 3, H/8, W/8)
            padded = torch.zeros(
                (image.shape[0], 32, small.shape[2], small.shape[3]),
                dtype=image.dtype,
                device=image.device,
            )  # (B, 32, H/8, W/8)
            padded[:, :3] = small  # (B, 32, H/8, W/8)
            return SimpleNamespace(latent_dist=_DummyLatentDist(padded))

        def decode(self, latent, return_dict: bool = False):
            del return_dict
            rgb = latent[:, :3, :, :].clamp(-1.0, 1.0)  # (B, 3, H/8, W/8)
            rgb = torch.nn.functional.interpolate(rgb, scale_factor=8, mode="nearest")  # (B, 3, H, W)
            return (rgb,)

    class _DummyFlux2Transformer:
        dtype = torch.float32
        config = SimpleNamespace(in_channels=128)

        def __call__(
            self,
            hidden_states,
            timestep,
            guidance,
            encoder_hidden_states,
            txt_ids,
            img_ids,
            return_dict: bool = False,
        ):
            del timestep, guidance, encoder_hidden_states, txt_ids, img_ids, return_dict
            return (torch.full_like(hidden_states, 0.05),)  # (N, S, 128)

    encode_calls: list[list[str]] = []

    class _DummyFlux2Pipe:
        def __init__(self) -> None:
            self.config = SimpleNamespace(is_distilled=True)
            self.vae = _DummyFlux2VAE()
            self.transformer = _DummyFlux2Transformer()

        def encode_prompt(self, prompt, device=None):
            del device
            encode_calls.append(list(prompt))
            b = len(prompt)
            return (
                torch.zeros((b, 8, 16), dtype=torch.float32),  # (B, 8, 16)
                torch.zeros((b, 8, 4), dtype=torch.long),  # (B, 8, 4)
            )

    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Flux2KleinBackbone(pipe=_DummyFlux2Pipe(), device_info=dev)

    # Check BN normalization + patchify/unpatchify roundtrip.
    img = torch.rand((1, 3, 64, 64), dtype=torch.float32)  # (1, 3, 64, 64)
    encoded = backbone.encode_image(img)  # (1, 128, 4, 4)
    assert encoded.shape == (1, 128, 4, 4)
    decoded = backbone.decode_latent(encoded)  # (1, 3, 64, 64)
    assert decoded.shape == (1, 3, 64, 64)
    expected_rgb = torch.nn.functional.interpolate(
        torch.nn.functional.avg_pool2d(img, kernel_size=8, stride=8),
        scale_factor=8,
        mode="nearest",
    )  # (1, 3, 64, 64)
    assert torch.allclose(decoded, expected_rgb, atol=1e-5)

    papify_pipe = PAPifyPipeline(backbone=backbone)
    cfg = PAPConfig(
        grid_size=8,
        pixel_size=8,
        palette=6,
        steps=6,
        cfg_scale=1.0,
        k_skip=1,
        seed=7,
        save_intermediates=True,
        record_gif=True,
    )
    out1 = papify_pipe.generate_one("a tiny pixel slime", config=cfg)
    out2 = papify_pipe.generate_one("a tiny pixel slime", config=cfg)
    # Distilled mode calls encode_prompt once per generation (no negative prompt).
    assert len(encode_calls) == 2
    assert out1.native_image.tobytes() == out2.native_image.tobytes()
    assert out1.native_image.size == (8, 8)
    assert out1.image.size == (64, 64)
    assert out1.palette is not None and len(out1.palette) == 6
    assert out1.x0 is not None and out1.x0_pap is not None and out1.x_end is not None
    assert len(out1.gif_pred) == 2


def test_resolve_flux2_dtype_t4_vs_ampere(monkeypatch: pytest.MonkeyPatch) -> None:
    cuda_dev = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    cpu_dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    mps_dev = DeviceInfo(device="mps", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="Apple MPS")

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    assert resolve_flux2_dtype(cuda_dev) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    assert resolve_flux2_dtype(cuda_dev) == torch.bfloat16

    assert resolve_flux2_dtype(cpu_dev) == torch.float32
    assert resolve_flux2_dtype(mps_dev) == torch.float32


def test_flux2_t4_split_loading_and_pipeline_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    events: list[str] = []

    class _FakeModule:
        def __init__(self, name: str) -> None:
            self.name = name
            self.moves: list[str] = []

        def to(self, device):
            self.moves.append(str(device))
            events.append(f"{self.name}.to({device})")
            return self

        def enable_slicing(self) -> None:
            events.append(f"{self.name}.enable_slicing")

        def enable_tiling(self) -> None:
            events.append(f"{self.name}.enable_tiling")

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

    class _FakeFlux2Pipe:
        def __init__(self, transformer, vae) -> None:
            self.transformer = transformer
            self.vae = vae
            self.text_encoder = _FakeModule("text_encoder")
            self.config = SimpleNamespace(is_distilled=True)

        @classmethod
        def from_pretrained(cls, model_id, transformer=None, vae=None, **kwargs):
            events.append(f"pipe.load({model_id},has_tr={transformer is not None},has_vae={vae is not None})")
            assert "token" not in kwargs  # Ungated: no token passed when unset.
            return cls(transformer, vae)

    fake_diffusers = types.SimpleNamespace(
        AutoencoderKLFlux2=_FakeVAE,
        Flux2KleinPipeline=_FakeFlux2Pipe,
        Flux2Transformer2DModel=_FakeTransformer,
    )
    fake_hooks = types.SimpleNamespace(
        apply_group_offloading=lambda mod, onload_device, offload_device, offload_type, num_blocks_per_group=None, **kw: events.append(
            f"group_offload({mod.name},{onload_device},{offload_device},{offload_type},{num_blocks_per_group})"
        )
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.hooks", fake_hooks)

    import papify.backbones.flux2_klein as flux_mod

    t4 = DeviceInfo(device="cuda", dtype=torch.float16, vram_gb=15.0, low_vram=False, device_name="Tesla T4")
    monkeypatch.setattr(flux_mod, "detect_device", lambda preferred=None, low_vram=None: t4)
    monkeypatch.setattr(flux_mod, "flush_vram", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)

    backbone = Flux2KleinBackbone.from_pretrained(FLUX2_KLEIN_MODEL_ID)
    assert backbone.device_info.dtype == torch.float16
    assert backbone._offloaded_text_encoder is True
    assert f"transformer.load({FLUX2_KLEIN_MODEL_ID},transformer,torch.float16)" in events
    assert "transformer.to(cuda)" in events
    assert f"vae.load({FLUX2_KLEIN_MODEL_ID},vae,torch.float16)" in events
    assert "vae.to(cuda)" in events
    assert "vae.enable_slicing" in events
    assert "vae.enable_tiling" in events
    assert f"pipe.load({FLUX2_KLEIN_MODEL_ID},has_tr=True,has_vae=True)" in events
    assert "group_offload(text_encoder,cuda,cpu,leaf_level,None)" in events

    # Test PAPifyPipeline.from_pretrained auto-dispatch routes both backbones cleanly.
    routed: list[str] = []
    import papify.backbones.sd35 as sd35_mod

    monkeypatch.setattr(
        flux_mod.Flux2KleinBackbone,
        "from_pretrained",
        classmethod(lambda cls, **kw: routed.append(f"flux:{kw['model_id']}") or backbone),
    )
    monkeypatch.setattr(
        sd35_mod.SD35Backbone,
        "from_pretrained",
        classmethod(lambda cls, **kw: routed.append(f"sd35:{kw['model_id']}") or backbone),
    )
    PAPifyPipeline.from_pretrained("flux2-klein-4b")
    PAPifyPipeline.from_pretrained("sd35")
    assert routed == [f"flux:{FLUX2_KLEIN_MODEL_ID}", f"sd35:{SD35_MODEL_ID}"]


def test_qwen3_leaf_offloading_avoids_monolithic_group() -> None:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    from papify.backbones.flux2_klein import _apply_leaf_group_offloading

    cfg = transformers.Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    model = transformers.Qwen3ForCausalLM(cfg)
    assert _apply_leaf_group_offloading(model, "cpu") is True

    seen_groups: set[int] = set()
    max_group_params = 0
    for _, sub in model.named_modules():
        own_params = list(sub.named_parameters(recurse=False))
        own_bufs = list(sub.named_buffers(recurse=False))
        if own_params or own_bufs:
            hook = sub._diffusers_hook.get_hook("group_offloading")
            assert hook is not None
            group = hook.group
            if id(group) not in seen_groups:
                seen_groups.add(id(group))
                size = sum(p.numel() for m in group.modules for p in m.parameters()) + sum(
                    p.numel() for p in group.parameters
                )
                max_group_params = max(max_group_params, size)

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > 0
    assert max_group_params / total_params < 0.2

    out = model(input_ids=torch.tensor([[1, 2, 3]]), output_hidden_states=True, use_cache=False)
    assert len(out.hidden_states) == 5


def test_flux2_empirical_mu_and_exponential_shift_adaptation() -> None:
    diffusers_flux = pytest.importorskip("diffusers.pipelines.flux2.pipeline_flux2_klein")
    sched_mod = pytest.importorskip("diffusers.schedulers")

    for res in (384, 512, 1024):
        seq = (res // 16) ** 2
        for steps in (28, 50):
            expected_mu = diffusers_flux.compute_empirical_mu(seq, steps)
            assert math.isclose(compute_flux2_empirical_mu(seq, steps), expected_mu, rel_tol=1e-7)

    with pytest.raises(ValueError):
        compute_flux2_empirical_mu(0, 50)
    with pytest.raises(ValueError):
        compute_flux2_empirical_mu(1024, 0)

    # Real FlowMatchEulerDiscreteScheduler in exponential dynamic shifting mode.
    scheduler = sched_mod.FlowMatchEulerDiscreteScheduler(
        use_dynamic_shifting=True,
        time_shift_type="exponential",
    )
    pipe = SimpleNamespace(
        config=SimpleNamespace(is_distilled=False),
        scheduler=scheduler,
        transformer=SimpleNamespace(config=SimpleNamespace(in_channels=128)),
    )
    dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    backbone = Flux2KleinBackbone(pipe=pipe, device_info=dev, model_id=FLUX2_KLEIN_BASE_MODEL_ID)
    papify_pipe = PAPifyPipeline(backbone=backbone)

    for res, pixel_size, k_expected in ((384, 8, 4.0), (512, 8, 4.0), (1024, 8, 4.0), (512, 16, 8.0)):
        cfg = PAPConfig(grid_size=res // pixel_size, pixel_size=pixel_size, steps=50, cfg_scale=4.0, k_skip=5)
        mu_ref = backbone.compute_mu(res, res, 50)
        mu_pap = backbone.compute_mu(res, res, 50, shift_factor=k_expected)
        assert math.isclose(mu_pap, mu_ref + math.log(k_expected), rel_tol=1e-7)

        s1, s2 = papify_pipe._resolve_backbone_shifts(cfg)
        assert math.isclose(s1, math.exp(mu_ref), rel_tol=1e-6)
        assert math.isclose(s2, math.exp(mu_pap), rel_tol=1e-6)

        sigmas_stage2 = backbone.build_sigmas(ModelSamplingDiscreteFlow(shift=s2), steps=50)  # (51,)
        passage = build_stage2_sigmas(
            sigmas_stage2,
            t_start_ref=cfg.t_start,
            t_end_ref=cfg.t_end,
            flow_shift_1=cfg.flow_shift_1,
            flow_shift_2=s2,
        )  # (18,)
        assert passage.numel() == 18  # 17 Stage 2 denoising steps across all resolutions
        assert float(passage[-1]) == 0.0
        assert math.isclose(float(passage[0]), math.exp(mu_pap) * (1.0 / 3.0) / (1.0 + (math.exp(mu_pap) - 1.0) * (1.0 / 3.0)), rel_tol=0.02)


def test_flux2_distilled_checkpoint_emits_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    class _FakeMod:
        def to(self, device):
            del device
            return self

    class _FakeDistilledPipe:
        def __init__(self) -> None:
            self.config = SimpleNamespace(is_distilled=True)
            self.text_encoder = _FakeMod()
            self.transformer = _FakeMod()
            self.vae = _FakeMod()

        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            del model_id, kwargs
            return cls()

    fake_diffusers = types.SimpleNamespace(
        AutoencoderKLFlux2=_FakeMod,
        Flux2KleinPipeline=_FakeDistilledPipe,
        Flux2Transformer2DModel=_FakeMod,
    )
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    import papify.backbones.flux2_klein as flux_mod

    cpu_dev = DeviceInfo(device="cpu", dtype=torch.float32, vram_gb=None, low_vram=False, device_name="CPU")
    monkeypatch.setattr(flux_mod, "detect_device", lambda preferred=None, low_vram=None: cpu_dev)
    monkeypatch.setattr(flux_mod, "flush_vram", lambda: None)

    with pytest.warns(UserWarning, match="distilled"):
        Flux2KleinBackbone.from_pretrained(FLUX2_KLEIN_MODEL_ID)
