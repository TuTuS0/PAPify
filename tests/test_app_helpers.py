"""Lightweight unit tests for app.py pure-Python helpers and V1 3-tab structure."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

import app


def test_grid_and_upscale_helpers() -> None:
    assert app.parse_grid_choice("32×32") == 32
    assert app.parse_grid_choice("48x48") == 48
    assert app.parse_grid_choice("64×64") == 64
    assert app.parse_grid_choice("128×128") == 128

    assert app.preset_defaults_for_grid("32×32") == (16, 10, 24.0)
    assert app.preset_defaults_for_grid("48×48") == (8, 10, 12.0)
    assert app.preset_defaults_for_grid("64×64") == (8, 16, 12.0)
    assert app.preset_defaults_for_grid("128×128") == (8, 32, 12.0)

    assert app.parse_upscale_choice("×4") == 4
    assert app.parse_upscale_choice("×8") == 8
    assert app.parse_upscale_choice("×16") == 16

    with pytest.raises(ValueError):
        app.parse_grid_choice("99×99")


def test_resolve_ui_palette_modes(tmp_path: Path) -> None:
    assert app.resolve_ui_palette(app.COLOR_MODE_UNCONSTRAINED, 16, "PICO-8") is None
    assert app.resolve_ui_palette(app.COLOR_MODE_AUTO, 12, "PICO-8") == 12

    pico = app.resolve_ui_palette(app.COLOR_MODE_FIXED, 16, "PICO-8")
    assert isinstance(pico, list) and len(pico) == 16

    gb = app.resolve_ui_palette(app.COLOR_MODE_FIXED, 4, "GameBoy 4")
    assert isinstance(gb, list) and len(gb) == 4

    custom = app.resolve_ui_palette(
        app.COLOR_MODE_FIXED,
        16,
        app.CUSTOM_PALETTE_LABEL,
        custom_hex="#000000, #ff0077, #ffffff",
    )
    assert custom == [(0, 0, 0), (255, 0, 119), (255, 255, 255)]

    pal_file = tmp_path / "mini.pal"
    pal_file.write_text("JASC-PAL\n0100\n2\n10 20 30\n200 210 220\n", encoding="utf-8")
    loaded = app.resolve_ui_palette(
        app.COLOR_MODE_FIXED,
        16,
        app.CUSTOM_PALETTE_LABEL,
        palette_file=pal_file,
    )
    assert loaded == [(10, 20, 30), (200, 210, 220)]


def test_build_ui_config_and_batch_prompts() -> None:
    cfg = app.build_ui_config(
        grid_label="64×64",
        color_mode=app.COLOR_MODE_FIXED,
        num_colors=16,
        palette_choice="Sweetie-16",
        seed=7,
    )
    assert (cfg.width, cfg.height, cfg.pixel_size, cfg.seed) == (512, 512, 8, 7)
    assert cfg.save_intermediates is True
    assert isinstance(cfg.palette, list) and len(cfg.palette) == 16

    assert app.parse_batch_prompts("  castle  \n\nforest\n  knight ") == ["castle", "forest", "knight"]
    with pytest.raises(ValueError):
        app.parse_batch_prompts("   \n\n ")


def test_select_comparison_pair() -> None:
    x0 = Image.new("RGB", (8, 8), (10, 10, 10))
    x0_pap = Image.new("RGB", (8, 8), (20, 20, 20))
    final = Image.new("RGB", (8, 8), (30, 30, 30))
    state = {"x0": x0, "x0_pap": x0_pap, "final": final}

    assert app.select_comparison_pair(state, app.COMPARE_RAW_VS_FINAL) == (x0, final)
    assert app.select_comparison_pair(state, app.COMPARE_PAP_VS_FINAL) == (x0_pap, final)
    assert app.select_comparison_pair(state, app.COMPARE_RAW_VS_PAP) == (x0, x0_pap)
    assert app.select_comparison_pair(None, app.COMPARE_RAW_VS_FINAL) == (None, None)


def test_parse_app_args_and_zero_gpu_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    args = app.parse_app_args(
        ["--share", "--lowvram", "--port", "7861", "--use-t5", "--no-browser", "--no-inline", "--no-preload"]
    )
    assert args.share is True
    assert args.low_vram is True
    assert args.port == 7861
    assert args.use_t5 is True
    assert args.no_browser is True
    assert args.no_inline is True
    assert args.no_preload is True

    monkeypatch.delenv("SPACE_ID", raising=False)

    @app.zero_gpu(duration=60)
    def add(a: int, b: int) -> int:
        return a + b

    assert add(2, 3) == 5


def test_detect_hf_token_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)

    fake_hub = types.SimpleNamespace(get_token=lambda: "  cached_tok  ")
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hub)
    assert app.detect_hf_token() == "cached_tok"

    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "  hub_env_tok  ")
    assert app.detect_hf_token() == "hub_env_tok"

    monkeypatch.setenv("HF_TOKEN", "  hf_env_tok  ")
    assert app.detect_hf_token() == "hf_env_tok"

    assert app.detect_hf_token("  explicit_tok  ") == "explicit_tok"

    fake_hub_none = types.SimpleNamespace(get_token=lambda: None)
    monkeypatch.setitem(__import__("sys").modules, "huggingface_hub", fake_hub_none)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert app.detect_hf_token() is None


def test_save_hf_token_behavior_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    monkeypatch.delenv("HF_TOKEN", raising=False)

    ok, msg = app.save_hf_token("   ")
    assert ok is False
    assert "token" in msg.lower()

    calls: list[tuple[str, bool]] = []

    def fake_login(token: str, add_to_git_credential: bool = False) -> None:
        calls.append((token, add_to_git_credential))

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(login=fake_login),
    )
    ok, msg = app.save_hf_token("  hf_dummy_test_value  ")
    assert ok is True
    assert "hf_dummy_test_value" not in msg
    assert calls == [("hf_dummy_test_value", False)]
    assert __import__("os").environ.get("HF_TOKEN") == "hf_dummy_test_value"

    def failing_login(token: str, add_to_git_credential: bool = False) -> None:
        raise ValueError(f"bad token {token}")

    monkeypatch.setitem(
        __import__("sys").modules,
        "huggingface_hub",
        types.SimpleNamespace(login=failing_login),
    )
    secret = "hf_must_never_leak"
    ok, msg = app.save_hf_token(secret)
    assert ok is False
    assert secret not in msg


def test_should_open_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_exists = Path.exists
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("COLAB_RELEASE_TAG", raising=False)
    monkeypatch.setattr(
        app.Path,
        "exists",
        lambda self: False if self.as_posix() == "/.dockerenv" else orig_exists(self),
    )

    assert app.should_open_browser(share=False, no_browser=False, host="127.0.0.1") is True
    assert app.should_open_browser(share=False, no_browser=True, host="127.0.0.1") is False
    assert app.should_open_browser(share=True, no_browser=False, host="127.0.0.1") is False
    assert app.should_open_browser(share=False, no_browser=False, host="0.0.0.0") is False

    monkeypatch.setenv("SPACE_ID", "user/space")
    assert app.should_open_browser(share=False, no_browser=False, host="127.0.0.1") is False
    monkeypatch.delenv("SPACE_ID", raising=False)

    monkeypatch.setenv("COLAB_RELEASE_TAG", "release-colab")
    assert app.should_open_browser(share=False, no_browser=False, host="127.0.0.1") is False


def test_pipeline_cache_preload_lifecycle() -> None:
    import threading
    import time

    from papify.utils.cache import PipelineCache

    cache = PipelineCache()
    assert cache.get_status()["status"] == "idle"
    assert cache.is_ready() is False

    cache.set_waiting_token()
    assert cache.get_status()["status"] == "waiting_token"

    started = threading.Event()
    release = threading.Event()

    def slow_loader(**kwargs):
        del kwargs
        started.set()
        release.wait(timeout=5.0)
        return object()

    assert cache.start_preload("model-a", loader=slow_loader) is True
    assert started.wait(timeout=5.0)
    snap = cache.get_status()
    assert snap["status"] == "loading"
    assert snap["elapsed_s"] is not None
    assert cache.start_preload("model-a", loader=slow_loader) is False

    release.set()
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not cache.is_ready():
        time.sleep(0.01)
    assert cache.is_ready() is True
    assert cache.get_status()["status"] == "ready"
    assert cache.start_preload("model-a", loader=slow_loader) is False

    # Error path records status and message cleanly.
    err_cache = PipelineCache()

    def failing_loader(**kwargs):
        del kwargs
        raise RuntimeError("boom")

    assert err_cache.start_preload("model-b", loader=failing_loader) is True
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and err_cache.get_status()["status"] == "loading":
        time.sleep(0.01)
    err_snap = err_cache.get_status()
    assert err_snap["status"] == "error"
    assert err_snap["error"] == "boom"
    assert err_cache.is_ready() is False

    # Clear and global release reset state and drop pipelines.
    from papify.utils.cache import release_all_caches

    cache.clear()
    assert cache.is_ready() is False
    assert cache.get_status()["status"] == "idle"

    c2 = PipelineCache()
    c2.get("model-c", loader=lambda **kw: object())
    assert c2.is_ready() is True
    release_all_caches()
    assert c2.is_ready() is False
    assert c2.get_status()["status"] == "idle"


def test_render_model_status_html() -> None:
    assert app.render_model_status_html("idle", "") == ""

    loading = app.render_model_status_html("loading", "Fetching weights", elapsed_s=12.4)
    assert "model-progress-bar" in loading
    assert "12s" in loading
    assert "Fetching weights" in loading

    waiting = app.render_model_status_html("waiting_token", "Connect HF token")
    assert "Waiting for Hugging Face token" in waiting

    ready = app.render_model_status_html("ready", "ok")
    assert "Model ready" in ready

    err = app.render_model_status_html("error", "<script>alert(1)</script>")
    assert "<script>" not in err
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in err


def test_model_selector_helpers() -> None:
    from papify.core.config import FLUX2_KLEIN_BASE_MODEL_ID, LUMINA2_MODEL_ID, SD35_MODEL_ID

    assert app.resolve_ui_model_id(app.MODEL_LABEL_FLUX2_KLEIN) == FLUX2_KLEIN_BASE_MODEL_ID
    assert app.resolve_ui_model_id(app.MODEL_LABEL_LUMINA2) == LUMINA2_MODEL_ID
    assert app.resolve_ui_model_id(app.MODEL_LABEL_SD35) == SD35_MODEL_ID
    assert app.resolve_ui_model_id("lumina2") == LUMINA2_MODEL_ID
    assert app.resolve_ui_model_id("sd35") == SD35_MODEL_ID
    assert app.model_label_for_id(FLUX2_KLEIN_BASE_MODEL_ID) == app.MODEL_LABEL_FLUX2_KLEIN
    assert app.model_label_for_id(LUMINA2_MODEL_ID) == app.MODEL_LABEL_LUMINA2
    assert app.model_label_for_id(SD35_MODEL_ID) == app.MODEL_LABEL_SD35

    assert app.model_defaults_for_choice(app.MODEL_LABEL_FLUX2_KLEIN) == (50, 4.0, 5, False)
    assert app.model_defaults_for_choice(app.MODEL_LABEL_LUMINA2) == (30, 4.0, 4, False)
    assert app.model_defaults_for_choice(app.MODEL_LABEL_SD35) == (50, 5.0, 5, True)

    assert app.model_schedule_defaults_for_choice(app.MODEL_LABEL_FLUX2_KLEIN, "64×64") == (0.6, 3.0, 12.0)
    assert app.model_schedule_defaults_for_choice(app.MODEL_LABEL_FLUX2_KLEIN, "32×32") == (0.6, 3.0, 24.0)
    assert app.model_schedule_defaults_for_choice(app.MODEL_LABEL_LUMINA2, "64×64") == (0.6, 3.0, 12.0)
    assert app.model_schedule_defaults_for_choice(app.MODEL_LABEL_SD35, "32×32") == (0.6, 3.0, 24.0)

    assert app.should_show_hf_banner(FLUX2_KLEIN_BASE_MODEL_ID, None) is False
    assert app.should_show_hf_banner(LUMINA2_MODEL_ID, None) is False
    assert app.should_show_hf_banner(FLUX2_KLEIN_BASE_MODEL_ID, "hf_tok") is False
    assert app.should_show_hf_banner(SD35_MODEL_ID, None) is True
    assert app.should_show_hf_banner(SD35_MODEL_ID, "hf_tok") is False

    # Picker confirmation flow: None -> changed=True, same -> False, different -> True.
    assert app.plan_model_selection(app.MODEL_LABEL_LUMINA2, None) == (LUMINA2_MODEL_ID, True)
    assert app.plan_model_selection(app.MODEL_LABEL_LUMINA2, LUMINA2_MODEL_ID) == (LUMINA2_MODEL_ID, False)
    assert app.plan_model_selection(app.MODEL_LABEL_SD35, LUMINA2_MODEL_ID) == (SD35_MODEL_ID, True)
    assert "Lumina-Image 2.0" in app.format_active_model_md(LUMINA2_MODEL_ID)
    assert LUMINA2_MODEL_ID in app.format_active_model_md(LUMINA2_MODEL_ID)


def test_gradio_blocks_three_tabs_if_installed() -> None:
    pytest.importorskip("gradio")
    demo = app.build_app()
    config = demo.get_config_file()
    components = config.get("components", [])
    tab_labels = [
        comp["props"]["label"]
        for comp in components
        if comp.get("type") == "tabitem"
    ]
    assert tab_labels == ["Text-to-Pixel-Art", "Batch Prompts", "Comparateur"]

    model_radios = [
        comp
        for comp in components
        if comp.get("type") == "radio" and comp.get("props", {}).get("label") == "Diffusion Model"
    ]
    assert len(model_radios) == 1
    choices = model_radios[0]["props"]["choices"]
    choice_labels = [c[0] if isinstance(c, (list, tuple)) else c for c in choices]
    assert app.MODEL_LABEL_FLUX2_KLEIN in choice_labels
    assert app.MODEL_LABEL_LUMINA2 in choice_labels
    assert app.MODEL_LABEL_SD35 in choice_labels
    assert model_radios[0]["props"]["value"] == app.MODEL_LABEL_FLUX2_KLEIN

    # Initial screen shows model picker only; workspace stays hidden until confirmed.
    picker_groups = [
        comp
        for comp in components
        if comp.get("type") == "group" and "model-picker-view" in (comp.get("props", {}).get("elem_classes") or [])
    ]
    workspace_groups = [
        comp
        for comp in components
        if comp.get("type") == "group" and "workspace-view" in (comp.get("props", {}).get("elem_classes") or [])
    ]
    assert len(picker_groups) == 1 and picker_groups[0]["props"]["visible"] is True
    assert len(workspace_groups) == 1 and workspace_groups[0]["props"]["visible"] is False

    buttons_by_value = {
        comp.get("props", {}).get("value"): comp.get("props", {})
        for comp in components
        if comp.get("type") == "button"
    }
    assert "Confirm & Load Model" in buttons_by_value
    assert "← Back" in buttons_by_value and buttons_by_value["← Back"]["visible"] is False
    assert "Change Model" in buttons_by_value

    props_by_label = {
        comp.get("props", {}).get("label"): comp.get("props", {})
        for comp in components
        if comp.get("props", {}).get("label")
    }
    assert props_by_label["Steps"]["value"] == 50
    assert props_by_label["CFG Scale"]["value"] == 4.0
    assert props_by_label["k_skip (PAP freq)"]["value"] == 5
    assert props_by_label["t_start"]["value"] == 0.6
    assert props_by_label["flow_shift_1"]["value"] == 3.0
    assert props_by_label["flow_shift_2"]["value"] == 12.0


def test_zerogpu_duration_helpers_and_space_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    assert app.estimate_single_gpu_duration("32×32", 50) == 45
    assert app.estimate_single_gpu_duration("64×64", 50) == 45
    assert app.estimate_single_gpu_duration("128×128", 50) == 90
    assert app.estimate_single_gpu_duration("128×128", 100) == 180
    assert app.estimate_batch_gpu_duration("cat\n\ndog\n", "64×64") == 90
    assert app.estimate_batch_gpu_duration("castle\nforest", "128×128") == 180
    assert app.estimate_batch_gpu_duration("", "64×64") == 45

    captured: dict = {}

    def fake_gpu(duration=None):
        captured["duration"] = duration
        return lambda fn: fn

    monkeypatch.setenv("SPACE_ID", "TuTuS0/PAPify")
    monkeypatch.setenv("PAPIFY_ZEROGPU_SKIP_PRELOAD", "1")
    monkeypatch.delenv("PAPIFY_HOST", raising=False)
    monkeypatch.setitem(__import__("sys").modules, "spaces", types.SimpleNamespace(GPU=fake_gpu))

    assert app.parse_app_args([]).host == "0.0.0.0"

    @app.zero_gpu(duration=app._single_gpu_duration)
    def dummy_gen(*args, **kwargs):
        return args, kwargs

    assert callable(captured["duration"])
    assert captured["duration"]("m", "p", "", "128×128", *([None] * 10), 50) == 90

    pytest.importorskip("gradio")
    demo = app.build_app()
    config = demo.get_config_file()
    components = config.get("components", [])
    picker_groups = [
        comp
        for comp in components
        if comp.get("type") == "group" and "model-picker-view" in (comp.get("props", {}).get("elem_classes") or [])
    ]
    workspace_groups = [
        comp
        for comp in components
        if comp.get("type") == "group" and "workspace-view" in (comp.get("props", {}).get("elem_classes") or [])
    ]
    assert len(picker_groups) == 1 and picker_groups[0]["props"]["visible"] is False
    assert len(workspace_groups) == 1 and workspace_groups[0]["props"]["visible"] is True
