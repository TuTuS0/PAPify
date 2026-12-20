"""Thread-safe lazy cache with background preloading, status tracking, and global cleanup."""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Callable
from typing import Any

from papify.core.config import get_model_display_name, get_model_spec, resolve_model_id

CacheKey = tuple[str, bool, bool | None, str | None]

_REGISTRY_LOCK = threading.Lock()
_REGISTERED_CACHES: list[PipelineCache] = []


def _try_flush_vram() -> None:
    """Release Python garbage and flush CUDA VRAM when PyTorch is available."""
    gc.collect()
    try:
        from papify.utils.vram import flush_vram
    except ImportError:
        return
    flush_vram()


def release_all_caches() -> None:
    """Drop every registered PipelineCache's model weights and flush GPU VRAM."""
    with _REGISTRY_LOCK:
        caches = list(_REGISTERED_CACHES)
        _REGISTERED_CACHES.clear()
    for cache in caches:
        cache.clear()
    _try_flush_vram()


def _loading_message(model_id: str) -> str:
    name = get_model_display_name(model_id)
    spec = get_model_spec(model_id)
    size_hint = f" (first run downloads {spec.download_size_hint})" if spec is not None else ""
    return f"Downloading & loading {name} into memory{size_hint}..."


def _ready_message(model_id: str) -> str:
    return f"{get_model_display_name(model_id)} is loaded and ready to generate."


class PipelineCache:
    """Cache one PAPifyPipeline instance keyed by model and memory configuration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._key: CacheKey | None = None
        self._pipeline: Any = None
        self._status: str = "idle"
        self._message: str = ""
        self._error: str | None = None
        self._started_at: float | None = None
        self._loading_key: CacheKey | None = None
        self._model_id: str | None = None
        with _REGISTRY_LOCK:
            _REGISTERED_CACHES.append(self)

    def clear(self) -> None:
        """Unload the cached pipeline and release GPU memory."""
        with self._lock:
            self._pipeline = None
            self._key = None
            with self._state_lock:
                self._status = "idle"
                self._message = ""
                self._error = None
                self._started_at = None
                self._loading_key = None
                self._model_id = None
        _try_flush_vram()

    def set_waiting_token(
        self,
        message: str | None = None,
        model_id: str | None = None,
    ) -> None:
        """Mark cache as waiting for a Hugging Face token unless already loading or ready."""
        resolved = resolve_model_id(model_id) if model_id else None
        target_name = get_model_display_name(resolved) if resolved else "SD 3.5 Medium"
        resolved_msg = (
            message
            if message is not None
            else f"Connect your Hugging Face token above to start loading {target_name}."
        )
        with self._state_lock:
            if resolved is not None and self._status == "ready" and self._model_id == resolved:
                return
            if resolved is not None and self._status == "loading" and self._model_id == resolved:
                return
            if resolved is None and self._status in {"loading", "ready"}:
                return
            self._status = "waiting_token"
            self._message = resolved_msg
            self._error = None
            self._started_at = None
            if resolved is not None:
                self._model_id = resolved

    def get_status(self) -> dict[str, Any]:
        """Return a non-blocking snapshot of model loading status."""
        with self._state_lock:
            elapsed_s: float | None = None
            if self._status == "loading" and self._started_at is not None:
                elapsed_s = max(0.0, time.monotonic() - self._started_at)
            model_id = self._model_id
            return {
                "status": self._status,
                "message": self._message,
                "error": self._error,
                "elapsed_s": elapsed_s,
                "model_id": model_id,
                "model_name": get_model_display_name(model_id) if model_id else "",
            }

    def is_ready(self) -> bool:
        """Return True when a pipeline instance is loaded and ready for inference."""
        with self._state_lock:
            return self._status == "ready" and self._pipeline is not None

    def get(
        self,
        model_id: str,
        *,
        use_t5: bool = False,
        low_vram: bool | None = None,
        device: str | None = None,
        hf_token: str | None = None,
        loader: Callable[..., Any] | None = None,
    ) -> Any:
        resolved_id = resolve_model_id(model_id)
        key: CacheKey = (resolved_id, bool(use_t5), None if low_vram is None else bool(low_vram), device)
        with self._lock:
            if self._pipeline is not None and self._key == key:
                with self._state_lock:
                    self._status = "ready"
                    self._model_id = resolved_id
                    self._message = _ready_message(resolved_id)
                    self._error = None
                    self._started_at = None
                    self._loading_key = None
                return self._pipeline

            if self._pipeline is not None:
                self._pipeline = None
                self._key = None
                _try_flush_vram()

            with self._state_lock:
                self._status = "loading"
                self._loading_key = key
                self._model_id = resolved_id
                if self._started_at is None:
                    self._started_at = time.monotonic()
                self._message = _loading_message(resolved_id)
                self._error = None

            try:
                if loader is None:
                    from papify.core.pipeline import PAPifyPipeline

                    loader_fn: Callable[..., Any] = PAPifyPipeline.from_pretrained
                else:
                    loader_fn = loader

                pipeline = loader_fn(
                    model_id=resolved_id,
                    device=device,
                    low_vram=low_vram,
                    use_t5=use_t5,
                    hf_token=hf_token,
                )
            except Exception as exc:
                with self._state_lock:
                    self._status = "error"
                    self._model_id = resolved_id
                    self._message = f"Failed to load {get_model_display_name(resolved_id)}: {exc}"
                    self._error = str(exc)
                    self._started_at = None
                    self._loading_key = None
                raise

            self._pipeline = pipeline
            self._key = key
            with self._state_lock:
                self._status = "ready"
                self._model_id = resolved_id
                self._message = _ready_message(resolved_id)
                self._error = None
                self._started_at = None
                self._loading_key = None
            return pipeline

    def start_preload(
        self,
        model_id: str,
        *,
        use_t5: bool = False,
        low_vram: bool | None = None,
        device: str | None = None,
        hf_token: str | None = None,
        loader: Callable[..., Any] | None = None,
    ) -> bool:
        """Start loading the pipeline in a background daemon thread if not already active."""
        resolved_id = resolve_model_id(model_id)
        key: CacheKey = (resolved_id, bool(use_t5), None if low_vram is None else bool(low_vram), device)
        with self._state_lock:
            if self._status == "ready" and self._key == key and self._pipeline is not None:
                return False
            if self._status == "loading" and self._loading_key == key:
                return False
            self._status = "loading"
            self._loading_key = key
            self._model_id = resolved_id
            self._started_at = time.monotonic()
            self._error = None
            self._message = _loading_message(resolved_id)

        def _worker() -> None:
            try:
                self.get(
                    model_id=resolved_id,
                    use_t5=use_t5,
                    low_vram=low_vram,
                    device=device,
                    hf_token=hf_token,
                    loader=loader,
                )
            except Exception:
                # Status & error message are already recorded in get().
                return

        thread = threading.Thread(target=_worker, name="papify-model-preload", daemon=True)
        thread.start()
        return True
