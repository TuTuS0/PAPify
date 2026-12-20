"""Thread-safe lazy cache for a single PAPifyPipeline instance."""

from __future__ import annotations

import threading
from typing import Any


class PipelineCache:
    """Cache one PAPifyPipeline instance keyed by model and memory configuration."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._key: tuple[str, bool, bool | None, str | None] | None = None
        self._pipeline: Any = None

    def get(
        self,
        model_id: str,
        *,
        use_t5: bool = False,
        low_vram: bool | None = None,
        device: str | None = None,
        hf_token: str | None = None,
    ) -> Any:
        key = (model_id, bool(use_t5), None if low_vram is None else bool(low_vram), device)
        with self._lock:
            if self._pipeline is not None and self._key == key:
                return self._pipeline
            if self._pipeline is not None:
                from papify.utils.vram import flush_vram

                self._pipeline = None
                self._key = None
                flush_vram()

            from papify.core.pipeline import PAPifyPipeline

            self._pipeline = PAPifyPipeline.from_pretrained(
                model_id=model_id,
                device=device,
                low_vram=low_vram,
                use_t5=use_t5,
                hf_token=hf_token,
            )
            self._key = key
            return self._pipeline
