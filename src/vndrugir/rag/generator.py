"""Local llama.cpp generator using the preregistered Qwen decoding settings."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, cast


class LlamaGenerator:
    N_CTX = 8192
    N_THREADS = 8
    DECODING: dict[str, Any] = {
        "temperature": 0.0, "top_p": 1.0, "seed": 0, "max_tokens": 384,
    }

    def __init__(self, model_path: Path | str) -> None:
        from llama_cpp import Llama

        self._model = Llama(
            model_path=str(model_path),
            n_ctx=self.N_CTX,
            n_threads=self.N_THREADS,
            verbose=False,
        )

    def generate(self, messages: list[dict[str, str]]) -> tuple[str, float]:
        started = time.perf_counter()
        response: Any = self._model.create_chat_completion(
            messages=cast(Any, messages),
            **self.DECODING,
        )
        elapsed_ms = (time.perf_counter() - started) * 1_000
        choices = response.get("choices", [])
        if not choices:
            raise RuntimeError("llama.cpp returned no completion choices")
        message = choices[0].get("message", {})
        text = message.get("content")
        if not isinstance(text, str):
            raise RuntimeError("llama.cpp returned a non-text message")
        return text.strip(), elapsed_ms
