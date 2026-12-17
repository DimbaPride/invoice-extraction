"""Anthropic Messages API backend (bring your own API key).  Vision via base64 image blocks."""
from __future__ import annotations

import base64
import os
import time
from pathlib import Path

from .base import BackendError, LLMBackend, LLMResult

DEFAULT_MODEL = "claude-sonnet-5-5"
_MEDIA = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}


class AnthropicBackend(LLMBackend):
    name = "anthropic"

    def __init__(self, model: str | None = None, api_key: str | None = None, client=None, max_tokens: int = 8000):
        self.model = model or os.environ.get("INVOICEX_MODEL") or DEFAULT_MODEL
        self.max_tokens = max_tokens
        if client is not None:            # injected (tests)
            self.client = client
            return
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise BackendError("ANTHROPIC_API_KEY is not set (LLM_BACKEND=anthropic needs your own API key)")
        import anthropic
        self.client = anthropic.Anthropic(api_key=key)

    def complete(self, system: str, prompt: str, images: list[Path] | None = None) -> LLMResult:
        content: list[dict] = []
        for p in images or []:
            data = base64.standard_b64encode(Path(p).read_bytes()).decode()
            content.append({"type": "image", "source": {"type": "base64",
                                                        "media_type": _MEDIA.get(Path(p).suffix.lower(), "image/png"),
                                                        "data": data}})
        content.append({"type": "text", "text": prompt})
        t0 = time.perf_counter()
        try:
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=system,
                                               messages=[{"role": "user", "content": content}])
        except Exception as e:  # noqa: BLE001 - surface SDK errors uniformly
            raise BackendError(f"Anthropic API call failed: {e}") from e
        text = "".join(getattr(b, "text", "") for b in resp.content)
        usage = getattr(resp, "usage", None)
        return LLMResult(text=text, latency_s=time.perf_counter() - t0, model=self.model,
                         input_tokens=getattr(usage, "input_tokens", None),
                         output_tokens=getattr(usage, "output_tokens", None))
