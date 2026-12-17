from __future__ import annotations

import os

from .base import BackendError, LLMBackend, LLMResult


def get_backend(name: str | None = None, **kw) -> LLMBackend:
    name = (name or os.environ.get("LLM_BACKEND") or "claude_code").lower()
    if name == "anthropic":
        from .anthropic_backend import AnthropicBackend
        return AnthropicBackend(**kw)
    if name in ("claude_code", "claude-code"):
        from .claude_code import ClaudeCodeBackend
        return ClaudeCodeBackend(**kw)
    raise BackendError(f"unknown LLM_BACKEND '{name}' (use 'anthropic' or 'claude_code')")


__all__ = ["get_backend", "LLMBackend", "LLMResult", "BackendError"]
