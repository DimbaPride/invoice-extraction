from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LLMResult:
    text: str
    latency_s: float
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None      # as reported by the backend (claude_code: CLI total_cost_usd)
    meta: dict = field(default_factory=dict)


class BackendError(RuntimeError):
    pass


class LLMBackend(ABC):
    name = "base"
    supports_images = True

    @abstractmethod
    def complete(self, system: str, prompt: str, images: list[Path] | None = None) -> LLMResult:
        """Send one request.  `images` are page images (PNG/JPEG) that belong to the prompt."""
