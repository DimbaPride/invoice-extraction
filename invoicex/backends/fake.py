"""Deterministic fake backend for tests and offline demos of the plumbing.  Never used for the real eval."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .base import LLMBackend, LLMResult


class FakeBackend(LLMBackend):
    name = "fake"

    def __init__(self, responder: Callable[[str, str, list[Path]], str | dict] | list | dict):
        self.responder = responder
        self.calls: list[dict] = []

    def complete(self, system, prompt, images=None) -> LLMResult:
        self.calls.append({"system": system, "prompt": prompt, "images": list(images or [])})
        r = self.responder
        if callable(r):
            r = r(system, prompt, list(images or []))
        elif isinstance(r, list):
            r = r[min(len(self.calls) - 1, len(r) - 1)]
        text = r if isinstance(r, str) else json.dumps(r)
        return LLMResult(text=text, latency_s=0.001, model="fake")
