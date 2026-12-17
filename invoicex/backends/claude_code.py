"""Backend that drives the locally installed Claude Code CLI headless (`claude -p`).

Uses the user's own Claude Code login, so no API key is needed.  Images work because the CLI's
Read tool can open image files: we copy page images into a throw-away working directory, allow
only the Read tool, and reference the absolute paths in the prompt.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

from .base import BackendError, LLMBackend, LLMResult


class ClaudeCodeBackend(LLMBackend):
    name = "claude_code"

    def __init__(self, model: str | None = None, binary: str | None = None, timeout: int = 420):
        self.model = model or os.environ.get("INVOICEX_MODEL")  # None -> CLI default model
        self.binary = binary or os.environ.get("INVOICEX_CLAUDE_BIN") or shutil.which("claude")
        self.timeout = timeout
        if not self.binary:
            raise BackendError("`claude` CLI not found on PATH (install Claude Code or set INVOICEX_CLAUDE_BIN)")

    def complete(self, system: str, prompt: str, images: list[Path] | None = None) -> LLMResult:
        images = images or []
        work = Path(tempfile.mkdtemp(prefix="invoicex_cc_"))   # cwd: no CLAUDE.md, no project settings
        try:
            paths = []
            for i, p in enumerate(images, 1):
                dst = work / f"page_{i}{Path(p).suffix.lower()}"
                shutil.copy(p, dst)
                paths.append(dst.resolve())
            if paths:
                listing = "\n".join(f"- {p}" for p in paths)
                prompt = (f"The document to extract is provided as {len(paths)} page image file(s). Use the Read tool "
                          f"to view every one of them (page order as listed) before answering:\n{listing}\n\n{prompt}")
            cmd = [self.binary, "-p", "--output-format", "json", "--no-session-persistence", "--strict-mcp-config",
                   "--disable-slash-commands", "--setting-sources", "", "--system-prompt", system,
                   "--add-dir", str(work)]
            cmd += ["--tools", "Read", "--allowedTools", "Read"] if paths else ["--tools", ""]
            if self.model:
                cmd += ["--model", self.model]
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                                      cwd=work, timeout=self.timeout)
            except subprocess.TimeoutExpired as e:
                raise BackendError(f"claude CLI timed out after {self.timeout}s") from e
            dt = time.perf_counter() - t0
            if proc.returncode != 0 and not proc.stdout.strip():
                raise BackendError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()[:500]}")
            try:
                data = json.loads(proc.stdout)
            except json.JSONDecodeError as e:
                raise BackendError(f"claude CLI returned non-JSON output: {proc.stdout[:300]!r}") from e
            if data.get("is_error"):
                raise BackendError(f"claude CLI error: {str(data.get('result'))[:500]}")
            usage = data.get("usage") or {}
            models = list((data.get("modelUsage") or {}).keys())
            return LLMResult(
                text=data.get("result") or "", latency_s=dt, model=models[0] if models else self.model,
                input_tokens=(usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0)
                + (usage.get("cache_read_input_tokens") or 0),
                output_tokens=usage.get("output_tokens"), cost_usd=data.get("total_cost_usd"),
                meta={"num_turns": data.get("num_turns"), "images": len(paths), "session": str(uuid.uuid4())[:8]})
        finally:
            shutil.rmtree(work, ignore_errors=True)
