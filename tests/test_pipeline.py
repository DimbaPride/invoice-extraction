import json
import subprocess
from pathlib import Path

import pytest

from invoicex.backends import BackendError, get_backend
from invoicex.backends.anthropic_backend import AnthropicBackend
from invoicex.backends.claude_code import ClaudeCodeBackend
from invoicex.backends.fake import FakeBackend
from invoicex.dedup import DedupStore
from invoicex.ingest import prepare
from invoicex.pipeline import Extractor, parse_json, run_batch
from invoicex.cli import main as cli_main

from datetime import date
TODAY = date(2026, 12, 17)


def test_parse_json_tolerates_fences_and_prose():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_ingest_modes(pdf_factory, image_factory, tmp_path):
    p = prepare(pdf_factory(), tmp_path / "w")
    assert p.mode == "text" and "INV-001" in p.text and "PAGE 1 of 1" in p.text
    blank = pdf_factory("blank.pdf", lines=["x"])                     # almost no text -> treated as a scan
    q = prepare(blank, tmp_path / "w2")
    assert q.mode == "image" and q.images and q.images[0].exists()
    r = prepare(image_factory(), tmp_path / "w3")
    assert r.mode == "image" and len(r.images) == 1


def test_e2e_text_pdf_approved_single_call(good, pdf_factory, tmp_path):
    fake = FakeBackend(good)
    res = run_batch([pdf_factory()], fake, DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "approved" and res.llm_calls == 1 and not res.retried
    assert res.mode == "text" and "INV-001" in fake.calls[0]["prompt"] and fake.calls[0]["images"] == []
    assert res.invoice.total == 131.35


def test_e2e_retry_fixes_error_and_gets_error_list(good, pdf_factory):
    wrong = json.loads(json.dumps(good)); wrong["total"] = 150.0
    fake = FakeBackend([wrong, good])
    res = run_batch([pdf_factory()], fake, DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "approved" and res.llm_calls == 2 and res.retried
    retry_prompt = fake.calls[1]["prompt"]
    assert "total_math" not in retry_prompt and "total is 150.00" in retry_prompt and "previous answer" in retry_prompt
    assert res.invoice.total == 131.35


def test_e2e_second_failure_goes_to_review(good, pdf_factory):
    wrong = json.loads(json.dumps(good)); wrong["total"] = 150.0
    res = run_batch([pdf_factory()], FakeBackend(wrong), DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "review" and res.llm_calls == 2
    assert any("total_math" in r for r in res.review_reasons)


def test_e2e_no_retry_flag(good, pdf_factory):
    wrong = dict(good, total=150.0)
    res = run_batch([pdf_factory()], FakeBackend(wrong), DedupStore(None), workers=1, retry=False, today=TODAY)[0]
    assert res.llm_calls == 1 and res.status == "review"


def test_e2e_unparseable_then_valid(good, pdf_factory):
    res = run_batch([pdf_factory()], FakeBackend(["this is not json", good]), DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "approved" and res.llm_calls == 2


def test_e2e_low_confidence_goes_to_review(good, pdf_factory):
    good["field_meta"]["total"]["confidence"] = 0.3
    res = run_batch([pdf_factory()], FakeBackend(good), DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "review" and any("low confidence" in r for r in res.review_reasons)


def test_e2e_image_sent_as_image(good, image_factory):
    fake = FakeBackend(good)
    res = run_batch([image_factory()], fake, DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "approved" and res.mode == "image" and len(fake.calls[0]["images"]) == 1


def test_e2e_dedup_by_vendor_and_number_and_by_bytes(good, pdf_factory, tmp_path):
    a = pdf_factory("a.pdf")
    b = pdf_factory("b.pdf", lines=["Different layout text, same invoice " * 3, "INV-001 again, long enough text " * 3])
    c = tmp_path / "c.pdf"; c.write_bytes(a.read_bytes())            # byte-identical to a
    fake = FakeBackend(good)
    out = run_batch([a, b, c], fake, DedupStore(None), workers=2, today=TODAY)
    st = {r.file: (r.status, r.duplicate_of) for r in out}
    assert st["a.pdf"] == ("approved", None)
    assert st["b.pdf"] == ("duplicate", "a.pdf")           # same vendor + invoice number, different file
    assert st["c.pdf"] == ("duplicate", "a.pdf")           # identical bytes: no LLM call at all
    assert len(fake.calls) == 2


def test_backend_error_does_not_crash_batch(good, pdf_factory):
    class Boom(FakeBackend):
        def complete(self, *a, **k): raise BackendError("network down")
    res = run_batch([pdf_factory()], Boom(good), DedupStore(None), workers=1, today=TODAY)[0]
    assert res.status == "failed" and "network down" in res.error


def test_cli_end_to_end_with_fake(good, pdf_factory, tmp_path, monkeypatch):
    pdf_factory()
    monkeypatch.setattr("invoicex.cli.get_backend", lambda name=None, **kw: FakeBackend(good))
    out = tmp_path / "out"
    assert cli_main(["run", str(tmp_path), "--out", str(out), "--workers", "1"]) == 0
    assert (out / "invoices.xlsx").exists() and (out / "invoices.csv").exists() and (out / "json" / "a.json").exists()
    # second run reuses the persisted dedup store: same file name is not a duplicate of itself
    assert cli_main(["run", str(tmp_path), "--out", str(out), "--workers", "1"]) == 0


# ------------------------------------------------------------------ backends (no network, no CLI)
def test_backend_selection(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "claude_code")
    monkeypatch.setattr("shutil.which", lambda n: "/fake/claude")
    assert get_backend().name == "claude_code"
    with pytest.raises(BackendError):
        get_backend("nope")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(BackendError, match="API_KEY"):
        get_backend("anthropic")


def test_anthropic_backend_builds_vision_request(image_factory):
    class Resp:
        content = [type("B", (), {"text": '{"ok": true}'})()]
        usage = type("U", (), {"input_tokens": 11, "output_tokens": 3})()
    captured = {}
    class Msgs:
        def create(self, **kw): captured.update(kw); return Resp()
    client = type("C", (), {"messages": Msgs()})()
    b = AnthropicBackend(model="m-test", client=client)
    r = b.complete("sys", "prompt", [image_factory()])
    assert r.text == '{"ok": true}' and r.input_tokens == 11 and r.model == "m-test"
    blocks = captured["messages"][0]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["type"] == "base64"
    assert blocks[0]["source"]["media_type"] == "image/png" and blocks[-1] == {"type": "text", "text": "prompt"}
    assert captured["system"] == "sys" and captured["model"] == "m-test"


def test_claude_code_backend_command(image_factory, monkeypatch):
    seen = {}
    def fake_run(cmd, input, **kw):
        seen.update(cmd=cmd, input=input, cwd=kw["cwd"])
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"result": '{"a":1}', "is_error": False,
                                           "total_cost_usd": 0.01, "usage": {"input_tokens": 5, "output_tokens": 2},
                                           "modelUsage": {"some-model": {}}}), "")
    monkeypatch.setattr(subprocess, "run", fake_run)
    b = ClaudeCodeBackend(binary="claude")
    r = b.complete("SYS", "PROMPT", [image_factory()])
    cmd = seen["cmd"]
    assert cmd[:3] == ["claude", "-p", "--output-format"] and "json" in cmd
    assert cmd[cmd.index("--tools") + 1] == "Read" and cmd[cmd.index("--allowedTools") + 1] == "Read"
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert "page_1.png" in seen["input"] and "PROMPT" in seen["input"]       # absolute path referenced in prompt
    assert r.text == '{"a":1}' and r.cost_usd == 0.01 and r.model == "some-model"
    r = b.complete("SYS", "PROMPT", [])
    assert seen["cmd"][seen["cmd"].index("--tools") + 1] == ""                # text-only: no tools at all


def test_claude_code_backend_surfaces_errors(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, input, **kw: subprocess.CompletedProcess(
        cmd, 1, json.dumps({"is_error": True, "result": "Not logged in"}), ""))
    with pytest.raises(BackendError, match="Not logged in"):
        ClaudeCodeBackend(binary="claude").complete("s", "p")
