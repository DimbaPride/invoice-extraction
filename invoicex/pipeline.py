"""End-to-end pipeline: ingest -> LLM -> normalise -> validate -> (retry once) -> dedup -> decision."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from . import prompts
from .backends import BackendError, LLMBackend
from .dedup import DedupStore, doc_key, file_hash
from .ingest import SUPPORTED, Prepared, prepare
from .schema import Invoice
from .validate import Issue, low_confidence_fields, validate


@dataclass
class DocResult:
    file: str
    status: str                                  # approved | review | duplicate | failed
    invoice: Invoice | None = None
    issues: list[Issue] = field(default_factory=list)
    review_reasons: list[str] = field(default_factory=list)
    duplicate_of: str | None = None
    mode: str = ""                               # text | image
    pages: int = 0
    llm_calls: int = 0
    retried: bool = False
    latency_s: float = 0.0
    cost_usd: float = 0.0
    model: str | None = None
    error: str | None = None
    raw_responses: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "file": self.file, "status": self.status, "duplicate_of": self.duplicate_of,
            "review_reasons": self.review_reasons,
            "issues": [i.as_dict() for i in self.issues],
            "extraction": json.loads(self.invoice.model_dump_json()) if self.invoice else None,
            "meta": {"input_mode": self.mode, "pages": self.pages, "llm_calls": self.llm_calls, "retried": self.retried,
                     "latency_s": round(self.latency_s, 2), "cost_usd_reported_by_backend": round(self.cost_usd, 4),
                     "model": self.model, "error": self.error},
        }


def parse_json(text: str) -> dict:
    """Pull the first JSON object out of a model answer (tolerates fences / stray prose)."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("no JSON object found in model output")
        v = json.loads(t[a:b + 1])
    if not isinstance(v, dict):
        raise ValueError("model output is not a JSON object")
    return v


class Extractor:
    def __init__(self, backend: LLMBackend, workdir: Path | None = None, retry: bool = True,
                 today: date | None = None):
        self.backend = backend
        self.retry = retry
        self.today = today
        self._own_work = workdir is None
        self.workdir = workdir or Path(tempfile.mkdtemp(prefix="invoicex_work_"))

    # ---- one LLM round: call -> parse -> pydantic
    def _round(self, res: DocResult, prompt: str, images: list[Path]) -> tuple[Invoice | None, list[Issue], str]:
        r = self.backend.complete(prompts.SYSTEM, prompt, images)
        res.llm_calls += 1
        res.latency_s += r.latency_s
        res.cost_usd += r.cost_usd or 0.0
        res.model = r.model or res.model
        res.raw_responses.append(r.text)
        try:
            inv = Invoice.model_validate(parse_json(r.text))
        except (ValueError, ValidationError) as e:
            return None, [Issue("unparseable", f"answer was not valid schema JSON: {str(e)[:300]}")], r.text
        return inv, [], r.text

    def extract_file(self, path: Path) -> DocResult:
        res = DocResult(file=path.name, status="failed")
        sub = self.workdir / re.sub(r"\W", "_", path.name)
        try:
            prep: Prepared = prepare(path, sub)
        except Exception as e:  # noqa: BLE001
            res.error = f"ingest failed: {e}"
            res.review_reasons = [res.error]
            return res
        res.mode, res.pages = prep.mode, prep.pages
        base = prompts.build_prompt(prep.text, len(prep.images), prep.pages)
        try:
            inv, bad, raw = self._round(res, base, prep.images)
            issues = bad or validate(inv, prep.text, self.today)
            errors = [i for i in issues if i.severity == "error"]
            if errors and self.retry:
                res.retried = True
                prev = json.dumps(parse_json(raw), ensure_ascii=False) if inv else raw[:4000]
                inv2, bad2, raw2 = self._round(res, prompts.build_retry_prompt(base, prev, [i.message for i in errors]),
                                               prep.images)
                if inv2 is not None:
                    inv, issues = inv2, validate(inv2, prep.text, self.today)
                else:
                    issues = issues + bad2
        except BackendError as e:
            res.error = str(e)
            res.review_reasons = [f"LLM backend error: {e}"]
            return res
        res.invoice, res.issues = inv, issues
        errors = [i for i in issues if i.severity == "error"]
        reasons = [f"{i.code}: {i.message}" for i in errors]
        if inv is not None:
            lc = low_confidence_fields(inv)
            if lc:
                reasons.append("low confidence on " + ", ".join(lc))
        res.review_reasons = reasons
        res.status = "review" if reasons else "approved"
        return res

    def close(self):
        if self._own_work:
            shutil.rmtree(self.workdir, ignore_errors=True)


def collect_files(inbox: Path) -> list[Path]:
    files = [p for p in sorted(inbox.iterdir()) if p.is_file() and p.suffix.lower() in SUPPORTED]
    return files


def run_batch(files: list[Path], backend: LLMBackend, dedup: DedupStore, workers: int = 4, retry: bool = True,
              workdir: Path | None = None, today: date | None = None, progress=None) -> list[DocResult]:
    """Extract in parallel, then apply dedup sequentially in file-name order (deterministic)."""
    ex = Extractor(backend, workdir, retry, today)
    todo: list[Path] = []
    results: dict[str, DocResult] = {}
    hashes = {p.name: file_hash(p) for p in files}
    # exact byte-duplicates never reach the LLM
    first_by_hash: dict[str, str] = {}
    for p in files:
        h = hashes[p.name]
        prev = dedup.seen_hash(h) or first_by_hash.get(h)
        if prev and prev != p.name:
            results[p.name] = DocResult(file=p.name, status="duplicate", duplicate_of=prev,
                                        review_reasons=[f"byte-identical to {prev}"])
        else:
            first_by_hash[h] = p.name
            todo.append(p)

    def work(p: Path) -> DocResult:
        r = ex.extract_file(p)
        if progress:
            progress(r)
        return r

    try:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for r in pool.map(work, todo):
                results[r.file] = r
    finally:
        ex.close()
    for p in files:                       # deterministic order for key-based dedup
        r = results[p.name]
        dedup.register_hash(hashes[p.name], r.duplicate_of or p.name)
        if r.status == "duplicate" or r.invoice is None:
            continue
        key = doc_key(r.invoice.vendor.name, r.invoice.invoice_number)
        orig = dedup.check_and_register(key, p.name)
        if orig:
            r.status, r.duplicate_of = "duplicate", orig
            r.review_reasons = [f"same vendor + invoice number as {orig}"]
    dedup.save()
    return [results[p.name] for p in files]
