from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .backends import BackendError, get_backend
from .dedup import DedupStore
from .ingest import SUPPORTED
from .pipeline import collect_files, run_batch
from .writers import GoogleSheetsWriter, write_all


def _run_once(inbox: Path, out: Path, backend, workers: int, retry: bool, gsheets: bool, processed: dict | None = None):
    files = [p for p in collect_files(inbox) if processed is None or p.name not in processed]
    if not files:
        return []
    store = DedupStore(out / ".invoicex_seen.json")

    def progress(r):
        print(f"  {r.file:28s} {r.status:9s} calls={r.llm_calls} {r.latency_s:5.1f}s "
              f"{'; '.join(r.review_reasons)[:90]}", flush=True)

    print(f"Processing {len(files)} file(s) with backend '{backend.name}' ...")
    results = run_batch(files, backend, store, workers=workers, retry=retry, progress=progress)
    if processed is not None:           # watch mode: outputs always cover everything seen so far
        processed.update({r.file: r for r in results})
        everything = list(processed.values())
    else:
        everything = results
    paths = write_all(everything, out)
    if gsheets:
        print("Google Sheets:", GoogleSheetsWriter().write(results, out))
    n = {s: sum(r.status == s for r in results) for s in ("approved", "review", "duplicate", "failed")}
    print(f"Done: {n['approved']} auto-approved, {n['review']} sent to review, {n['duplicate']} duplicates, "
          f"{n['failed']} failed. LLM calls: {sum(r.llm_calls for r in results)}")
    print(f"Outputs: {paths['xlsx']}  {paths['csv']}  {paths['json']}")
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="invoicex", description="Invoice/receipt extraction pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process every PDF/image in a folder")
    r.add_argument("inbox", type=Path)
    r.add_argument("--out", type=Path, default=Path("out"))
    r.add_argument("--backend", default=None, help="anthropic | claude_code (default: env LLM_BACKEND, else claude_code)")
    r.add_argument("--model", default=None)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--no-retry", action="store_true", help="disable the self-correction retry")
    r.add_argument("--watch", action="store_true", help="keep watching the folder for new files")
    r.add_argument("--interval", type=float, default=5.0)
    r.add_argument("--gsheets", action="store_true", help="also push rows to Google Sheets (dry-run unless configured)")
    a = ap.parse_args(argv)
    if not a.inbox.is_dir():
        print(f"inbox folder not found: {a.inbox}", file=sys.stderr)
        return 2
    try:
        backend = get_backend(a.backend, **({"model": a.model} if a.model else {}))
    except BackendError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not a.watch:
        _run_once(a.inbox, a.out, backend, a.workers, not a.no_retry, a.gsheets)
        return 0
    seen: dict = {}
    print(f"Watching {a.inbox} (Ctrl+C to stop) ...")
    try:
        while True:
            _run_once(a.inbox, a.out, backend, a.workers, not a.no_retry, a.gsheets, seen)
            time.sleep(a.interval)
    except KeyboardInterrupt:
        return 0
