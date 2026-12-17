"""Optional Google Sheets adapter (service account, via gspread).

Dry-run unless GOOGLE_SHEETS_CREDENTIALS (path to a service-account JSON) and GOOGLE_SHEET_ID are both set.
In dry-run it writes exactly what it *would* append to <out>/gsheets_dry_run.json.
NOTE: this adapter has not been run against a live Google Sheet in this repository.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from ..pipeline import DocResult
from .files import HEADER_COLS, LINE_COLS, header_rows, line_rows


class GoogleSheetsWriter:
    def __init__(self, sheet_id: str | None = None, credentials_path: str | None = None, client=None):
        self.sheet_id = sheet_id or os.environ.get("GOOGLE_SHEET_ID")
        self.credentials_path = credentials_path or os.environ.get("GOOGLE_SHEETS_CREDENTIALS")
        self._client = client
        self.dry_run = client is None and not (self.sheet_id and self.credentials_path
                                               and Path(self.credentials_path).exists())

    def _gc(self):
        if self._client is not None:
            return self._client
        import gspread
        return gspread.service_account(filename=self.credentials_path)

    def write(self, results: list[DocResult], out: Path) -> dict:
        h, l = header_rows(results), line_rows(results)
        payload = {"Invoices": [HEADER_COLS] + h, "Line items": [LINE_COLS] + l}
        if self.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            p = out / "gsheets_dry_run.json"
            p.write_text(json.dumps({"dry_run": True, "reason": "GOOGLE_SHEET_ID / GOOGLE_SHEETS_CREDENTIALS not configured",
                                     "would_append": payload}, indent=1, default=str), encoding="utf-8")
            return {"dry_run": True, "file": str(p), "rows": {k: len(v) - 1 for k, v in payload.items()}}
        sh = self._gc().open_by_key(self.sheet_id)
        for title, rows in payload.items():
            try:
                ws = sh.worksheet(title)
            except Exception:  # noqa: BLE001 - worksheet missing -> create
                ws = sh.add_worksheet(title=title, rows=1000, cols=len(rows[0]))
            if not ws.get_all_values():
                ws.append_row(rows[0])
            if len(rows) > 1:
                ws.append_rows([[("" if v is None else v) for v in r] for r in rows[1:]],
                               value_input_option="USER_ENTERED")
        return {"dry_run": False, "rows": {k: len(v) - 1 for k, v in payload.items()}}
