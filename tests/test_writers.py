import csv
import json

from openpyxl import load_workbook

from invoicex.pipeline import DocResult
from invoicex.schema import Invoice
from invoicex.validate import validate
from invoicex.writers import GoogleSheetsWriter, write_all


def _results(good):
    inv = Invoice.model_validate(good)
    ok = DocResult(file="a.pdf", status="approved", invoice=inv, mode="text", pages=1, llm_calls=1)
    bad_inv = Invoice.model_validate({**good, "invoice_number": "INV-002", "total": 999})
    rv = DocResult(file="b.pdf", status="review", invoice=bad_inv, issues=validate(bad_inv),
                   review_reasons=["total_math: wrong"], llm_calls=2, retried=True)
    dup = DocResult(file="c.pdf", status="duplicate", duplicate_of="a.pdf", review_reasons=["same vendor + invoice number"])
    return [ok, rv, dup]


def test_files_written(good, tmp_path):
    write_all(_results(good), tmp_path)
    rows = list(csv.DictReader(open(tmp_path / "invoices.csv", encoding="utf-8-sig")))
    assert [r["file"] for r in rows] == ["a.pdf", "b.pdf"]            # duplicates excluded
    assert rows[0]["total"] == "131.35" and rows[0]["tax_total"] == "22.9" and rows[0]["currency"] == "EUR"
    assert rows[1]["status"] == "review"
    lines = list(csv.DictReader(open(tmp_path / "line_items.csv", encoding="utf-8-sig")))
    assert len(lines) == 4 and lines[0]["description"] == "Widget"
    j = json.loads((tmp_path / "json" / "a.json").read_text(encoding="utf-8"))
    assert j["status"] == "approved" and j["extraction"]["total"] == 131.35 and j["meta"]["llm_calls"] == 1
    assert (tmp_path / "json" / "c.json").exists()


def test_xlsx_sheets(good, tmp_path):
    write_all(_results(good), tmp_path)
    wb = load_workbook(tmp_path / "invoices.xlsx")
    assert wb.sheetnames == ["Invoices", "Line items", "Review queue"]
    ws = wb["Invoices"]
    assert ws["A1"].value == "file" and ws.freeze_panes == "A2" and ws.max_row == 3
    assert ws.cell(2, 15).value == 131.35 and ws.cell(2, 15).number_format == "#,##0.00"
    assert wb["Line items"].max_row == 5
    rq = wb["Review queue"]
    assert [rq.cell(r, 1).value for r in (2, 3)] == ["b.pdf", "c.pdf"]


def test_gsheets_dry_run_without_credentials(good, tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_SHEET_ID", raising=False)
    monkeypatch.delenv("GOOGLE_SHEETS_CREDENTIALS", raising=False)
    w = GoogleSheetsWriter()
    assert w.dry_run
    r = w.write(_results(good), tmp_path)
    assert r["dry_run"] and r["rows"] == {"Invoices": 2, "Line items": 4}
    assert json.loads((tmp_path / "gsheets_dry_run.json").read_text())["dry_run"] is True


def test_gsheets_with_fake_client(good, tmp_path):
    class WS:
        def __init__(self): self.rows = []
        def get_all_values(self): return self.rows
        def append_row(self, r): self.rows.append(r)
        def append_rows(self, rs, value_input_option=None): self.rows.extend(rs)
    class SH:
        def __init__(self): self.ws = {}
        def worksheet(self, t):
            if t not in self.ws: raise KeyError(t)
            return self.ws[t]
        def add_worksheet(self, title, rows, cols): self.ws[title] = WS(); return self.ws[title]
    class GC:
        def __init__(self): self.sh = SH()
        def open_by_key(self, k): return self.sh
    gc = GC()
    w = GoogleSheetsWriter(sheet_id="x", credentials_path="y", client=gc)
    assert not w.dry_run
    w.write(_results(good), tmp_path)
    assert len(gc.sh.ws["Invoices"].rows) == 3 and len(gc.sh.ws["Line items"].rows) == 5
