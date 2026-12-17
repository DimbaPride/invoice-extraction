"""JSON (one per document), CSV and XLSX writers."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from ..pipeline import DocResult

HEADER_COLS = ["file", "status", "document_type", "vendor_name", "vendor_tax_id", "vendor_address", "customer_name",
               "invoice_number", "issue_date", "due_date", "currency", "subtotal", "tax_total", "discount_total", "total",
               "payment_terms", "iban", "line_item_count", "min_confidence", "review_reasons"]
LINE_COLS = ["file", "invoice_number", "vendor_name", "line_no", "description", "quantity", "unit_price", "amount",
             "currency"]
REVIEW_COLS = ["file", "status", "vendor_name", "invoice_number", "total", "currency", "reasons"]


def header_rows(results: list[DocResult]) -> list[list]:
    rows = []
    for r in results:
        if r.status == "duplicate" or r.invoice is None:
            continue
        i = r.invoice
        confs = [m.confidence for m in i.field_meta.values()]
        rows.append([r.file, r.status, i.document_type, i.vendor.name, i.vendor.tax_id, i.vendor.address,
                     i.customer_name, i.invoice_number, i.issue_date.isoformat() if i.issue_date else None,
                     i.due_date.isoformat() if i.due_date else None, i.currency, i.subtotal, i.tax_total,
                     i.discount_total, i.total, i.payment_terms, i.iban, len(i.line_items),
                     round(min(confs), 2) if confs else None, " | ".join(r.review_reasons) or None])
    return rows


def line_rows(results: list[DocResult]) -> list[list]:
    rows = []
    for r in results:
        if r.status == "duplicate" or r.invoice is None:
            continue
        i = r.invoice
        for n, it in enumerate(i.line_items, 1):
            rows.append([r.file, i.invoice_number, i.vendor.name, n, it.description, it.quantity, it.unit_price,
                         it.amount, i.currency])
    return rows


def review_rows(results: list[DocResult]) -> list[list]:
    rows = []
    for r in results:
        if r.status in ("review", "duplicate", "failed"):
            i = r.invoice
            rows.append([r.file, r.status, i.vendor.name if i else None, i.invoice_number if i else None,
                         i.total if i else None, i.currency if i else None,
                         " | ".join(r.review_reasons) or r.error])
    return rows


def _csv(path: Path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:    # BOM so Excel opens UTF-8 correctly
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def _sheet(ws, cols, rows, money_cols=(), review_status_col: int | None = None):
    ws.append(cols)
    for row in rows:
        ws.append(row)
    fill = PatternFill("solid", fgColor="1F3A5F")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = fill
        c.alignment = Alignment(vertical="center")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for j, col in enumerate(cols, 1):
        width = max([len(str(col))] + [len(str(r[j - 1])) for r in rows if r[j - 1] is not None] or [8])
        ws.column_dimensions[get_column_letter(j)].width = min(max(width + 2, 10), 60)
        if col in money_cols:
            for r in range(2, len(rows) + 2):
                ws.cell(r, j).number_format = "#,##0.00"
    if review_status_col:
        yellow = PatternFill("solid", fgColor="FFF2CC")
        for r in range(2, len(rows) + 2):
            if ws.cell(r, review_status_col).value == "review":
                for c in ws[r]:
                    c.fill = yellow


def write_all(results: list[DocResult], out: Path) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    (out / "json").mkdir(exist_ok=True)
    for r in results:
        (out / "json" / f"{Path(r.file).stem}.json").write_text(
            json.dumps(r.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    h, l, rv = header_rows(results), line_rows(results), review_rows(results)
    _csv(out / "invoices.csv", HEADER_COLS, h)
    _csv(out / "line_items.csv", LINE_COLS, l)
    _csv(out / "review_queue.csv", REVIEW_COLS, rv)
    wb = Workbook()
    ws = wb.active
    ws.title = "Invoices"
    _sheet(ws, HEADER_COLS, h, money_cols={"subtotal", "tax_total", "discount_total", "total"},
           review_status_col=HEADER_COLS.index("status") + 1)
    _sheet(wb.create_sheet("Line items"), LINE_COLS, l, money_cols={"unit_price", "amount"})
    _sheet(wb.create_sheet("Review queue"), REVIEW_COLS, rv, money_cols={"total"})
    wb.save(out / "invoices.xlsx")
    return {"csv": out / "invoices.csv", "xlsx": out / "invoices.xlsx", "json": out / "json"}
