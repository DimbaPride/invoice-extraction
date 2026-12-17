"""Deterministic checks run on every extraction.  No LLM involved."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date, timedelta

from .normalize import ISO_CURRENCIES, SYMBOL_COMPAT
from .schema import CRITICAL_FIELDS, Invoice

ABS_TOL = 0.02          # currency units: rounding differences between lines are expected
REL_TOL = 0.0005        # plus 0.05% for large amounts
MIN_CONFIDENCE = 0.70   # a critical field below this goes to human review


@dataclass
class Issue:
    code: str
    message: str
    severity: str = "error"      # "error" -> retry / review ; "warning" -> noted only
    field: str | None = None

    def as_dict(self):
        return asdict(self)


def _tol(x: float) -> float:
    return ABS_TOL + REL_TOL * abs(x)


def iban_ok(iban: str) -> bool:
    s = re.sub(r"\s+", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{10,30}", s):
        return False
    r = s[4:] + s[:4]
    n = "".join(str(int(c, 36)) for c in r)
    return int(n) % 97 == 1


def currencies_in_text(text: str) -> set[str]:
    """Currency indicators visible in the text layer, as sets of compatible ISO codes (flattened)."""
    found: set[str] = set()
    t = text
    if "R$" in t:
        found |= SYMBOL_COMPAT["R$"]
        t = t.replace("R$", " ")
    if "€" in t:
        found |= SYMBOL_COMPAT["€"]
    if "£" in t:
        found |= SYMBOL_COMPAT["£"]
    if "$" in t:
        found |= SYMBOL_COMPAT["$"]
    for code in re.findall(r"\b([A-Z]{3})\b", t):
        if code in ISO_CURRENCIES:
            found.add(code)
    return found


def validate(inv: Invoice, text: str | None = None, today: date | None = None) -> list[Issue]:
    today = today or date.today()
    out: list[Issue] = []
    E = lambda code, msg, field=None: out.append(Issue(code, msg, "error", field))      # noqa: E731
    W = lambda code, msg, field=None: out.append(Issue(code, msg, "warning", field))    # noqa: E731

    # --- completeness
    if not inv.vendor.name:
        E("missing_field", "vendor.name is missing", "vendor.name")
    if not inv.invoice_number:
        E("missing_field", "invoice_number is missing", "invoice_number")
    if not inv.issue_date:
        E("missing_field", "issue_date is missing or unparseable", "issue_date")
    if inv.total is None:
        E("missing_field", "total is missing", "total")
    if not inv.line_items:
        E("missing_field", "no line_items extracted", "line_items")
    if inv.currency is None:
        E("missing_field", "currency is missing", "currency")

    # --- currency
    if inv.currency is not None:
        if inv.currency not in ISO_CURRENCIES:
            E("currency_invalid", f"currency '{inv.currency}' is not a supported ISO 4217 code", "currency")
        elif text:
            seen = currencies_in_text(text)
            if seen and inv.currency not in seen:
                E("currency_mismatch",
                  f"currency '{inv.currency}' not supported by the document text, which shows {sorted(seen)}", "currency")

    # --- line items
    items_sum = 0.0
    for i, it in enumerate(inv.line_items, 1):
        if it.amount is None:
            E("line_missing_amount", f"line item {i} ('{it.description}') has no amount", f"line_items[{i}]")
            continue
        items_sum += it.amount
        if it.quantity is not None and it.unit_price is not None:
            exp = it.quantity * it.unit_price
            if abs(exp - it.amount) > _tol(it.amount):
                E("line_math", f"line item {i} ('{it.description}'): quantity {it.quantity} x unit_price "
                               f"{it.unit_price} = {exp:.2f}, but amount is {it.amount:.2f}", f"line_items[{i}]")
    items_sum = round(items_sum, 2)

    # --- subtotal / total arithmetic
    base = inv.subtotal
    if inv.subtotal is not None and inv.line_items:
        if abs(items_sum - inv.subtotal) > _tol(inv.subtotal):
            E("items_vs_subtotal", f"line items sum to {items_sum:.2f} but subtotal is {inv.subtotal:.2f}", "subtotal")
    elif inv.subtotal is None and inv.line_items:
        W("subtotal_missing", f"subtotal missing; using line item sum {items_sum:.2f}", "subtotal")
        base = items_sum
    if base is not None and inv.total is not None:
        expected = round(base - inv.discount_total + inv.tax_total, 2)
        if abs(expected - inv.total) > _tol(inv.total):
            E("total_math", f"subtotal {base:.2f} - discounts {inv.discount_total:.2f} + tax {inv.tax_total:.2f} = "
                            f"{expected:.2f}, but total is {inv.total:.2f}", "total")
    if inv.total is not None and inv.total <= 0 and inv.document_type != "credit_note":
        E("total_not_positive", f"total {inv.total} is not positive", "total")

    # --- tax-rate plausibility (single tax line only; mixed rates cannot be checked from totals)
    if len(inv.tax_lines) == 1 and base is not None:
        t = inv.tax_lines[0]
        if t.rate is not None and t.amount is not None:
            net = base - inv.discount_total
            if abs(net * t.rate / 100 - t.amount) > _tol(t.amount) + 0.01 \
                    and abs(base * t.rate / 100 - t.amount) > _tol(t.amount) + 0.01:
                W("tax_rate", f"tax {t.amount:.2f} is not {t.rate}% of {net:.2f}", "tax_lines")

    # --- dates
    if inv.issue_date:
        if inv.issue_date > today + timedelta(days=2):
            E("date_future", f"issue_date {inv.issue_date} is in the future", "issue_date")
        elif inv.issue_date < date(2000, 1, 1):
            E("date_implausible", f"issue_date {inv.issue_date} is before 2000", "issue_date")
    if inv.issue_date and inv.due_date:
        if inv.due_date < inv.issue_date:
            E("due_before_issue", f"due_date {inv.due_date} is before issue_date {inv.issue_date}", "due_date")
        elif (inv.due_date - inv.issue_date).days > 365:
            W("due_far", "due date is more than a year after the issue date", "due_date")

    # --- IBAN checksum
    if inv.iban and not iban_ok(inv.iban):
        E("iban_checksum", f"IBAN '{inv.iban}' fails the mod-97 checksum (misread digit?)", "iban")
    return out


def low_confidence_fields(inv: Invoice, threshold: float = MIN_CONFIDENCE) -> list[str]:
    bad = []
    for f in CRITICAL_FIELDS:
        m = inv.field_meta.get(f)
        if m is not None and m.confidence < threshold:
            bad.append(f"{f} ({m.confidence:.2f})")
    return bad
