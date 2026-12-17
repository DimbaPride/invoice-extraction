from __future__ import annotations

import json

from .schema import META_FIELDS

SYSTEM = ("You are a meticulous accounts-payable data-entry specialist. You extract structured data from invoices "
          "and receipts exactly as printed and answer with a single JSON object and nothing else.")

_EXAMPLE = {
    "document_type": "invoice | receipt | credit_note | other",
    "vendor": {"name": "string (the seller / issuer, not the customer)", "tax_id": "VAT / EIN / CNPJ / NIF as printed or null",
               "address": "single line, comma separated, or null"},
    "customer_name": "string or null",
    "invoice_number": "string as printed (receipt/cupom number for receipts)",
    "issue_date": "YYYY-MM-DD", "due_date": "YYYY-MM-DD or null",
    "currency": "ISO 4217 code, e.g. EUR, USD, GBP, BRL",
    "line_items": [{"description": "string", "quantity": 1, "unit_price": 0.0, "amount": 0.0}],
    "subtotal": "number (net total before tax, after line items) or null",
    "tax_lines": [{"label": "string as printed", "rate": "percent number or null", "amount": 0.0}],
    "discounts": [{"label": "string", "amount": "positive number deducted"}],
    "total": "number: the final amount payable",
    "payment_terms": "string or null", "iban": "string or null",
    "field_meta": {"<field name>": {"confidence": "0.0-1.0", "page": "1-based page number"}},
}

RULES = f"""Return ONE JSON object with exactly this shape:
{json.dumps(_EXAMPLE, indent=1, ensure_ascii=False)}

Rules:
- Copy values as printed. Do NOT calculate, correct or guess numbers; if the document is internally inconsistent, report what is printed.
- Numbers are JSON numbers with '.' as decimal separator and no thousands separators (the document may print 1.234,56 -> 1234.56).
- Dates are ISO YYYY-MM-DD. Numeric dates like 12/01/2026 follow the document's locale (day-first for European, UK and Brazilian documents, month-first for US documents).
- Discount amounts are positive numbers. Tax rates are percentages (19 means 19%).
- Use null for anything absent. Never invent values.
- field_meta: give a confidence (0-1) and the source page for each of: {", ".join(META_FIELDS)}. Lower the confidence for anything blurry, handwritten, cut off or ambiguous.
- Output the JSON object only: no prose, no markdown fences."""


def build_prompt(text: str | None, n_images: int, n_pages: int) -> str:
    head = RULES + "\n\n"
    if text is not None:
        return head + f"The document has {n_pages} page(s). Its text layer (layout preserved) follows.\n\n{text}"
    return head + f"The document has {n_pages} page(s); it is supplied as {n_images} image(s)."


def build_retry_prompt(base_prompt: str, previous_json: str, issues: list[str]) -> str:
    bullets = "\n".join(f"- {m}" for m in issues)
    return (base_prompt + "\n\n---\nYour previous answer was:\n" + previous_json +
            "\n\nAutomatic validation of that answer found these problems:\n" + bullets +
            "\n\nRe-read the document carefully. Fix any value you misread. If the printed document itself really is "
            "inconsistent, keep the printed values and lower the confidence of the affected fields. "
            "Return the full corrected JSON object only.")
