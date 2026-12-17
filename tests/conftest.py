import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GOOD = {
    "document_type": "invoice",
    "vendor": {"name": "Acme Widgets GmbH", "tax_id": "DE123456789", "address": "Main St 1, Berlin"},
    "invoice_number": "INV-001", "issue_date": "2026-03-01", "due_date": "2026-03-31", "currency": "EUR",
    "line_items": [{"description": "Widget", "quantity": 2, "unit_price": 50.0, "amount": 100.0},
                   {"description": "Gadget", "quantity": 1, "unit_price": 20.5, "amount": 20.5}],
    "subtotal": 120.5, "tax_lines": [{"label": "VAT 19%", "rate": 19, "amount": 22.9}],
    "discounts": [{"label": "Discount 10%", "amount": 12.05}], "total": 131.35,
    "payment_terms": "Net 30", "iban": "DE44 5001 0517 5407 3249 31",
    "field_meta": {"total": {"confidence": 0.98, "page": 1}, "vendor.name": {"confidence": 0.99, "page": 1}},
}


@pytest.fixture
def good():
    import copy
    return copy.deepcopy(GOOD)


def make_pdf(path: Path, lines, pages=1):
    c = canvas.Canvas(str(path), pagesize=A4)
    for p in range(pages):
        y = 800
        for ln in lines:
            c.drawString(60, y, ln)
            y -= 16
        c.showPage()
    c.save()
    return path


@pytest.fixture
def pdf_factory(tmp_path):
    def f(name="a.pdf", lines=None):
        lines = lines or ["Acme Widgets GmbH", "Invoice INV-001  Date 2026-03-01",
                          "Widget 2 x 50.00 EUR = 100.00 EUR", "Gadget 1 x 20.50 EUR = 20.50 EUR",
                          "Subtotal 120.50 EUR   VAT 19% 22.90 EUR   Total 131.35 EUR",
                          "Please pay within 30 days to the bank account shown below, thank you."]
        return make_pdf(tmp_path / name, lines)
    return f


@pytest.fixture
def image_factory(tmp_path):
    def f(name="scan.png"):
        im = Image.new("RGB", (400, 300), "white")
        ImageDraw.Draw(im).text((20, 20), "INVOICE INV-001", fill="black")
        p = tmp_path / name
        im.save(p)
        return p
    return f
