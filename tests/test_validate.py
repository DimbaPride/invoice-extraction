from datetime import date

from invoicex.schema import Invoice
from invoicex.validate import currencies_in_text, iban_ok, low_confidence_fields, validate

TODAY = date(2026, 12, 17)


def codes(inv, text=None, sev="error"):
    return {i.code for i in validate(inv, text, TODAY) if i.severity == sev}


def test_good_invoice_passes(good):
    assert validate(Invoice.model_validate(good), None, TODAY) == []


def test_line_items_must_sum_to_subtotal(good):
    good["subtotal"] = 130.5
    assert "items_vs_subtotal" in codes(Invoice.model_validate(good))


def test_total_math(good):
    good["total"] = 140.0
    assert "total_math" in codes(Invoice.model_validate(good))


def test_total_math_tolerates_rounding(good):
    good["total"] = 131.36
    assert codes(Invoice.model_validate(good)) == set()


def test_line_math(good):
    good["line_items"][0]["unit_price"] = 55.0
    assert "line_math" in codes(Invoice.model_validate(good))


def test_tiny_unit_price_rounding_is_ok(good):
    good["line_items"] = [{"description": "x", "quantity": 7523, "unit_price": 0.045, "amount": 338.54}]
    good.update(subtotal=338.54, tax_lines=[], discounts=[], total=338.54)
    assert codes(Invoice.model_validate(good)) == set()


def test_missing_fields_flagged(good):
    for k in ("invoice_number", "issue_date", "total", "currency"):
        g = dict(good)
        g[k] = None
        assert "missing_field" in codes(Invoice.model_validate(g)), k
    good["line_items"] = []
    assert "missing_field" in codes(Invoice.model_validate(good))


def test_date_sanity(good):
    good["issue_date"] = "2027-06-01"
    assert "date_future" in codes(Invoice.model_validate(good))
    good["issue_date"], good["due_date"] = "2026-03-10", "2026-03-01"
    assert "due_before_issue" in codes(Invoice.model_validate(good))
    good["issue_date"] = "1985-01-01"
    assert "date_implausible" in codes(Invoice.model_validate(good))


def test_currency_checks(good):
    good["currency"] = "XXX"
    assert "currency_invalid" in codes(Invoice.model_validate(good))
    good["currency"] = "EUR"
    assert "currency_mismatch" in codes(Invoice.model_validate(good), text="Total 131.35 $")
    assert codes(Invoice.model_validate(good), text="Total 131,35 €") == set()
    assert codes(Invoice.model_validate(good), text="no currency marks at all") == set()


def test_currency_symbol_detection():
    assert currencies_in_text("R$ 10,00") == {"BRL"}           # R$ must not count as a dollar
    assert "USD" in currencies_in_text("$5") and "EUR" not in currencies_in_text("$5")
    assert currencies_in_text("Total GBP 5 and EUR 4") == {"GBP", "EUR"}


def test_iban_checksum(good):
    assert iban_ok("DE44 5001 0517 5407 3249 31") and iban_ok("GB29NWBK60161331926819")
    assert not iban_ok("DE44 5001 0517 5407 3249 32")
    good["iban"] = "DE44 5001 0517 5407 3249 32"
    assert "iban_checksum" in codes(Invoice.model_validate(good))


def test_subtotal_missing_is_warning_and_total_still_checked(good):
    good["subtotal"] = None
    inv = Invoice.model_validate(good)
    assert "subtotal_missing" in codes(inv, sev="warning") and codes(inv) == set()
    good["total"] = 999
    assert "total_math" in codes(Invoice.model_validate(good))


def test_tax_rate_warning(good):
    good["tax_lines"][0]["rate"] = 7
    assert "tax_rate" in codes(Invoice.model_validate(good), sev="warning")


def test_low_confidence(good):
    good["field_meta"]["total"]["confidence"] = 0.4
    assert low_confidence_fields(Invoice.model_validate(good)) == ["total (0.40)"]
