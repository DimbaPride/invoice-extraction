from datetime import date

import pytest

from invoicex.normalize import norm_invoice_no, norm_vendor, normalize_currency, parse_date, parse_number


@pytest.mark.parametrize("raw,exp", [
    ("1.234,56", 1234.56), ("1,234.56", 1234.56), ("$1,234.56", 1234.56), ("R$ 1.234,56", 1234.56),
    ("1 234,50 €", 1234.50), ("1\u202f234,50", 1234.50), ("12,5", 12.5), ("12.5", 12.5), ("1.234", 1234.0),
    ("0,125", 0.125), ("0.045", 0.045), ("1.234.567,89", 1234567.89), ("1,234,567.89", 1234567.89),
    ("(12.00)", -12.0), ("-45,10", -45.1), (7, 7.0), (7.25, 7.25), (None, None), ("n/a", None), ("abc", None),
])
def test_parse_number(raw, exp):
    assert parse_number(raw) == exp


@pytest.mark.parametrize("raw,exp", [
    ("2026-03-14", date(2026, 3, 14)), ("14.03.2026", date(2026, 3, 14)), ("14/03/2026", date(2026, 3, 14)),
    ("03/14/2026", date(2026, 3, 14)), ("Mar 14, 2026", date(2026, 3, 14)), ("14 March 2026", date(2026, 3, 14)),
    ("14. März 2026", date(2026, 3, 14)), ("3rd of May 2026", date(2026, 5, 3)), ("2026-03-14T10:00:00", date(2026, 3, 14)),
    ("14/03/26", date(2026, 3, 14)), ("2026-02-30", None), ("garbage", None), (None, None),
])
def test_parse_date(raw, exp):
    assert parse_date(raw) == exp


def test_ambiguous_date_follows_dayfirst_flag():
    assert parse_date("05/06/2026") == date(2026, 6, 5)
    assert parse_date("05/06/2026", dayfirst=False) == date(2026, 5, 6)


@pytest.mark.parametrize("raw,exp", [("€", "EUR"), ("R$", "BRL"), ("£", "GBP"), ("$", "USD"), ("eur", "EUR"),
                                     (" usd ", "USD"), ("US$", "USD"), ("EUR (€)", "EUR"), (None, None), ("", None)])
def test_normalize_currency(raw, exp):
    assert normalize_currency(raw) == exp


def test_vendor_and_invoice_keys_ignore_noise():
    assert norm_vendor("Brauhaus Lindner GmbH") == norm_vendor("BRAUHAUS LINDNER gmbh.")
    assert norm_vendor("Fenwick & Hale Ltd") == norm_vendor("Fenwick & Hale Limited")
    assert norm_invoice_no("INV-001 ") == norm_invoice_no("inv 001")
