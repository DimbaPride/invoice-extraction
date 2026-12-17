import json
from datetime import date

import pytest
from pydantic import ValidationError

from invoicex.schema import Invoice


def test_roundtrip_and_types(good):
    inv = Invoice.model_validate(good)
    assert inv.issue_date == date(2026, 3, 1)
    assert inv.vendor.name == "Acme Widgets GmbH"
    assert inv.tax_total == 22.9 and inv.discount_total == 12.05
    assert inv.field_meta["total"].confidence == 0.98 and inv.field_meta["total"].page == 1
    again = Invoice.model_validate(json.loads(inv.model_dump_json()))
    assert again == inv


def test_lenient_inputs_are_normalised(good):
    good.update(issue_date="01.03.2026", currency="€", subtotal="1.234,56", total="R$ 1.500,00")
    good["discounts"] = [{"label": "d", "amount": "-12,05"}]
    good["line_items"][0]["unit_price"] = "50,00"
    inv = Invoice.model_validate(good)
    assert inv.issue_date == date(2026, 3, 1) and inv.currency == "EUR"
    assert inv.subtotal == 1234.56 and inv.total == 1500.0
    assert inv.discounts[0].amount == 12.05           # discounts are always positive
    assert inv.line_items[0].unit_price == 50.0


def test_unknown_keys_ignored_and_empty_is_valid():
    inv = Invoice.model_validate({"foo": 1, "vendor": {"name": "  "}})
    assert inv.vendor.name is None and inv.line_items == []


def test_confidence_bounds(good):
    good["field_meta"]["total"]["confidence"] = 1.5
    with pytest.raises(ValidationError):
        Invoice.model_validate(good)


def test_document_type_enum(good):
    good["document_type"] = "banana"
    with pytest.raises(ValidationError):
        Invoice.model_validate(good)
