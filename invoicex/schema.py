"""Pydantic v2 extraction schema.  Used for LLM output, JSON files and ground truth."""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from .normalize import normalize_currency, parse_date, parse_number

Num = Annotated[float, BeforeValidator(parse_number)]
OptNum = Annotated[float | None, BeforeValidator(parse_number)]
OptDate = Annotated[date | None, BeforeValidator(parse_date)]
Currency = Annotated[str | None, BeforeValidator(normalize_currency)]


def _clean_str(v):
    if v is None:
        return None
    v = str(v).strip()
    return v or None


Str = Annotated[str | None, BeforeValidator(_clean_str)]


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Vendor(_Base):
    name: Str = None
    tax_id: Str = None
    address: Str = None


class LineItem(_Base):
    description: Str = None
    quantity: OptNum = None
    unit_price: OptNum = None
    amount: OptNum = None


class TaxLine(_Base):
    label: Str = None
    rate: OptNum = Field(default=None, description="percent, e.g. 19 for 19%")
    amount: OptNum = None


class Discount(_Base):
    label: Str = None
    amount: Annotated[float | None, BeforeValidator(lambda v: (lambda x: abs(x) if x is not None else None)(parse_number(v)))] = Field(
        default=None, description="positive number: the amount deducted")


class FieldMeta(_Base):
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    page: int | None = Field(default=None, ge=1, description="1-based page where the value was found")


class Invoice(_Base):
    document_type: Literal["invoice", "receipt", "credit_note", "other"] = "invoice"
    vendor: Vendor = Field(default_factory=Vendor)
    customer_name: Str = None
    invoice_number: Str = None
    issue_date: OptDate = None
    due_date: OptDate = None
    currency: Currency = None
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: OptNum = None
    tax_lines: list[TaxLine] = Field(default_factory=list)
    discounts: list[Discount] = Field(default_factory=list)
    total: OptNum = None
    payment_terms: Str = None
    iban: Str = None
    # per-field confidence + source page, keyed by dotted field name, e.g. "vendor.name", "total"
    field_meta: dict[str, FieldMeta] = Field(default_factory=dict)

    @property
    def tax_total(self) -> float:
        return round(sum(t.amount or 0.0 for t in self.tax_lines), 2)

    @property
    def discount_total(self) -> float:
        return round(sum(d.amount or 0.0 for d in self.discounts), 2)


# Fields for which the LLM must report confidence / page.
META_FIELDS = [
    "document_type", "vendor.name", "vendor.tax_id", "vendor.address", "invoice_number", "issue_date", "due_date",
    "currency", "line_items", "subtotal", "tax_lines", "discounts", "total", "payment_terms", "iban",
]
# Fields whose low confidence forces human review.
CRITICAL_FIELDS = ["vendor.name", "invoice_number", "issue_date", "currency", "line_items", "total"]


def json_schema() -> dict:
    return Invoice.model_json_schema()
