"""Deterministic normalisation helpers: numbers, dates, currencies, names.

The LLM is asked for clean values, but real models (and real documents) still
produce "1.234,56", "14 March 2026" or "R$" now and then.  Everything that
reaches the schema passes through these functions first.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime

CURRENCY_SYMBOLS = {"€": "EUR", "£": "GBP", "R$": "BRL", "US$": "USD", "$": "USD", "¥": "JPY", "CHF": "CHF"}
ISO_CURRENCIES = {
    "EUR", "USD", "GBP", "BRL", "CHF", "JPY", "CAD", "AUD", "NZD", "SEK", "NOK", "DKK", "PLN", "CZK", "HUF",
    "MXN", "ARS", "CLP", "COP", "INR", "CNY", "SGD", "HKD", "ZAR", "TRY", "AED", "ILS", "KRW",
}
# Symbols that a text layer may contain, mapped to the set of currencies they are compatible with.
SYMBOL_COMPAT = {"€": {"EUR"}, "£": {"GBP"}, "R$": {"BRL"}, "$": {"USD", "CAD", "AUD", "NZD", "MXN", "ARS", "CLP",
                                                                     "COP", "SGD", "HKD"}}

_MONTHS = {}
for _i, _names in enumerate([
    ("january", "jan", "januar", "janvier", "enero", "janeiro"),
    ("february", "feb", "februar", "février", "fevrier", "febrero", "fevereiro"),
    ("march", "mar", "märz", "maerz", "mars", "marzo", "março", "marco"),
    ("april", "apr", "avril", "abril"),
    ("may", "mai", "mayo", "maio"),
    ("june", "jun", "juni", "juin", "junio", "junho"),
    ("july", "jul", "juli", "juillet", "julio", "julho"),
    ("august", "aug", "août", "aout", "agosto"),
    ("september", "sep", "sept", "septembre", "septiembre", "setembro"),
    ("october", "oct", "okt", "oktober", "octobre", "octubre", "outubro"),
    ("november", "nov", "novembre", "noviembre", "novembro"),
    ("december", "dec", "dez", "dezember", "décembre", "decembre", "diciembre", "dic", "dezembro"),
], start=1):
    for _n in _names:
        _MONTHS[_n] = _i


def parse_number(value) -> float | None:
    """Parse '1.234,56', '1,234.56', '$1 234.50', '(12.00)', '12,5', '1.234' ... into a float.

    Rules for a single separator type: exactly three digits after it and a non-zero
    integer part means thousands separator ('1.234' -> 1234, '0,125' -> 0.125).
    """
    if value is None or isinstance(value, bool):
        return None if value is None else float(value)
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "n/a", "-", "—"}:
        return None
    neg = s.startswith("(") and s.endswith(")") or s.startswith("-") or s.endswith("-") or s.startswith("−")
    s = re.sub(r"[^\d.,]", "", s.replace("\u2212", "-"))
    if not s:
        return None
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        s = s.replace(thou, "").replace(dec, ".")
    elif "," in s or "." in s:
        sep = "," if "," in s else "."
        parts = s.split(sep)
        if len(parts) > 2:                                   # 1.234.567
            s = "".join(parts)
        elif len(parts[1]) == 3 and parts[0] not in ("", "0"):
            s = "".join(parts)                               # 1,234 -> 1234
        else:
            s = parts[0] + "." + parts[1]
    try:
        out = float(s)
    except ValueError:
        return None
    return -out if neg else out


def parse_date(value, dayfirst: bool = True) -> date | None:
    """Accepts ISO, dd.mm.yyyy, dd/mm/yyyy, 'Mar 14, 2026', '14 March 2026', '14. März 2026'."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = str(value).strip()
    if not s or s.lower() in {"null", "none", "n/a"}:
        return None
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})(?:[T ].*)?", s)
    if m:
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d{4})[./](\d{1,2})[./](\d{1,2})", s)
    if m:
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    m = re.fullmatch(r"(\d{1,2})[./\-](\d{1,2})[./\-](\d{2,4})", s)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        y = y + 2000 if y < 100 else y
        if a > 12 and b <= 12:
            return _mk(y, b, a)
        if b > 12 and a <= 12:
            return _mk(y, a, b)
        return _mk(y, b, a) if dayfirst else _mk(y, a, b)
    low = s.lower().replace(",", " ").replace(".", " ")
    toks = [t for t in low.split() if t not in {"of", "de", "del", "the"}]
    day = mon = yr = None
    for t in toks:
        t2 = re.sub(r"(st|nd|rd|th)$", "", t) if re.fullmatch(r"\d{1,2}(st|nd|rd|th)", t) else t
        if t2.isdigit():
            n = int(t2)
            if len(t2) == 4:
                yr = n
            elif day is None:
                day = n
        elif t2 in _MONTHS:
            mon = _MONTHS[t2]
    if day and mon and yr:
        return _mk(yr, mon, day)
    return None


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def normalize_currency(value) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s in CURRENCY_SYMBOLS:
        return CURRENCY_SYMBOLS[s]
    up = s.upper().replace(" ", "")
    if up in ISO_CURRENCIES:
        return up
    if up in {"R$", "US$"}:
        return CURRENCY_SYMBOLS[up]
    for sym, code in CURRENCY_SYMBOLS.items():
        if sym in s:
            return code
    m = re.search(r"\b([A-Za-z]{3})\b", s)
    if m and m[1].upper() in ISO_CURRENCIES:
        return m[1].upper()
    return up  # unknown: keep, validation will flag it


_LEGAL = r"\b(gmbh|ag|ltd|llc|llp|inc|plc|sarl|sas|s\.?l\.?|s\.?a\.?|b\.?v\.?|ltda|me|co|corp|limited)\b"


def norm_text(s: str | None) -> str:
    """Casefolded, accent-free, alphanumerics only (for fuzzy equality)."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s.lower())


def norm_vendor(s: str | None) -> str:
    if not s:
        return ""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    t = re.sub(_LEGAL, " ", t)
    return re.sub(r"[^a-z0-9]", "", t)


def norm_invoice_no(s: str | None) -> str:
    return norm_text(s)


def tokens(s: str | None) -> set[str]:
    if not s:
        return set()
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return set(re.findall(r"[a-z0-9]+", s))
