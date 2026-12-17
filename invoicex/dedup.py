"""Duplicate detection: same vendor + invoice number (normalised), persisted between runs."""
from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from .normalize import norm_invoice_no, norm_vendor


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_key(vendor_name: str | None, invoice_number: str | None) -> str | None:
    v, n = norm_vendor(vendor_name), norm_invoice_no(invoice_number)
    if not v or not n:
        return None
    return f"{v}|{n}"


class DedupStore:
    """Maps key -> first file that used it.  Optionally persisted as JSON."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self.keys: dict[str, str] = {}
        self.hashes: dict[str, str] = {}
        if path and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.keys, self.hashes = data.get("keys", {}), data.get("hashes", {})

    def seen_hash(self, h: str) -> str | None:
        return self.hashes.get(h)

    def register_hash(self, h: str, name: str) -> None:
        with self._lock:
            self.hashes.setdefault(h, name)

    def check_and_register(self, key: str | None, name: str) -> str | None:
        """Return the original file name if `key` was seen before, else register it and return None."""
        if key is None:
            return None
        with self._lock:
            if key in self.keys and self.keys[key] != name:
                return self.keys[key]
            self.keys[key] = name
            return None

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"keys": self.keys, "hashes": self.hashes}, indent=1), encoding="utf-8")
