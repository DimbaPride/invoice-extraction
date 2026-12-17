from invoicex.dedup import DedupStore, doc_key, file_hash


def test_key_normalisation():
    assert doc_key("Fenwick & Hale Ltd", "SI-30185") == doc_key("FENWICK & HALE LIMITED", "si 30185")
    assert doc_key("A", "1") != doc_key("B", "1")
    assert doc_key(None, "1") is None and doc_key("A", "") is None


def test_store_flags_second_use_and_persists(tmp_path):
    s = DedupStore(tmp_path / "seen.json")
    k = doc_key("Acme GmbH", "INV-1")
    assert s.check_and_register(k, "a.pdf") is None
    assert s.check_and_register(k, "b.pdf") == "a.pdf"
    assert s.check_and_register(k, "a.pdf") is None          # same file again is not a duplicate of itself
    s.save()
    s2 = DedupStore(tmp_path / "seen.json")
    assert s2.check_and_register(k, "c.pdf") == "a.pdf"


def test_file_hash(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x"); b.write_bytes(b"x")
    assert file_hash(a) == file_hash(b)
