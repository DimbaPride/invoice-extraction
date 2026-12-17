"""Evaluation harness: run the pipeline over the synthetic corpus and score it against exact ground truth.

    python -m invoicex.eval                    # runs the LLM backend over data/inbox, writes eval/report.{md,html}
    python -m invoicex.eval --reuse            # re-score the last run (eval/run/) without any LLM call
"""
from __future__ import annotations

import argparse
import html
import json
import platform
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

from .backends import get_backend
from .dedup import DedupStore
from .normalize import norm_text, tokens
from .pipeline import collect_files, parse_json, run_batch
from .schema import Invoice
from .validate import validate
from .writers import write_all

SCALAR_FIELDS = ["document_type", "vendor.name", "vendor.tax_id", "vendor.address", "customer_name", "invoice_number",
                 "issue_date", "due_date", "currency", "subtotal", "tax_total", "discount_total", "total",
                 "payment_terms", "iban"]
CORE_FIELDS = ["vendor.name", "invoice_number", "issue_date", "due_date", "currency", "subtotal", "tax_total",
               "discount_total", "total"]
FUZZY_NOTE = {"vendor.address": "token overlap >= 0.75", "payment_terms": "token overlap >= 0.6",
              "vendor.tax_id": "ignores a label prefix such as 'EIN' or 'CNPJ'",
              "line-item description": "token overlap coefficient >= 0.6 AND amount within 0.01"}
MONEY = ("subtotal", "total", "tax_total", "discount_total")


# ----------------------------------------------------------------------------- field comparison
def _get(d: dict, name: str):
    if name == "tax_total":
        return round(sum((t.get("amount") or 0) for t in d.get("tax_lines") or []), 2)
    if name == "discount_total":
        return round(sum((t.get("amount") or 0) for t in d.get("discounts") or []), 2)
    cur = d
    for part in name.split("."):
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def _jacc(a, b) -> float:
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 1.0


def _overlap(a, b) -> float:
    """Overlap coefficient of the token sets (1.0 when one description contains the other)."""
    ta, tb = tokens(a), tokens(b)
    return len(ta & tb) / min(len(ta), len(tb)) if ta and tb else float(ta == tb)


def compare_field(name: str, pred, gt) -> tuple[bool, bool]:
    """Return (exact, normalized)."""
    if pred is None or gt is None:
        ok = pred is None and gt is None
        return ok, ok
    if name in MONEY:
        d = abs(float(pred) - float(gt))
        return d < 0.005, d <= 0.011
    if name in ("issue_date", "due_date"):
        ok = str(pred) == str(gt)
        return ok, ok
    p, g = str(pred).strip(), str(gt).strip()
    if p == g:
        return True, True
    if name == "vendor.address":
        return False, _jacc(p, g) >= 0.75
    if name == "payment_terms":
        return False, norm_text(p) == norm_text(g) or _jacc(p, g) >= 0.6
    if name == "vendor.tax_id":
        a, b = norm_text(p), norm_text(g)
        return False, bool(a and b and (a == b or a.endswith(b) or b.endswith(a)))
    return False, norm_text(p) == norm_text(g)


def match_items(pred: list[dict], gt: list[dict]):
    """Greedy one-to-one matching on description similarity + amount. Returns (loose_tp, strict_tp)."""
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p.get("amount") is None or g.get("amount") is None:
                continue
            sim = _overlap(p.get("description"), g.get("description"))
            if sim >= 0.6 and abs(p["amount"] - g["amount"]) <= 0.011:
                strict = all(p.get(k) is not None and abs(p[k] - g[k]) <= max(0.0051, 0.001 * abs(g[k]))
                             for k in ("quantity", "unit_price"))
                cands.append((sim, i, j, strict))
    cands.sort(reverse=True)
    used_p, used_g, loose, strict_n = set(), set(), 0, 0
    for sim, i, j, strict in cands:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        loose += 1
        strict_n += strict
    return loose, strict_n


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else (1.0 if not n_gt else 0.0)
    r = tp / n_gt if n_gt else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


# ----------------------------------------------------------------------------- scoring
def score(run_docs: dict[str, dict], gts: dict[str, dict], raw: dict[str, list[str]] | None = None) -> dict:
    """run_docs: file name -> DocResult.to_dict(); gts: file name -> ground-truth dict (with _meta)."""
    docs = []
    field_tot = {f: [0, 0, 0] for f in SCALAR_FIELDS}       # n, exact, normalized
    li = dict(tp=0, np=0, ng=0, stp=0, count_match=0, docs=0)
    for fname, gt in sorted(gts.items()):
        r = run_docs.get(fname)
        meta = gt["_meta"]
        d = {"file": fname, "scan": meta["scan"], "expected_duplicate": bool(meta["duplicate_of"]),
             "expected_review": meta.get("expected_review"),
             "status": r["status"] if r else "missing", "reasons": r["review_reasons"] if r else ["not processed"],
             "calls": r["meta"]["llm_calls"] if r else 0, "latency_s": r["meta"]["latency_s"] if r else 0.0,
             "cost": r["meta"]["cost_usd_reported_by_backend"] if r else 0.0,
             "retried": bool(r and r["meta"]["retried"]),
             "mode": r["meta"]["input_mode"] if r else "", "model": r["meta"]["model"] if r else None}
        if meta["duplicate_of"]:
            d["dup_correct"] = bool(r and r["status"] == "duplicate" and r["duplicate_of"] == meta["duplicate_of"])
            d["mismatches"] = []
            docs.append(d)
            continue
        d["false_duplicate"] = bool(r and r["status"] == "duplicate")
        pred = r["extraction"] if r and r.get("extraction") else None
        d["fields"] = {}
        d["mismatches"] = []
        if pred is None:
            d.update(total_match=False, all_core_correct=False, fully_correct=False,
                     items=dict(tp=0, np=0, ng=len(gt["line_items"]), stp=0))
            for f in SCALAR_FIELDS:
                field_tot[f][0] += 1
            li["ng"] += len(gt["line_items"])
            li["docs"] += 1
            d["mismatches"].append("no extraction produced")
            docs.append(d)
            continue
        for f in SCALAR_FIELDS:
            pv, gv = _get(pred, f), _get(gt, f)
            ex, nm = compare_field(f, pv, gv)
            field_tot[f][0] += 1
            field_tot[f][1] += ex
            field_tot[f][2] += nm
            d["fields"][f] = nm
            if not nm:
                d["mismatches"].append(f"{f}: got {pv!r}, expected {gv!r}")
        ptp, stp = match_items(pred["line_items"], gt["line_items"])
        li["tp"] += ptp
        li["stp"] += stp
        li["np"] += len(pred["line_items"])
        li["ng"] += len(gt["line_items"])
        li["docs"] += 1
        li["count_match"] += len(pred["line_items"]) == len(gt["line_items"])
        d["items"] = dict(tp=ptp, np=len(pred["line_items"]), ng=len(gt["line_items"]), stp=stp)
        if ptp != len(gt["line_items"]) or ptp != len(pred["line_items"]):
            d["mismatches"].append(f"line items: matched {ptp} of {len(gt['line_items'])} expected "
                                   f"({len(pred['line_items'])} extracted)")
        d["total_match"] = d["fields"]["total"]
        d["all_core_correct"] = all(d["fields"][f] for f in CORE_FIELDS)
        d["fully_correct"] = d["all_core_correct"] and ptp == len(gt["line_items"]) == len(pred["line_items"])
        if d["retried"] and raw and raw.get(fname):          # re-score the first answer of retried documents
            try:
                first = Invoice.model_validate(parse_json(raw[fname][0]))
                fd = json.loads(first.model_dump_json())
                ok = all(compare_field(f, _get(fd, f), _get(gt, f))[1] for f in CORE_FIELDS)
                ftp, _ = match_items(fd["line_items"], gt["line_items"])
                d["first_pass_fully_correct"] = ok and ftp == len(gt["line_items"]) == len(fd["line_items"])
                d["first_pass_error_codes"] = sorted({i.code for i in validate(first, None) if i.severity == "error"})
            except Exception:  # noqa: BLE001
                d["first_pass_fully_correct"] = False
                d["first_pass_error_codes"] = ["unparseable"]
        docs.append(d)

    uniq = [d for d in docs if not d["expected_duplicate"]]
    n = len(uniq)
    llm_docs = [d for d in docs if d["calls"] > 0]
    app = [d for d in uniq if d["status"] == "approved"]
    rev = [d for d in uniq if d["status"] == "review"]
    P, R, F = prf(li["tp"], li["np"], li["ng"])
    m = {
        "n_files": len(docs), "n_unique": n,
        "fields": {f: {"n": t[0], "exact": t[1] / t[0] if t[0] else 0, "normalized": t[2] / t[0] if t[0] else 0}
                   for f, t in field_tot.items()},
        "line_items": {"precision": P, "recall": R, "f1": F, "strict_f1": prf(li["stp"], li["np"], li["ng"])[2],
                       "n_pred": li["np"], "n_gt": li["ng"],
                       "count_match_rate": li["count_match"] / li["docs"] if li["docs"] else 0},
        "total_match_rate": sum(d.get("total_match", False) for d in uniq) / n if n else 0,
        "fully_correct_rate": sum(d.get("fully_correct", False) for d in uniq) / n if n else 0,
        "approval": {
            "approved": len(app), "review": len(rev),
            "duplicates_flagged": sum(d["status"] == "duplicate" for d in docs),
            "failed": sum(d["status"] in ("failed", "missing") for d in uniq),
            "approved_pct": len(app) / n if n else 0, "review_pct": len(rev) / n if n else 0,
            "approved_and_correct": sum(d["fully_correct"] for d in app),
            "approved_but_wrong": [d["file"] for d in app if not d["fully_correct"]],
            "review_and_wrong": sum(not d["fully_correct"] for d in rev),
            "review_but_correct": [d["file"] for d in rev if d["fully_correct"] and not d["expected_review"]],
            "traps": sum(bool(d["expected_review"]) for d in uniq),
            "traps_flagged": sum(bool(d["expected_review"]) and d["status"] == "review" for d in uniq),
        },
        "dedup": {"expected": sum(d["expected_duplicate"] for d in docs),
                  "caught": sum(d.get("dup_correct", False) for d in docs),
                  "false_duplicates": [d["file"] for d in uniq if d.get("false_duplicate")]},
        "ops": {
            "llm_calls": sum(d["calls"] for d in docs), "docs_sent_to_llm": len(llm_docs),
            "avg_calls_per_doc": sum(d["calls"] for d in llm_docs) / len(llm_docs) if llm_docs else 0,
            "avg_latency_s": sum(d["latency_s"] for d in llm_docs) / len(llm_docs) if llm_docs else 0,
            "max_latency_s": max((d["latency_s"] for d in llm_docs), default=0),
            "retried": sum(d["retried"] for d in docs),
            "retried_ended_approved": sum(d["retried"] and d["status"] == "approved" for d in docs),
            "cost_usd": sum(d["cost"] for d in docs),
            "models": sorted({d["model"] for d in docs if d["model"]}),
        },
        "by_input": {},
        "docs": docs,
    }
    for label, pick in (("text-layer PDF", lambda d: d["scan"] is None),
                        ("scan / photo / image-only PDF", lambda d: d["scan"] is not None)):
        g = [d for d in uniq if pick(d)]
        m["by_input"][label] = {
            "n": len(g), "total_match": sum(d.get("total_match", False) for d in g) / len(g) if g else 0,
            "fully_correct": sum(d.get("fully_correct", False) for d in g) / len(g) if g else 0,
            "approved": sum(d["status"] == "approved" for d in g) / len(g) if g else 0,
            "avg_latency_s": sum(d["latency_s"] for d in g) / len(g) if g else 0,
            "avg_calls": sum(d["calls"] for d in g) / len(g) if g else 0}
    return m


# ----------------------------------------------------------------------------- reports
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _meta_block(info: dict) -> list[str]:
    return [f"- Backend: `{info['backend']}`, model reported by backend: `{', '.join(info['models']) or 'n/a'}`",
            f"- Run date: {info['date']}  |  Platform: {info['platform']}  |  Workers: {info['workers']}",
            f"- Corpus: {info['n_files']} files ({info['n_unique']} unique documents + {info['n_files'] - info['n_unique']} "
            f"deliberate duplicate), synthetic, generated by `scripts/generate_corpus.py`",
            f"- Wall-clock for the whole run: {info['wall_s']:.0f}s"]


def render_md(m: dict, info: dict) -> str:
    a, o, li = m["approval"], m["ops"], m["line_items"]
    L = ["# Evaluation report", "", *_meta_block(info), "",
         "Scores are computed against exact ground truth (the documents are synthetic, so every value is known). "
         "All model outputs below are real outputs of the backend named above; nothing is mocked.", "",
         "## Headline", "",
         "| Metric | Result |", "|---|---|",
         f"| Total-amount match rate | **{pct(m['total_match_rate'])}** ({round(m['total_match_rate'] * m['n_unique'])}/{m['n_unique']}) |",
         f"| Documents fully correct (all core fields + every line item) | **{pct(m['fully_correct_rate'])}** |",
         f"| Line-item F1 (description + amount) | **{pct(li['f1'])}** (P {pct(li['precision'])}, R {pct(li['recall'])}) |",
         f"| Line-item F1, strict (also quantity + unit price) | {pct(li['strict_f1'])} |",
         f"| Auto-approved | **{pct(a['approved_pct'])}** ({a['approved']}/{m['n_unique']}) |",
         f"| Sent to human review | {pct(a['review_pct'])} ({a['review']}/{m['n_unique']}) |",
         f"| Inconsistent source documents caught (of {a['traps']} deliberate traps) | {a['traps_flagged']}/{a['traps']} |",
         f"| Auto-approved AND fully correct | {a['approved_and_correct']}/{a['approved']} |",
         f"| Duplicates caught | {m['dedup']['caught']}/{m['dedup']['expected']} (false duplicates: {len(m['dedup']['false_duplicates'])}) |",
         f"| Avg latency per document (LLM time, all calls) | {o['avg_latency_s']:.1f}s (max {o['max_latency_s']:.1f}s) |",
         f"| Avg LLM calls per document | {o['avg_calls_per_doc']:.2f} ({o['llm_calls']} calls for {o['docs_sent_to_llm']} documents) |",
         f"| Documents that needed the self-correction retry | {o['retried']} ({o['retried_ended_approved']} then passed validation) |", "",
         "## Field-level accuracy", "",
         "`exact` = identical string/number. `normalized` = case/accents/punctuation-insensitive, amounts within 0.01, "
         "dates equal. Fuzzy rules: " + "; ".join(f"{k}: {v}" for k, v in FUZZY_NOTE.items()) + ".", "",
         "| Field | Exact | Normalized |", "|---|---|---|"]
    for f in SCALAR_FIELDS:
        v = m["fields"][f]
        L.append(f"| {f} | {pct(v['exact'])} | {pct(v['normalized'])} |")
    L += ["", "## Auto-approval vs. human review", "",
          f"- Approved and fully correct: {a['approved_and_correct']} of {a['approved']}",
          f"- Approved but NOT fully correct (silent errors): {len(a['approved_but_wrong'])}"
          + (f" - {', '.join(a['approved_but_wrong'])}" if a['approved_but_wrong'] else ""),
          f"- Sent to review and actually wrong: {a['review_and_wrong']} of {a['review']}",
          f"- Deliberately inconsistent source documents (printed total / line amount / IBAN typo): "
          f"{a['traps_flagged']} of {a['traps']} routed to review (extracted exactly as printed)",
          f"- Sent to review although fully correct (unnecessary review): {len(a['review_but_correct'])}"
          + (f" - {', '.join(a['review_but_correct'])}" if a['review_but_correct'] else ""), "",
          "## By input type", "", "| Input | Docs | Total match | Fully correct | Auto-approved | Avg latency | Avg calls |",
          "|---|---|---|---|---|---|---|"]
    for k, v in m["by_input"].items():
        L.append(f"| {k} | {v['n']} | {pct(v['total_match'])} | {pct(v['fully_correct'])} | {pct(v['approved'])} | "
                 f"{v['avg_latency_s']:.1f}s | {v['avg_calls']:.2f} |")
    L += ["", "## Per-document results", "", "| File | Input | Status | Calls | Latency | Fully correct | Notes |",
          "|---|---|---|---|---|---|---|"]
    for d in m["docs"]:
        if d["expected_duplicate"]:
            L.append(f"| {d['file']} | duplicate | {d['status']} | {d['calls']} | {d['latency_s']:.1f}s | "
                     f"{'yes (flagged as duplicate)' if d.get('dup_correct') else 'NO (missed)'} | expected duplicate |")
            continue
        note = "; ".join(d["mismatches"])[:200] or ("retried" if d["retried"] else "")
        L.append(f"| {d['file']} | {d['scan'] or 'text'}{' (trap)' if d['expected_review'] else ''} | {d['status']} | {d['calls']} | {d['latency_s']:.1f}s | "
                 f"{'yes' if d.get('fully_correct') else 'no'} | {note} |")
    wrong = [d for d in m["docs"] if not d["expected_duplicate"] and d["mismatches"]]
    L += ["", "## Failures and mismatches (honest list)", ""]
    if not wrong:
        L.append("No field mismatches against ground truth on this run.")
    for d in wrong:
        L.append(f"- **{d['file']}** (status: {d['status']}): " + " / ".join(d["mismatches"]))
    retried = [d for d in m["docs"] if d["retried"]]
    L += ["", "## Self-correction retries", ""]
    if not retried:
        L.append("No document needed the retry on this run: every first answer passed validation.")
    for d in retried:
        L.append(f"- {d['file']}: first-pass validation errors {d.get('first_pass_error_codes')}; first answer fully "
                 f"correct: {d.get('first_pass_fully_correct')}; final status: {d['status']}; final fully correct: "
                 f"{d.get('fully_correct')}")
    L += ["", "## Caveats", "",
          "- Synthetic corpus produced by the same author as the pipeline: layouts are realistic but cleaner and more "
          "regular than a real AP inbox. Treat the numbers as a smoke test of the pipeline, not a benchmark.",
          "- One run, one model, no repeated trials: small differences between runs are expected (LLM sampling).",
          "- The `claude_code` backend uses the Claude Code CLI under a subscription login; the reported cost is the "
          "CLI's list-price estimate, not an invoice.",
          "- Image inputs are synthetic degradations (rotation, blur, noise, JPEG artefacts, handwriting-style font), "
          "not photographs of real paper.", ""]
    return "\n".join(L)


def render_html(m: dict, info: dict) -> str:
    a, o, li = m["approval"], m["ops"], m["line_items"]
    e = html.escape

    def bar(x):
        return f'<div class="bar"><div style="width:{100 * x:.1f}%"></div><span>{pct(x)}</span></div>'

    def card(label, val, sub=""):
        return f'<div class="card"><div class="v">{val}</div><div class="l">{e(label)}</div><div class="s">{e(sub)}</div></div>'

    cards = "".join([
        card("Total-amount match", pct(m["total_match_rate"]),
             f"{round(m['total_match_rate'] * m['n_unique'])}/{m['n_unique']} documents"),
        card("Fully correct documents", pct(m["fully_correct_rate"]), "all core fields + every line item"),
        card("Line-item F1", pct(li["f1"]), f"P {pct(li['precision'])} / R {pct(li['recall'])}"),
        card("Auto-approved", pct(a["approved_pct"]), f"{a['approved_and_correct']}/{a['approved']} of them fully correct"),
        card("Sent to human review", pct(a["review_pct"]), f"{a['review']} documents"),
        card("Avg latency / doc", f"{o['avg_latency_s']:.1f}s", f"{o['avg_calls_per_doc']:.2f} LLM calls per doc"),
    ])
    frows = "".join(f"<tr><td>{e(f)}</td><td>{bar(v['exact'])}</td><td>{bar(v['normalized'])}</td></tr>"
                    for f, v in m["fields"].items())
    irows = "".join(f"<tr><td>{e(k)}</td><td>{v['n']}</td><td>{pct(v['total_match'])}</td><td>{pct(v['fully_correct'])}</td>"
                    f"<td>{pct(v['approved'])}</td><td>{v['avg_latency_s']:.1f}s</td></tr>" for k, v in m["by_input"].items())
    drows = ""
    for d in m["docs"]:
        if d["expected_duplicate"]:
            ok = d.get("dup_correct")
            drows += (f"<tr><td>{e(d['file'])}</td><td>duplicate</td><td>{e(d['status'])}</td><td>{d['calls']}</td>"
                      f"<td>{d['latency_s']:.1f}s</td><td class='{'ok' if ok else 'bad'}'>{'caught' if ok else 'missed'}</td>"
                      f"<td>expected duplicate</td></tr>")
            continue
        ok = d.get("fully_correct")
        drows += (f"<tr><td>{e(d['file'])}</td><td>{e(d['scan'] or 'text')}</td><td class='{d['status']}'>{e(d['status'])}</td>"
                  f"<td>{d['calls']}</td><td>{d['latency_s']:.1f}s</td><td class='{'ok' if ok else 'bad'}'>{'yes' if ok else 'no'}</td>"
                  f"<td>{e('; '.join(d['mismatches'])[:300])}</td></tr>")
    wrong = [d for d in m["docs"] if not d["expected_duplicate"] and d["mismatches"]]
    fl = "".join(f"<li><b>{e(d['file'])}</b> ({e(d['status'])}): {e(' / '.join(d['mismatches']))}</li>" for d in wrong) \
        or "<li>No mismatches against ground truth on this run.</li>"
    meta = "".join(f"<li>{e(x[2:])}</li>" for x in _meta_block(info))
    fz = e("; ".join(f"{k}: {v}" for k, v in FUZZY_NOTE.items()))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>invoicex evaluation report</title>
<style>
body{{font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;margin:0;background:#f5f7fa;color:#1c2733}}
main{{max-width:1080px;margin:0 auto;padding:28px 20px 60px}}
h1{{margin:0 0 4px}} h2{{margin-top:34px;border-bottom:2px solid #1f3a5f;padding-bottom:4px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}}
.card{{background:#fff;border-radius:10px;padding:14px 16px;box-shadow:0 1px 3px #0002}}
.card .v{{font-size:30px;font-weight:700;color:#1f3a5f}} .card .l{{font-weight:600}} .card .s{{color:#667;font-size:13px}}
table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 1px 3px #0002;font-size:14px}}
th,td{{padding:6px 10px;border-bottom:1px solid #e3e8ee;text-align:left;vertical-align:top}} th{{background:#1f3a5f;color:#fff}}
.bar{{position:relative;background:#e3e8ee;height:20px;border-radius:4px;min-width:140px}}
.bar div{{background:#4a90d9;height:100%;border-radius:4px}} .bar span{{position:absolute;left:8px;top:0;font-size:12px;line-height:20px}}
.ok,.approved{{color:#1a7f37;font-weight:600}} .bad,.review{{color:#b35900;font-weight:600}} .duplicate{{color:#6b4fbb;font-weight:600}}
.note{{background:#fff8e1;border-left:4px solid #e0a800;padding:10px 14px;margin:14px 0}} ul{{padding-left:20px}}
</style></head><body><main>
<h1>invoicex - evaluation report</h1>
<ul>{meta}</ul>
<div class="note">Scored against exact ground truth (synthetic corpus). All numbers come from a real run of the backend above; nothing is mocked.</div>
<div class="cards">{cards}</div>
<h2>Field-level accuracy</h2>
<table><tr><th>Field</th><th>Exact</th><th>Normalized</th></tr>{frows}</table>
<p>Normalized = case/accent/punctuation-insensitive; amounts within 0.01. Fuzzy rules: {fz}.</p>
<h2>Auto-approval vs. human review</h2>
<ul><li>Approved and fully correct: {a['approved_and_correct']} of {a['approved']}</li>
<li>Approved but not fully correct (silent errors): {len(a['approved_but_wrong'])} {e(', '.join(a['approved_but_wrong']))}</li>
<li>Sent to review and actually wrong: {a['review_and_wrong']} of {a['review']}</li>
<li>Deliberately inconsistent source documents (printed total / line amount / IBAN typo): {a['traps_flagged']} of {a['traps']} routed to review</li>
<li>Sent to review although fully correct: {len(a['review_but_correct'])} {e(', '.join(a['review_but_correct']))}</li>
<li>Duplicates caught: {m['dedup']['caught']}/{m['dedup']['expected']}</li>
<li>Self-correction retries: {o['retried']} ({o['retried_ended_approved']} then passed validation)</li></ul>
<h2>By input type</h2>
<table><tr><th>Input</th><th>Docs</th><th>Total match</th><th>Fully correct</th><th>Auto-approved</th><th>Avg latency</th></tr>{irows}</table>
<h2>Per-document results</h2>
<table><tr><th>File</th><th>Input</th><th>Status</th><th>Calls</th><th>Latency</th><th>Fully correct</th><th>Notes</th></tr>{drows}</table>
<h2>Failures and mismatches</h2><ul>{fl}</ul>
<h2>Caveats</h2><ul>
<li>Synthetic corpus written by the same author as the pipeline: cleaner and more regular than a real AP inbox. A smoke test, not a benchmark.</li>
<li>Single run, single model; LLM sampling means small differences between runs are normal.</li>
<li>The claude_code backend runs under a Claude Code subscription login; its reported cost is a list-price estimate ({o['cost_usd']:.2f} USD for this run), not an invoice.</li>
<li>Image inputs are synthetic degradations (rotation, blur, noise, JPEG artefacts, handwriting-style font), not photos of real paper.</li></ul>
</main></body></html>"""


# ----------------------------------------------------------------------------- driver
def load_gt(gt_dir: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(gt_dir.glob("*.json")):
        g = json.loads(p.read_text(encoding="utf-8"))
        out[g["_meta"]["file"]] = g
    return out


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(prog="invoicex.eval")
    ap.add_argument("--inbox", type=Path, default=root / "data" / "inbox")
    ap.add_argument("--gt", type=Path, default=root / "data" / "ground_truth")
    ap.add_argument("--out", type=Path, default=root / "eval")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reuse", action="store_true", help="re-score eval/run without calling the LLM")
    a = ap.parse_args(argv)
    run_dir = a.out / "run"
    gts = load_gt(a.gt)
    if a.reuse:
        info = json.loads((a.out / "run_info.json").read_text(encoding="utf-8"))
        run_docs = {}
        for p in (run_dir / "json").glob("*.json"):
            d = json.loads(p.read_text(encoding="utf-8"))
            run_docs[d["file"]] = d
        raw = json.loads((a.out / "raw_responses.json").read_text(encoding="utf-8"))
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        backend = get_backend(a.backend)
        files = collect_files(a.inbox)
        print(f"Evaluating {len(files)} files with backend '{backend.name}' ...")
        t0 = time.perf_counter()
        results = run_batch(files, backend, DedupStore(None), workers=a.workers,
                            progress=lambda r: print(f"  {r.file:28s} {r.status:9s} calls={r.llm_calls} "
                                                     f"{r.latency_s:5.1f}s", flush=True))
        wall = time.perf_counter() - t0
        write_all(results, run_dir)
        run_docs = {r.file: r.to_dict() for r in results}
        raw = {r.file: r.raw_responses for r in results}
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "raw_responses.json").write_text(json.dumps(raw, indent=1, ensure_ascii=False), encoding="utf-8")
        info = {"backend": backend.name, "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "workers": a.workers,
                "platform": f"{platform.system()} {platform.release()}, Python {platform.python_version()}",
                "wall_s": wall}
    m = score(run_docs, gts, raw)
    info.update(models=m["ops"]["models"], n_files=m["n_files"], n_unique=m["n_unique"])
    if not a.reuse:
        (a.out / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (a.out / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (a.out / "report.md").write_text(render_md(m, info), encoding="utf-8")
    (a.out / "report.html").write_text(render_html(m, info), encoding="utf-8")
    print(f"total match {pct(m['total_match_rate'])}, fully correct {pct(m['fully_correct_rate'])}, "
          f"line-item F1 {pct(m['line_items']['f1'])}, auto-approved {pct(m['approval']['approved_pct'])}, "
          f"LLM calls {m['ops']['llm_calls']}")
    print(f"Report: {a.out / 'report.md'}  {a.out / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
