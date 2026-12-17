# invoicex - invoice & receipt extraction you can trust

![Eval report: 100% total-amount match on 23 invoices, traps sent to human review](assets/cover.png)

**Turn a folder of PDFs, scans and phone photos into validated rows in a spreadsheet - and know exactly which ones a human still needs to look at.**

## The problem

An accounts-payable team retypes 300 invoices a month. Every vendor has a different layout, some arrive as scans or photos, some in German, Portuguese or with `1.234,56` number formats. Typos slip through, duplicates get paid twice, and nobody notices that a vendor's own total does not add up until the audit.

## The solution

`invoicex` reads each document (text layer first, vision model for scans and images), extracts it into a strict schema, then **checks the arithmetic itself** instead of trusting the model:

* line items must sum to the subtotal, `subtotal - discounts + tax` must equal the total, dates must be sane, the currency must match what the page shows, IBAN checksums must pass;
* if a check fails, the model gets **one** self-correction pass with the exact error list;
* if it still fails, or the model reports low confidence on a critical field, the document goes to a **human-review queue** instead of silently into your books;
* duplicates (same vendor + invoice number, or identical file) are detected and held back.

Output: CSV, XLSX (header sheet, line-items sheet, review-queue sheet), one JSON per document, and an optional Google Sheets adapter.

```mermaid
flowchart LR
    A[inbox folder<br/>PDF / PNG / JPG] --> B{text layer?}
    B -- yes --> C[pdfplumber text]
    B -- no: scan / photo --> D[render pages to images]
    C --> E[LLM backend<br/>anthropic API or Claude Code CLI]
    D --> E
    E --> F[pydantic v2 schema<br/>+ number/date/currency normalisation]
    F --> G{deterministic validation<br/>sums, totals, dates, currency, IBAN}
    G -- errors --> H[one self-correction retry<br/>with the error list]
    H --> G2{validate again}
    G -- ok --> I{confidence OK?}
    G2 -- ok --> I
    G2 -- still failing --> R[human review queue]
    I -- yes --> J[auto-approved]
    I -- no --> R
    J --> K[dedup<br/>vendor + invoice no.]
    R --> K
    K --> L[CSV / XLSX / JSON / Google Sheets]
```

## Before / after (real output)

**Before** - `data/inbox/rec11.png`: a Brazilian cafe receipt, photographed crooked, noisy, low contrast, Brazilian number format (`R$ 1.234,56`), no text layer at all.

**After** - what the pipeline produced from the image (1 LLM call, 8.7 s, auto-approved), straight from `out/json/rec11.json`:

| field | value |
|---|---|
| vendor | CAFETERIA GRAO DOURADO ME (CNPJ 23.871.904/0001-60) |
| receipt no. / date | 721830 / 2026-03-04 |
| currency | BRL |
| lines | Espresso 1 x 7.00 = 7.00 / Cappuccino 3 x 12.50 = 37.50 / Pao de queijo 1 x 14.00 / Bolo de fuba 3 x 11.00 = 33.00 / Cafe em graos 250g 1 x 39.90 / Agua mineral 1 x 4.50 |
| subtotal / tax / total | 135.90 / ISS 5% 6.80 / **142.70** |

(The real output keeps the original accents; they are removed here only for terminal-safe rendering.)

And a document that must **not** be auto-approved. `data/inbox/inv21.pdf` is an invoice whose vendor printed a grand total that is 10.00 too high. The pipeline extracts it exactly as printed, notices, retries once, and routes it to review:

```
review_reasons: total_math: subtotal 290.50 - discounts 0.00 + tax 55.20 = 345.70, but total is 355.70
                | low confidence on total (0.40)
```

## Evaluation (real run, 24 files, 27 LLM calls)

Run with `python -m invoicex.eval` using the `claude_code` backend (model reported by the CLI: `claude-opus-5-5`). Full details: [`eval/report.md`](eval/report.md) and the single-file [`eval/report.html`](eval/report.html) (no CDN, opens offline).

| Metric | Result |
|---|---|
| Total-amount match rate | **100%** (23/23 unique documents) |
| Documents fully correct (all core fields + every line item) | **100%** |
| Line-item F1 (description + amount) | **100%** (strict incl. qty + unit price: 100%) |
| Auto-approved / sent to human review | 87% (20) / 13% (3) |
| Auto-approved that were fully correct | 20 / 20 |
| Deliberately inconsistent source documents (3 traps) routed to review | 3 / 3 |
| Duplicates caught (1 re-sent copy) | 1 / 1, no false duplicates |
| Average latency per document | 8.9 s (max 16.7 s), 4 documents in parallel, 55 s wall-clock for the whole batch |
| Average LLM calls per document | 1.12 |
| Scans, photos and image-only PDFs (6 docs) | 100% total match, 100% auto-approved |

Read these numbers with the right caveats (they are also in the report):

* The corpus is **synthetic** (see Status). It is a smoke test of the pipeline, not a benchmark of real-world accuracy. Real invoices are messier.
* "100%" is on 23 documents, one run, one model. Do not extrapolate a production error rate from it.
* The 3 traps are the reason the review queue exists: the model read them correctly, and the validator is what stopped them from being auto-approved.
* The self-correction retry fired 3 times (all on the traps, where the document itself is wrong) and changed nothing, as it should. On this corpus the first answer was already right every time, so **I have no real-run evidence yet that the retry can repair a misread**; that behaviour is covered only by unit tests with a fake backend.
* Per-field exact-match is lower than normalized for free-text fields (vendor name 83% exact, address 57% exact; 100% normalized) because the model drops a country, changes capitalisation or omits an `EIN` prefix. The report lists both.

## Guardrails

* **Validation is deterministic code, not a prompt.** Sum, total, tax-rate, date, currency and IBAN checks live in [`invoicex/validate.py`](invoicex/validate.py) and are unit-tested.
* **Human-review queue.** Anything failing validation after the retry, or with confidence below 0.70 on a critical field, lands in the `Review queue` sheet / `review_queue.csv` with the reasons.
* **No silent corrections.** The model is told to copy what is printed; if the vendor's document is wrong, you get the wrong number *and* a flag.
* **Duplicate protection** by normalised vendor + invoice number (survives re-runs via a small state file) and by file hash (no LLM call spent on byte-identical files).
* **Data stays where you put it.** Nothing leaves the machine except the document content sent to the LLM backend you configure (Anthropic API, or your local Claude Code login). No telemetry, no third-party services; Google Sheets is only contacted if you configure credentials.
* **Per-field confidence and source page** are stored for every extraction (`field_meta` in the JSON).

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate        # source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
python scripts/generate_corpus.py                      # optional: regenerate the synthetic corpus
python -m invoicex run data/inbox --out out/           # process a folder
python -m invoicex run data/inbox --out out/ --watch   # keep watching the folder for new files
```

**Option A - your own Anthropic API key** (recommended for production use):

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-ant-...        # PowerShell: $env:ANTHROPIC_API_KEY = "..."
export LLM_BACKEND=anthropic
export INVOICEX_MODEL=claude-sonnet-5-5    # any vision-capable Claude model
python -m invoicex run data/inbox --out out/
```

**Option B - Claude Code CLI (no API key; uses your Claude Code login)**:

```bash
export LLM_BACKEND=claude_code              # the default
python -m invoicex run data/inbox --out out/
```

Notes on option B, verified in this repo: each call is `claude -p --output-format json` run in a throw-away working directory with MCP servers, slash commands and settings disabled and only the `Read` tool allowed. For scans and photos the page images are copied into that directory and their absolute paths are put in the prompt, and the CLI's Read tool views them - **image extraction through the CLI works** (6 of the 23 evaluated documents are images or image-only PDFs, all read correctly). Text-layer documents use no tools at all.

> The `anthropic` backend is implemented against the official SDK (base64 image blocks) and unit-tested with an injected fake client, but **it has not been run against the live API**: no API key exists on the development machine. The numbers above come from the `claude_code` backend.

Other commands:

```bash
python -m invoicex.eval                  # run the evaluation (real LLM calls) -> eval/report.md + eval/report.html
python -m invoicex.eval --reuse          # re-score the last run without any LLM call
python -m pytest                         # 87+ tests, no LLM needed
```

### Google Sheets (optional)

`python -m invoicex run data/inbox --out out/ --gsheets` appends the header and line-item rows to a spreadsheet through a service account. Set `GOOGLE_SHEET_ID` and `GOOGLE_SHEETS_CREDENTIALS` (path to the service-account JSON, sheet shared with its e-mail). **Without them it runs as a dry run** and writes what it would append to `out/gsheets_dry_run.json`. **The adapter has not been run against a live Google Sheet**; it is covered by unit tests with a fake client and by the dry-run path only.

## Outputs

| File | Content |
|---|---|
| `out/invoices.xlsx` | sheets `Invoices` (one row per document, review rows highlighted), `Line items`, `Review queue` |
| `out/invoices.csv`, `line_items.csv`, `review_queue.csv` | same data as UTF-8 CSV (with BOM, opens correctly in Excel) |
| `out/json/<doc>.json` | full extraction, per-field confidence and page, validation issues, status, call count, latency |

## Project layout

```
invoicex/            pipeline package
  schema.py          pydantic v2 models (vendor, dates, line items, tax lines, discounts, confidence/page)
  normalize.py       numbers (1.234,56), dates, currencies, name/invoice-number keys
  validate.py        deterministic checks
  ingest.py          text layer vs. page images
  prompts.py         extraction + self-correction prompts
  pipeline.py        orchestration, retry, review decision, dedup
  backends/          anthropic (API key) | claude_code (CLI) | fake (tests only)
  writers/           csv/xlsx/json + Google Sheets adapter
  eval.py            evaluation harness and report generator
scripts/generate_corpus.py   synthetic invoices + exact ground truth
data/inbox/          24 generated documents      data/ground_truth/  exact labels
eval/                report.md, report.html, metrics.json, raw model answers of the evaluated run
tests/               pytest suite (no network, no LLM)
```

## Status (read this first)

* **Corpus is synthetic.** 23 fictional documents + 1 deliberate duplicate, generated by `scripts/generate_corpus.py` with reportlab and PIL: 4 layouts (classic European, modern US, thermal receipt, UK boxed), EUR / USD / GBP / BRL, VAT / sales tax / ISS / ICMS, discounts, mixed tax rates, one 2-page invoice with 44 lines, 6 scans (rotated, blurred, noisy, JPEG-compressed, one handwriting-style font) and 3 documents with deliberate vendor-side errors. Vendors, tax ids and IBANs are made up.
* **Model outputs are real.** Every number in the evaluation comes from actual `claude -p` runs over these files (27 LLM calls in the reported run). Nothing is mocked or hand-edited.
* **Not done / not verified:** the `anthropic` API backend against the live API; the Google Sheets adapter against a live sheet; real scanned paper, real photographs, other languages beyond EN/DE/FR/ES/PT, non-Latin scripts, tax-inclusive pricing, withholding taxes and multi-currency invoices.
* **Two generator bugs found by the first eval runs** (fixed before the reported run, disclosed here for honesty): one fictional IBAN had an invalid checksum (the validator correctly flagged it) and receipts were labelled with a customer name that is never printed on them.
* The evaluation was run by the author of both the corpus and the pipeline, on a corpus designed alongside it. Treat the accuracy numbers as evidence that the plumbing, validation and review routing work - not as a promise about your documents. The right next step is a trial on a sample of your own invoices.


---

**Drowning in invoices, receipts or purchase orders?** I can adapt this pipeline to your documents, validation rules and ERP or spreadsheet. Reach me on [Upwork](https://www.upwork.com/freelancers/~01975cca92b38f6d58).
