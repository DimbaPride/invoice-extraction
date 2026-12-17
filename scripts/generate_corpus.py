"""Generate a synthetic invoice/receipt corpus with exact ground truth.

Every vendor, customer, tax id and IBAN below is fictional.  Because we generate
the documents ourselves, the ground truth is exact (no hand labelling).

    python scripts/generate_corpus.py            # writes data/inbox + data/ground_truth
"""
from __future__ import annotations

import json
import random
import shutil
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
INBOX = ROOT / "data" / "inbox"
GT = ROOT / "data" / "ground_truth"
RNG = random.Random(20260617)

D = Decimal


def q(x) -> Decimal:
    return D(x).quantize(D("0.01"), rounding=ROUND_HALF_UP)


# --------------------------------------------------------------------------- labels
LABELS = {
    "en": dict(inv="INVOICE", rec="RECEIPT", no="Invoice no.", date="Issue date", due="Due date", billto="Bill to",
               desc="Description", qty="Qty", unit="Unit price", amt="Amount", sub="Subtotal", disc="Discount",
               total="Total due", taxid="Tax ID", terms="Payment terms", bank="Bank details", page="Page"),
    "de": dict(inv="RECHNUNG", rec="BELEG", no="Rechnungsnummer", date="Rechnungsdatum", due="Fälligkeitsdatum",
               billto="Rechnung an", desc="Beschreibung", qty="Menge", unit="Einzelpreis", amt="Betrag",
               sub="Zwischensumme", disc="Rabatt", total="Gesamtbetrag", taxid="USt-IdNr.", terms="Zahlungsbedingungen",
               bank="Bankverbindung", page="Seite"),
    "fr": dict(inv="FACTURE", rec="REÇU", no="Facture n°", date="Date d'émission", due="Échéance", billto="Facturé à",
               desc="Désignation", qty="Qté", unit="Prix unitaire", amt="Montant", sub="Sous-total", disc="Remise",
               total="Total à payer", taxid="N° TVA", terms="Conditions de paiement", bank="Coordonnées bancaires",
               page="Page"),
    "es": dict(inv="FACTURA", rec="RECIBO", no="N.º de factura", date="Fecha de emisión", due="Vencimiento",
               billto="Facturar a", desc="Descripción", qty="Cant.", unit="Precio unitario", amt="Importe",
               sub="Base imponible", disc="Descuento", total="Total a pagar", taxid="NIF", terms="Condiciones de pago",
               bank="Datos bancarios", page="Página"),
    "pt": dict(inv="NOTA FISCAL DE SERVIÇO", rec="RECIBO", no="Número", date="Data de emissão", due="Vencimento",
               billto="Tomador", desc="Descrição", qty="Qtd", unit="Valor unit.", amt="Valor", sub="Subtotal",
               disc="Desconto", total="Valor total", taxid="CNPJ", terms="Condições de pagamento",
               bank="Dados bancários", page="Página"),
}

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def fmt_date(d: date, style: str) -> str:
    return {
        "iso": d.isoformat(),
        "dmy.": d.strftime("%d.%m.%Y"),
        "dmy/": d.strftime("%d/%m/%Y"),
        "mdy/": d.strftime("%m/%d/%Y"),
        "long_us": f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}",
        "long_uk": f"{d.day} {MONTHS[d.month - 1]} {d.year}",
    }[style]


def fmt_num(v: Decimal, numstyle: str) -> str:
    s = f"{abs(v):,.2f}"
    if numstyle == "eu":
        s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return ("-" if v < 0 else "") + s


def fmt_money(v: Decimal, doc: dict) -> str:
    n = fmt_num(v, doc["numstyle"])
    cur = doc["currency"]
    return {"EUR": f"{n} €", "USD": f"${n}", "GBP": f"£{n}", "BRL": f"R$ {n}"}[cur]


def fmt_qty(v: Decimal, numstyle: str) -> str:
    if v == v.to_integral():
        return str(int(v))
    return fmt_num(v, numstyle).rstrip("0")


# --------------------------------------------------------------------------- vendors / catalogs
VENDORS = {
    "de1": dict(name="Brauhaus Lindner GmbH", tax_id="DE318204775", lang="de",
                addr=["Hafenstraße 14", "20457 Hamburg", "Germany"], iban="DE44 5001 0517 5407 3249 31"),
    "fr1": dict(name="Atelier Verrier SARL", tax_id="FR40 392 874 561", lang="fr",
                addr=["27 rue des Tanneurs", "69002 Lyon", "France"], iban="FR76 3000 6000 0112 3456 7890 189"),
    "es1": dict(name="Suministros Olivares S.L.", tax_id="ESB84217395", lang="es",
                addr=["Calle Alcalá 112, 3º B", "28009 Madrid", "Spain"], iban="ES91 2100 0418 4502 0005 1332"),
    "nl1": dict(name="Tulpen Logistics B.V.", tax_id="NL004815162B01", lang="en",
                addr=["Keizersgracht 221", "1016 DZ Amsterdam", "Netherlands"], iban="NL91 ABNA 0417 1643 00"),
    "us1": dict(name="Northwind Cloud Services LLC", tax_id="EIN 84-2917365", lang="en",
                addr=["410 Market Street, Suite 900", "Austin, TX 78701", "USA"], iban=None),
    "us2": dict(name="Pinecrest Design Studio Inc.", tax_id="EIN 47-1830956", lang="en",
                addr=["88 Alder Way", "Portland, OR 97205", "USA"], iban=None),
    "us3": dict(name="Granite Peak Hardware Co.", tax_id="EIN 91-6204418", lang="en",
                addr=["2200 Industrial Blvd", "Denver, CO 80216", "USA"], iban=None),
    "br1": dict(name="Padaria Doce Vida Ltda", tax_id="CNPJ 12.345.678/0001-95", lang="pt",
                addr=["Rua das Palmeiras, 455", "Curitiba - PR, 80010-020", "Brazil"], iban=None),
    "br2": dict(name="Cafeteria Grão Dourado ME", tax_id="CNPJ 23.871.904/0001-60", lang="pt",
                addr=["Av. Paulista, 1280, Loja 4", "São Paulo - SP, 01310-100", "Brazil"], iban=None),
    "br3": dict(name="Mendes & Rocha Consultoria Ltda", tax_id="CNPJ 07.529.318/0001-44", lang="pt",
                addr=["Rua XV de Novembro, 90, sala 12", "Florianópolis - SC, 88010-400", "Brazil"], iban=None),
    "cafe1": dict(name="Café Rambla del Sol", tax_id="ESA58123774", lang="es",
                  addr=["La Rambla 77", "08002 Barcelona", "Spain"], iban=None),
    "uk1": dict(name="Fenwick & Hale Ltd", tax_id="GB 284 6619 03", lang="en",
                addr=["14 Clerkenwell Close", "London EC1R 0AA", "United Kingdom"],
                iban="GB29 NWBK 6016 1331 9268 19"),
    "uk2": dict(name="Harbourside Print Works Ltd", tax_id="GB 913 2057 48", lang="en",
                addr=["Unit 6, Quayside Park", "Bristol BS1 6QH", "United Kingdom"],
                iban="GB82 WEST 1234 5698 7654 32"),
    "uk3": dict(name="Marlowe Cloud Consulting LLP", tax_id="GB 377 0418 26", lang="en",
                addr=["3rd Floor, 52 Deansgate", "Manchester M3 2FF", "United Kingdom"],
                iban="GB77 BARC 2020 1530 0934 59"),
    "us4": dict(name="Bluebird Bakery", tax_id=None, lang="en",
                addr=["31 Elm Street", "Salem, MA 01970"], iban=None),
}

CUSTOMERS = {
    "EUR": [("Kessler Maschinenbau AG", ["Industrieweg 5", "70173 Stuttgart"]),
            ("Maison Dupuis SAS", ["8 place Bellecour", "69002 Lyon"]),
            ("Iberia Retail S.A.", ["Paseo de Gracia 40", "08007 Barcelona"])],
    "USD": [("Acme Robotics Inc.", ["1200 Technology Dr", "San Jose, CA 95110"]),
            ("Sunrise Dental Group", ["77 Oak Avenue", "Chicago, IL 60601"])],
    "BRL": [("Comercial Andrade Ltda", ["Rua Augusta, 2000", "São Paulo - SP"]),
            ("Clínica Bem Viver", ["Av. Brasil, 314", "Belo Horizonte - MG"])],
    "GBP": [("Thistle & Co Ltd", ["9 Princes Street", "Edinburgh EH2 2AN"]),
            ("Oakley Estates plc", ["Park House, 21 Broad St", "Oxford OX1 3BP"])],
}

CATALOG = {
    "de1": [("Pils Fass 30L", 74.5), ("Weizenbier Kasten 20x0.5L", 21.9), ("Brezel-Mix 1kg", 8.4),
            ("Bierdeckel (500 Stk.)", 12.0), ("Lieferpauschale", 15.0), ("Zapfanlage Wartung", 89.0)],
    "fr1": [("Verre soufflé - carafe", 38.0), ("Vitrail sur mesure", 420.0), ("Restauration de vitre", 160.0),
            ("Cadre en laiton", 54.5), ("Transport et emballage", 35.0)],
    "es1": [("Aceite de oliva virgen extra 5L", 32.8), ("Pack vinagre balsámico", 14.25), ("Caja de conservas", 46.0),
            ("Jamón ibérico pieza", 189.0), ("Envío refrigerado", 22.0)],
    "nl1": [("Pallet transport Rotterdam-Berlin", 340.0), ("Customs clearance", 95.0), ("Warehouse storage / week", 48.0),
            ("Pallet wrap & labelling", 6.5), ("Last-mile delivery", 28.0), ("Fuel surcharge", 17.5)],
    "us1": [("Cloud compute (vCPU-hours)", 0.045), ("Managed Postgres instance", 129.0), ("Object storage (GB-month)", 0.023),
            ("Premium support plan", 499.0), ("Load balancer", 18.0), ("Data egress (GB)", 0.09)],
    "us2": [("Brand identity package", 2400.0), ("Website redesign - sprint", 1850.0), ("Icon set (48 icons)", 360.0),
            ("Art direction (hourly)", 95.0), ("Stock photography licence", 120.0)],
    "us3": [("Cordless drill 20V", 129.0), ("Hex bolt M10 (box 100)", 18.75), ("Safety goggles", 7.5),
            ("Concrete anchor kit", 24.0), ("Work gloves (pair)", 11.25), ("Extension cord 25ft", 21.0)],
    "br1": [("Pão francês (kg)", 17.9), ("Bolo de cenoura", 38.0), ("Café coado 500ml", 6.5),
            ("Torta de limão (fatia)", 12.0), ("Croissant", 9.5), ("Suco natural 300ml", 8.0)],
    "br2": [("Espresso", 7.0), ("Cappuccino", 12.5), ("Pão de queijo (porção)", 14.0), ("Bolo de fubá", 11.0),
            ("Café em grãos 250g", 39.9), ("Água mineral", 4.5)],
    "br3": [("Consultoria tributária (hora)", 280.0), ("Elaboração de contrato", 1500.0), ("Parecer jurídico", 2200.0),
            ("Reunião presencial", 450.0), ("Despesas de deslocamento", 180.0)],
    "cafe1": [("Café con leche", 2.2), ("Tostada con tomate", 3.8), ("Zumo de naranja", 3.5), ("Croissant", 2.4),
              ("Menú del día", 13.5), ("Cerveza caña", 2.8), ("Botella de agua", 1.9)],
    "uk1": [("Contract drafting (hourly)", 210.0), ("Company filing fee", 85.0), ("Due diligence review", 1450.0),
            ("Courier and disbursements", 32.0), ("Trademark search", 195.0)],
    "uk2": [("Business cards (500)", 42.0), ("A2 posters (pack of 10)", 96.0), ("Flyers A5 (1000)", 78.0),
            ("Roll-up banner", 64.0), ("Design setup fee", 45.0), ("Delivery", 9.5)],
    "uk3": [("Cloud migration workshop", 1800.0), ("DevOps consulting (day)", 750.0), ("Security audit", 3200.0),
            ("Monitoring setup", 640.0), ("Travel expenses", 210.0)],
    "us4": [("Sourdough loaf", 8.5), ("Blueberry muffin", 3.75), ("Drip coffee", 2.9), ("Almond croissant", 4.5),
            ("Cinnamon roll", 4.25)],
}

# --------------------------------------------------------------------------- spec of the corpus
# id, template, vendor, currency, numstyle, datestyle, n_items, tax, discount_pct, extras
SPECS = [
    dict(id="inv01", tpl="A", v="de1", cur="EUR", num="eu", ds="dmy.", n=5, tax=[("MwSt.", 19)], disc=None),
    dict(id="inv02", tpl="A", v="fr1", cur="EUR", num="eu", ds="dmy/", n=4, tax=[("TVA", 20)], disc=10),
    dict(id="inv03", tpl="A", v="es1", cur="EUR", num="eu", ds="dmy/", n=5, tax=[("IVA", 21)], disc=None, scan="png"),
    dict(id="inv04", tpl="A", v="nl1", cur="EUR", num="us", ds="iso", n=44, tax=[("VAT", 21)], disc=None, multi=True),
    dict(id="inv05", tpl="B", v="us1", cur="USD", num="us", ds="long_us", n=6, tax=[("Sales tax", 8.25)], disc=5,
         scan="pdfimg"),
    dict(id="inv06", tpl="B", v="us2", cur="USD", num="us", ds="long_us", n=4, tax=[], disc=None),
    dict(id="inv07", tpl="B", v="us3", cur="USD", num="us", ds="mdy/", n=6, tax=[("State tax", 6.25), ("City tax", 2.0)],
         disc=None),
    dict(id="inv08", tpl="B", v="us2", cur="USD", num="us", ds="long_us", n=5, tax=[("Sales tax", 7.0)], disc=15,
         scan="pdfimg", hard=True),
    dict(id="rec09", tpl="C", v="br1", cur="BRL", num="eu", ds="dmy/", n=5, tax=[("ICMS", 12)], disc=None),
    dict(id="rec10", tpl="C", v="br2", cur="BRL", num="eu", ds="dmy/", n=4, tax=[("ISS", 5)], disc=None),
    dict(id="rec11", tpl="C", v="br2", cur="BRL", num="eu", ds="dmy/", n=6, tax=[("ISS", 5)], disc=None, scan="png",
         hard=True),
    dict(id="rec12", tpl="C", v="cafe1", cur="EUR", num="eu", ds="dmy/", n=6, mixed=[10, 21], disc=None),
    dict(id="inv13", tpl="D", v="uk1", cur="GBP", num="us", ds="long_uk", n=5, tax=[("VAT", 20)], disc=None),
    dict(id="inv14", tpl="D", v="uk2", cur="GBP", num="us", ds="long_uk", n=6, mixed=[20, 5], disc=None),
    dict(id="inv15", tpl="D", v="uk3", cur="GBP", num="us", ds="dmy/", n=4, tax=[("VAT", 20)], disc=10, scan="png"),
    dict(id="inv16", tpl="D", v="us1", cur="USD", num="us", ds="long_uk", n=5, tax=[], disc=None),
    dict(id="inv17", tpl="A", v="uk3", cur="GBP", num="us", ds="long_uk", n=3, tax=[("VAT", 20)], disc=None),
    dict(id="rec18", tpl="HAND", v="us4", cur="USD", num="us", ds="mdy/", n=4, tax=[("Tax", 6.25)], disc=None,
         scan="hand"),
    dict(id="inv19", tpl="A", v="br3", cur="BRL", num="eu", ds="dmy/", n=3, tax=[("ISS", 5)], disc=None),
    dict(id="inv20", tpl="B", v="de1", cur="EUR", num="eu", ds="dmy.", n=4, tax=[("MwSt.", 7), ], disc=None),
    # "trap" documents: the vendor's own document is internally inconsistent. Ground truth = what is PRINTED;
    # the pipeline is expected to extract it faithfully AND route it to human review.
    dict(id="inv21", tpl="A", v="de1", cur="EUR", num="eu", ds="dmy.", n=4, tax=[("MwSt.", 19)], disc=None, trap="total"),
    dict(id="inv22", tpl="D", v="uk2", cur="GBP", num="us", ds="long_uk", n=4, tax=[("VAT", 20)], disc=None, trap="iban"),
    dict(id="inv23", tpl="B", v="us3", cur="USD", num="us", ds="long_us", n=5, tax=[("Sales tax", 8.25)], disc=None,
         trap="line"),
]


def build_doc(spec: dict, idx: int) -> dict:
    rng = RNG
    v = VENDORS[spec["v"]]
    cat = CATALOG[spec["v"]]
    cur = spec["cur"]
    cust_name, cust_addr = rng.choice(CUSTOMERS[cur if cur in CUSTOMERS else "USD"])
    issue = date(2026, 1, 5) + timedelta(days=rng.randint(0, 300))
    if spec["ds"] == "mdy/" and issue.day <= 12:   # keep numeric US dates unambiguous
        issue = issue.replace(day=issue.day + 13)
    if spec["tpl"] in ("C", "HAND"):
        due = None
    else:
        due = issue + timedelta(days=rng.choice([14, 30, 30, 45, 60]))
    items = []
    n = spec["n"]
    for i in range(n):
        base_desc, price = cat[i % len(cat)] if not spec.get("multi") else cat[i % len(cat)]
        desc = base_desc if i < len(cat) else f"{base_desc} #{i // len(cat) + 1}"
        unit_price = D(str(price))
        if price < 0.1:
            qty = D(rng.randint(1200, 9000))
        elif spec["tpl"] in ("C", "HAND"):
            qty = D(rng.randint(1, 4))
        elif spec.get("multi"):
            qty = D(rng.randint(1, 12))
        else:
            qty = D(rng.choice([1, 1, 2, 3, 5, 8, 10]))
        if spec["v"] in ("br3", "uk1", "uk3", "us2") and "hour" in desc:
            qty = D(rng.choice(["1.5", "2", "3.5", "6"]))
        if cur == "USD" and unit_price < D("0.1"):
            amount = (qty * unit_price).quantize(D("0.01"), rounding=ROUND_HALF_UP)
        else:
            unit_price = q(unit_price)
            amount = q(qty * unit_price)
        it = dict(description=desc, quantity=float(qty), unit_price=float(unit_price) if unit_price >= D("0.01") else float(unit_price), amount=amount)
        if spec.get("mixed"):
            it["_rate"] = spec["mixed"][i % 2]
        items.append(it)
    if spec.get("trap") == "line":      # vendor typo: a printed line amount that is not qty x unit price
        items[1]["amount"] += D("5.00")
    subtotal = sum((it["amount"] for it in items), D("0"))
    discounts = []
    disc_total = D("0")
    if spec.get("disc"):
        da = q(subtotal * D(str(spec["disc"])) / 100)
        discounts.append(dict(label=f"Discount {spec['disc']}%" if v["lang"] == "en" else f"{LABELS[v['lang']]['disc']} {spec['disc']}%",
                              amount=da))
        disc_total = da
    tax_lines = []
    if spec.get("mixed"):
        for r in spec["mixed"]:
            base = sum((it["amount"] for it in items if it["_rate"] == r), D("0"))
            lbl = {"es": "IVA", "en": "VAT"}[v["lang"]]
            tax_lines.append(dict(label=f"{lbl} {r}%", rate=float(r), amount=q(base * D(str(r)) / 100)))
    else:
        base = subtotal - disc_total
        for lbl, r in spec.get("tax", []):
            tax_lines.append(dict(label=f"{lbl} {str(r).rstrip('0').rstrip('.') if isinstance(r, float) else r}%",
                                  rate=float(r), amount=q(base * D(str(r)) / 100)))
    total = subtotal - disc_total + sum((t["amount"] for t in tax_lines), D("0"))
    if spec.get("trap") == "total":     # vendor typo: printed grand total is 10.00 too high
        total += D("10.00")
    lang = v["lang"]
    terms = None
    if due:
        days = (due - issue).days
        terms = {"de": f"Zahlbar innerhalb von {days} Tagen netto", "fr": f"Paiement à {days} jours net",
                 "es": f"Pago a {days} días", "pt": f"Pagamento em {days} dias"}.get(lang, f"Net {days}")
    elif spec["tpl"] == "C":
        terms = {"pt": "Pago no cartão", "es": "Pagado con tarjeta"}[lang]
    else:
        terms = "Paid in cash"
    number = {"A": f"{rng.choice(['RE', 'F', 'INV'])}-2026-{rng.randint(100, 9999):04d}",
              "B": f"INV-{rng.randint(10000, 99999)}", "C": f"{rng.randint(100000, 999999)}",
              "D": f"{rng.choice(['SI', 'HPW', 'MC'])}{rng.randint(1000, 99999)}",
              "HAND": f"{rng.randint(100, 999):04d}"}[spec["tpl"]]
    return dict(spec=spec, vendor=v, customer=(cust_name, cust_addr), number=number, issue=issue, due=due,
                currency=cur, numstyle=spec["num"], datestyle=spec["ds"], items=items, subtotal=subtotal,
                discounts=discounts, tax_lines=tax_lines, total=total, terms=terms, lang=lang,
                iban=(v["iban"][:-1] + "3" if spec.get("trap") == "iban" else v["iban"]),   # vendor typo: bad checksum
                doctype="receipt" if spec["tpl"] in ("C", "HAND") else "invoice")


def ground_truth(doc: dict) -> dict:
    v = doc["vendor"]
    return {
        "document_type": doc["doctype"],
        "vendor": {"name": v["name"], "tax_id": v["tax_id"], "address": ", ".join(v["addr"])},
        "customer_name": doc["customer"][0] if doc["doctype"] == "invoice" else None,  # receipts print no customer
        "invoice_number": doc["number"],
        "issue_date": doc["issue"].isoformat(),
        "due_date": doc["due"].isoformat() if doc["due"] else None,
        "currency": doc["currency"],
        "line_items": [dict(description=i["description"], quantity=i["quantity"], unit_price=i["unit_price"],
                            amount=float(i["amount"])) for i in doc["items"]],
        "subtotal": float(doc["subtotal"]),
        "tax_lines": [dict(label=t["label"], rate=t["rate"], amount=float(t["amount"])) for t in doc["tax_lines"]],
        "discounts": [dict(label=d["label"], amount=float(d["amount"])) for d in doc["discounts"]],
        "total": float(doc["total"]),
        "payment_terms": doc["terms"],
        "iban": doc["iban"],
    }


# --------------------------------------------------------------------------- renderers
def money_cols(doc, it):
    ns = doc["numstyle"]
    up = it["unit_price"]
    upd = D(str(up))
    unit_s = fmt_money(upd, doc) if upd >= D("0.1") else fmt_money(upd, doc).replace(fmt_num(upd, ns), f"{up:.3f}".replace(".", "," if ns == "eu" else "."))
    return fmt_qty(D(str(it["quantity"])), ns), unit_s, fmt_money(it["amount"], doc)


def tpl_A(c: canvas.Canvas, doc: dict, L: dict, W, H):
    """Classic left-aligned European invoice. Handles multi-page."""
    v = doc["vendor"]
    items = doc["items"]
    per_first, per_next = (24, 34) if doc["spec"].get("multi") else (60, 60)
    pages = [items[:per_first]]
    rest = items[per_first:]
    while rest:
        pages.append(rest[:per_next])
        rest = rest[per_next:]
    total_pages = len(pages)
    for pi, chunk in enumerate(pages):
        y = H - 22 * mm
        if pi == 0:
            c.setFont("Helvetica-Bold", 17); c.drawString(20 * mm, y, v["name"])
            c.setFont("Helvetica", 9)
            for ln in v["addr"]:
                y -= 4.6 * mm; c.drawString(20 * mm, y, ln)
            if v["tax_id"]:
                y -= 4.6 * mm; c.drawString(20 * mm, y, f"{L['taxid']}: {v['tax_id']}")
            c.setFont("Helvetica-Bold", 22); c.drawRightString(W - 20 * mm, H - 22 * mm, L["inv"])
            c.setFont("Helvetica", 9.5)
            meta = [(L["no"], doc["number"]), (L["date"], fmt_date(doc["issue"], doc["datestyle"]))]
            if doc["due"]:
                meta.append((L["due"], fmt_date(doc["due"], doc["datestyle"])))
            my = H - 32 * mm
            for k, val in meta:
                c.drawRightString(W - 62 * mm, my, k + ":"); c.drawString(W - 58 * mm, my, val); my -= 5 * mm
            y = H - 72 * mm
            c.setFont("Helvetica-Bold", 9); c.drawString(20 * mm, y, L["billto"].upper())
            c.setFont("Helvetica", 10)
            cn, ca = doc["customer"]
            c.drawString(20 * mm, y - 5 * mm, cn)
            for k, ln in enumerate(ca):
                c.drawString(20 * mm, y - (10 + 4.8 * k) * mm, ln)
            y -= 32 * mm
        else:
            c.setFont("Helvetica-Bold", 11); c.drawString(20 * mm, y, f"{v['name']} - {L['inv']} {doc['number']}")
            y -= 12 * mm
        # table header
        c.setFillColor(colors.HexColor("#e9edf2")); c.rect(20 * mm, y - 2 * mm, W - 40 * mm, 7 * mm, stroke=0, fill=1)
        c.setFillColor(colors.black); c.setFont("Helvetica-Bold", 9)
        c.drawString(22 * mm, y, L["desc"]); c.drawRightString(112 * mm, y, L["qty"])
        c.drawRightString(150 * mm, y, L["unit"]); c.drawRightString(W - 22 * mm, y, L["amt"])
        y -= 8 * mm
        c.setFont("Helvetica", 9.5)
        for it in chunk:
            qty, unit, amt = money_cols(doc, it)
            c.drawString(22 * mm, y, it["description"]); c.drawRightString(112 * mm, y, qty)
            c.drawRightString(150 * mm, y, unit); c.drawRightString(W - 22 * mm, y, amt)
            c.setStrokeColor(colors.HexColor("#d5d9de")); c.line(20 * mm, y - 2 * mm, W - 20 * mm, y - 2 * mm)
            y -= 6.2 * mm
        if pi < total_pages - 1:
            c.setFont("Helvetica-Oblique", 8.5); c.drawString(22 * mm, y - 2 * mm, "... continued on next page")
        else:
            y -= 4 * mm
            c.setFont("Helvetica", 10)
            rows = [(L["sub"], doc["subtotal"])]
            rows += [(d["label"], -d["amount"]) for d in doc["discounts"]]
            rows += [(t["label"], t["amount"]) for t in doc["tax_lines"]]
            for lab, val in rows:
                c.drawRightString(150 * mm, y, lab); c.drawRightString(W - 22 * mm, y, fmt_money(val, doc)); y -= 5.5 * mm
            c.setFont("Helvetica-Bold", 11.5); c.line(100 * mm, y + 3.5 * mm, W - 20 * mm, y + 3.5 * mm)
            y -= 1.5 * mm
            c.drawRightString(150 * mm, y, L["total"]); c.drawRightString(W - 22 * mm, y, fmt_money(doc["total"], doc))
            y -= 16 * mm
            c.setFont("Helvetica", 9)
            if doc["terms"]:
                c.drawString(20 * mm, y, f"{L['terms']}: {doc['terms']}"); y -= 5 * mm
            if doc["iban"]:
                c.drawString(20 * mm, y, f"{L['bank']}: IBAN {doc['iban']}")
        c.setFont("Helvetica", 8); c.setFillColor(colors.grey)
        c.drawCentredString(W / 2, 12 * mm, f"{L['page']} {pi + 1} / {total_pages}  -  {v['name']}")
        c.setFillColor(colors.black)
        if pi < total_pages - 1:
            c.showPage()


def tpl_B(c, doc, L, W, H):
    """Modern US layout with coloured banner."""
    v = doc["vendor"]
    c.setFillColor(colors.HexColor("#1f3a5f")); c.rect(0, H - 42 * mm, W, 42 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 20); c.drawString(18 * mm, H - 20 * mm, v["name"])
    c.setFont("Helvetica", 9)
    c.drawString(18 * mm, H - 27 * mm, " | ".join(v["addr"][:2]))
    if v["tax_id"]:
        c.drawString(18 * mm, H - 32 * mm, f"{L['taxid']} {v['tax_id']}" if doc["lang"] != "de" else f"{L['taxid']}: {v['tax_id']}")
    c.setFont("Helvetica-Bold", 26); c.drawRightString(W - 18 * mm, H - 22 * mm, L["inv"])
    c.setFillColor(colors.black)
    y = H - 56 * mm
    c.setFont("Helvetica-Bold", 9); c.setFillColor(colors.HexColor("#1f3a5f")); c.drawString(18 * mm, y, L["billto"].upper())
    c.setFillColor(colors.black); c.setFont("Helvetica", 10)
    cn, ca = doc["customer"]
    c.drawString(18 * mm, y - 5.5 * mm, cn)
    for k, ln in enumerate(ca):
        c.drawString(18 * mm, y - (11 + 5 * k) * mm, ln)
    c.setFont("Helvetica", 10)
    meta = [(L["no"], doc["number"]), (L["date"], fmt_date(doc["issue"], doc["datestyle"]))]
    if doc["due"]:
        meta.append((L["due"], fmt_date(doc["due"], doc["datestyle"])))
    for k, (a, b) in enumerate(meta):
        c.setFont("Helvetica-Bold", 9.5); c.drawString(120 * mm, y - 5.5 * k * mm, a)
        c.setFont("Helvetica", 9.5); c.drawString(155 * mm, y - 5.5 * k * mm, b)
    y -= 32 * mm
    c.setFillColor(colors.HexColor("#1f3a5f")); c.rect(18 * mm, y - 2.5 * mm, W - 36 * mm, 8 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 9)
    c.drawString(20 * mm, y, L["desc"]); c.drawRightString(115 * mm, y, L["qty"])
    c.drawRightString(152 * mm, y, L["unit"]); c.drawRightString(W - 20 * mm, y, L["amt"])
    c.setFillColor(colors.black); y -= 9 * mm
    c.setFont("Helvetica", 9.5)
    for k, it in enumerate(doc["items"]):
        if k % 2 == 0:
            c.setFillColor(colors.HexColor("#f2f5f9")); c.rect(18 * mm, y - 2.2 * mm, W - 36 * mm, 7 * mm, stroke=0, fill=1)
            c.setFillColor(colors.black)
        qty, unit, amt = money_cols(doc, it)
        c.drawString(20 * mm, y, it["description"]); c.drawRightString(115 * mm, y, qty)
        c.drawRightString(152 * mm, y, unit); c.drawRightString(W - 20 * mm, y, amt)
        y -= 7 * mm
    y -= 4 * mm
    rows = [(L["sub"], doc["subtotal"])]
    rows += [(d["label"], -d["amount"]) for d in doc["discounts"]]
    rows += [(t["label"], t["amount"]) for t in doc["tax_lines"]]
    c.setFont("Helvetica", 10)
    for lab, val in rows:
        c.drawString(115 * mm, y, lab); c.drawRightString(W - 20 * mm, y, fmt_money(val, doc)); y -= 6 * mm
    y -= 1 * mm
    c.setFillColor(colors.HexColor("#1f3a5f")); c.rect(110 * mm, y - 3 * mm, W - 128 * mm, 9 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold", 11)
    c.drawString(115 * mm, y, L["total"]); c.drawRightString(W - 20 * mm, y, fmt_money(doc["total"], doc))
    c.setFillColor(colors.black); c.setFont("Helvetica", 9)
    y -= 18 * mm
    if doc["terms"]:
        c.drawString(18 * mm, y, f"{L['terms']}: {doc['terms']}"); y -= 5 * mm
    if doc["iban"]:
        c.drawString(18 * mm, y, f"IBAN: {doc['iban']}")
    else:
        c.drawString(18 * mm, y, "Please remit payment by ACH or check. Thank you for your business!")


def tpl_D(c, doc, L, W, H):
    """UK boxed layout, remittance box at the bottom."""
    v = doc["vendor"]
    c.setFont("Helvetica-Bold", 24); c.setFillColor(colors.HexColor("#444444"))
    c.drawString(15 * mm, H - 24 * mm, "Tax Invoice" if doc["currency"] == "GBP" else "Invoice")
    c.setFillColor(colors.black)
    c.setStrokeColor(colors.HexColor("#555555"))
    c.rect(15 * mm, H - 66 * mm, 88 * mm, 32 * mm)
    c.rect(107 * mm, H - 66 * mm, W - 122 * mm, 32 * mm)
    c.setFont("Helvetica-Bold", 10); c.drawString(18 * mm, H - 39 * mm, "From")
    c.setFont("Helvetica-Bold", 10.5); c.drawString(18 * mm, H - 45 * mm, v["name"])
    c.setFont("Helvetica", 9)
    for k, ln in enumerate(v["addr"]):
        c.drawString(18 * mm, H - (50 + 4.2 * k) * mm, ln)
    if v["tax_id"]:
        c.drawString(18 * mm, H - (50 + 4.2 * len(v["addr"])) * mm, f"VAT Reg: {v['tax_id']}" if doc["currency"] == "GBP" else f"Tax ID: {v['tax_id']}")
    c.setFont("Helvetica-Bold", 10); c.drawString(110 * mm, H - 39 * mm, "Invoice details")
    c.setFont("Helvetica", 9.5)
    meta = [("Invoice number", doc["number"]), ("Invoice date", fmt_date(doc["issue"], doc["datestyle"]))]
    if doc["due"]:
        meta.append(("Payment due", fmt_date(doc["due"], doc["datestyle"])))
    for k, (a, b) in enumerate(meta):
        c.drawString(110 * mm, H - (46 + 5.5 * k) * mm, a); c.drawRightString(W - 18 * mm, H - (46 + 5.5 * k) * mm, b)
    cn, ca = doc["customer"]
    c.setFont("Helvetica-Bold", 10); c.drawString(15 * mm, H - 76 * mm, "Invoice to")
    c.setFont("Helvetica", 10); c.drawString(15 * mm, H - 81.5 * mm, cn)
    for k, ln in enumerate(ca):
        c.drawString(15 * mm, H - (86.5 + 4.8 * k) * mm, ln)
    y = H - 105 * mm
    c.setFillColor(colors.HexColor("#d9d9d9")); c.rect(15 * mm, y - 2.5 * mm, W - 30 * mm, 7.5 * mm, stroke=0, fill=1)
    c.setFillColor(colors.black); c.setFont("Helvetica-Bold", 9)
    c.drawString(17 * mm, y, "Item"); c.drawRightString(108 * mm, y, "Quantity"); c.drawRightString(145 * mm, y, "Price")
    c.drawRightString(W - 17 * mm, y, "Line total"); y -= 8.5 * mm
    c.setFont("Helvetica", 9.5)
    mixed = doc["spec"].get("mixed")
    for it in doc["items"]:
        qty, unit, amt = money_cols(doc, it)
        c.drawString(17 * mm, y, it["description"] + (f"  ({it['_rate']}%)" if mixed else ""))
        c.drawRightString(108 * mm, y, qty); c.drawRightString(145 * mm, y, unit); c.drawRightString(W - 17 * mm, y, amt)
        y -= 6.5 * mm
    c.line(15 * mm, y + 2.5 * mm, W - 15 * mm, y + 2.5 * mm); y -= 4 * mm
    rows = [("Net total", doc["subtotal"])]
    rows += [(d["label"], -d["amount"]) for d in doc["discounts"]]
    rows += [(t["label"], t["amount"]) for t in doc["tax_lines"]]
    c.setFont("Helvetica", 10)
    for lab, val in rows:
        c.drawRightString(145 * mm, y, lab); c.drawRightString(W - 17 * mm, y, fmt_money(val, doc)); y -= 5.8 * mm
    c.setFont("Helvetica-Bold", 12); y -= 1 * mm
    c.drawRightString(145 * mm, y, "Amount payable"); c.drawRightString(W - 17 * mm, y, fmt_money(doc["total"], doc))
    c.rect(15 * mm, 22 * mm, W - 30 * mm, 30 * mm)
    c.setFont("Helvetica-Bold", 9.5); c.drawString(18 * mm, 47 * mm, "Remittance advice")
    c.setFont("Helvetica", 9)
    c.drawString(18 * mm, 41 * mm, f"Payment terms: {doc['terms']}" if doc["terms"] else "")
    if doc["iban"]:
        c.drawString(18 * mm, 35.5 * mm, f"IBAN: {doc['iban']}")
    c.drawString(18 * mm, 30 * mm, f"Please quote {doc['number']} with your payment.")


def tpl_C(c_unused, doc, L, W, H):  # never called: receipt handled by render_receipt
    raise NotImplementedError


def render_receipt(path: Path, doc: dict, L: dict):
    """Thermal-printer style narrow receipt, monospace."""
    v = doc["vendor"]
    n_lines = 22 + len(doc["items"]) * 2 + len(doc["tax_lines"]) + len(doc["discounts"])
    Wr = 80 * mm
    Hr = max(120 * mm, n_lines * 4.4 * mm + 20 * mm)
    c = canvas.Canvas(str(path), pagesize=(Wr, Hr))
    y = Hr - 10 * mm
    cols = 38

    def line(txt, bold=False, center=False, size=7.6):
        nonlocal y
        c.setFont("Courier-Bold" if bold else "Courier", size)
        if center:
            c.drawCentredString(Wr / 2, y, txt)
        else:
            c.drawString(4 * mm, y, txt)
        y -= 3.7 * mm

    def lr(left, right, bold=False):
        line(left[: cols - len(right) - 1].ljust(cols - len(right)) + right, bold)

    line(v["name"].upper(), True, True, 9)
    for ln in v["addr"][:2]:
        line(ln, center=True)
    if v["tax_id"]:
        line(v["tax_id"], center=True)
    line("-" * cols)
    line(f"{L['rec']} #{doc['number']}", True)
    line(f"{L['date']}: {fmt_date(doc['issue'], doc['datestyle'])}")
    line("-" * cols)
    ns = doc["numstyle"]
    for it in doc["items"]:
        qty, unit, amt = money_cols(doc, it)
        line(it["description"][:cols])
        lr(f"  {qty} x {unit}" + (f" ({it['_rate']}%)" if it.get("_rate") else ""), amt)
    line("-" * cols)
    lr(L["sub"], fmt_money(doc["subtotal"], doc))
    for d in doc["discounts"]:
        lr(d["label"], fmt_money(-d["amount"], doc))
    for t in doc["tax_lines"]:
        lr(t["label"], fmt_money(t["amount"], doc))
    line("=" * cols)
    lr(L["total"].upper(), fmt_money(doc["total"], doc), True)
    line("=" * cols)
    if doc["terms"]:
        line(doc["terms"], center=True)
    line("Obrigado pela preferência!" if doc["lang"] == "pt" else "Gracias por su visita" if doc["lang"] == "es" else "Thank you!", center=True)
    c.showPage(); c.save()


TEMPLATES = {"A": tpl_A, "B": tpl_B, "D": tpl_D}


def render_pdf(path: Path, doc: dict):
    L = LABELS[doc["lang"]]
    if doc["spec"]["tpl"] == "C":
        render_receipt(path, doc, L)
        return
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle(f"{L['inv']} {doc['number']}")
    W, H = A4
    TEMPLATES[doc["spec"]["tpl"]](c, doc, L, W, H)
    c.showPage(); c.save()


# --------------------------------------------------------------------------- scan simulation
def degrade(img: Image.Image, hard: bool, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = img.convert("L")
    angle = float(rng.uniform(1.0, 2.6) * rng.choice([-1, 1]))
    if hard:
        angle *= 1.6
    bg = 235
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=bg)
    img = img.filter(ImageFilter.GaussianBlur(0.9 if hard else 0.6))
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape
    a = 235 + (a - 235) * (0.82 if hard else 0.9)           # lower contrast
    yy, xx = np.mgrid[0:h, 0:w]
    vign = 1 - 0.14 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    grad = 1 - 0.10 * (xx / w)                                # uneven lighting
    a = a * vign * grad
    a += rng.normal(0, 9 if hard else 6, a.shape)             # sensor noise
    spots = rng.random(a.shape) > 0.9993                      # dust specks
    a[spots] -= 90
    a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a, "L").convert("RGB")


def pdf_to_images(pdf: Path, dpi=150) -> list[Image.Image]:
    out = []
    with pymupdf.open(pdf) as d:
        for p in d:
            pix = p.get_pixmap(dpi=dpi)
            out.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return out


def render_handwritten(path: Path, doc: dict):
    """Handwriting-style receipt drawn with Ink Free on a paper-coloured background."""
    rng = random.Random(7)
    W, Hh = 900, 1250
    img = Image.new("RGB", (W, Hh), (247, 243, 228))
    dr = ImageDraw.Draw(img)
    for yy in range(140, Hh, 52):                               # ruled lines
        dr.line([(40, yy), (W - 40, yy)], fill=(190, 205, 225), width=2)
    dr.line([(110, 0), (110, Hh)], fill=(225, 150, 150), width=2)
    font = ImageFont.truetype("C:/Windows/Fonts/Inkfree.ttf", 40)
    big = ImageFont.truetype("C:/Windows/Fonts/Inkfree.ttf", 54)
    ink = (28, 42, 120)

    def put(x, y, s, f=font):
        dr.text((x + rng.randint(-3, 3), y + rng.randint(-4, 4)), s, font=f, fill=ink)

    v = doc["vendor"]
    put(130, 40, v["name"], big)
    put(130, 98 + 0, f"{v['addr'][0]}, {v['addr'][1]}")
    y = 190
    put(130, y, f"Receipt No. {doc['number']}"); y += 52
    put(130, y, f"Date: {fmt_date(doc['issue'], doc['datestyle'])}"); y += 78
    for it in doc["items"]:
        qty = fmt_qty(D(str(it["quantity"])), "us")
        unit = f"{it['unit_price']:.2f}"
        put(130, y, f"{qty} x {it['description']} @ {unit}")
        put(700, y, f"{it['amount']}"); y += 52
    y += 20
    put(130, y, "Subtotal"); put(700, y, f"{doc['subtotal']}"); y += 52
    for t in doc["tax_lines"]:
        put(130, y, f"{t['label']}"); put(700, y, f"{t['amount']}"); y += 52
    dr.line([(130, y), (W - 60, y)], fill=ink, width=3); y += 8
    put(130, y, "TOTAL", big); put(660, y, f"${doc['total']}", big); y += 80
    put(130, y, "Paid in cash - thank you!")
    img.save(path)  # clean render; degraded below


def make_scan_variant(doc: dict, pdf_path: Path, out_base: Path, kind: str, seed: int):
    hard = bool(doc["spec"].get("hard"))
    if kind == "hand":
        tmp = out_base.with_suffix(".tmp.png")
        render_handwritten(tmp, doc)
        img = degrade(Image.open(tmp), False, seed)
        tmp.unlink()
        img = img.rotate(-1.2, expand=True, fillcolor=(235, 235, 235))
        img.save(out_base.with_suffix(".jpg"), quality=60)
        return out_base.with_suffix(".jpg")
    pages = [degrade(im, hard, seed + i) for i, im in enumerate(pdf_to_images(pdf_path, 150))]
    if kind == "png":
        if len(pages) == 1:
            pages[0].save(out_base.with_suffix(".png"))
            return out_base.with_suffix(".png")
        raise ValueError("multi-page png not supported")
    # image-only PDF (no text layer): embed JPEG pages
    dst = out_base.with_suffix(".pdf")
    tmp_imgs = []
    d = pymupdf.open()
    for i, im in enumerate(pages):
        p = out_base.parent / f"_tmp_{i}.jpg"
        im.save(p, quality=62); tmp_imgs.append(p)
        page = d.new_page(width=im.width * 72 / 150, height=im.height * 72 / 150)
        page.insert_image(page.rect, filename=str(p))
    d.save(dst); d.close()
    for p in tmp_imgs:
        p.unlink()
    return dst


def main():
    for d in (INBOX, GT):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    work = ROOT / "data" / "_work"
    work.mkdir(exist_ok=True)
    manifest = []
    for i, spec in enumerate(SPECS):
        doc = build_doc(spec, i)
        gt = ground_truth(doc)
        scan = spec.get("scan")
        tmp_pdf = work / f"{spec['id']}.pdf"
        if scan == "hand":
            out = make_scan_variant(doc, tmp_pdf, INBOX / spec["id"], "hand", 100 + i)
        else:
            render_pdf(tmp_pdf, doc)
            if scan:
                out = make_scan_variant(doc, tmp_pdf, INBOX / spec["id"], scan, 100 + i)
            else:
                out = INBOX / f"{spec['id']}.pdf"
                shutil.copy(tmp_pdf, out)
        gt["_meta"] = {"file": out.name, "template": spec["tpl"], "scan": scan, "duplicate_of": None,
                       "expected_review": spec.get("trap"), "pages": len(pdf_to_images(tmp_pdf, 20)) if scan != "hand" else 1}
        (GT / f"{out.stem}.json").write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
        manifest.append(gt["_meta"] | {"id": spec["id"]})
        if spec["id"] == "inv02":   # a re-sent copy: same content, different file name and bytes
            dup = INBOX / "inv02_resend_copy.pdf"
            render_pdf(dup, doc)
            g2 = json.loads(json.dumps(gt))
            g2["_meta"] = {"file": dup.name, "template": "A", "scan": None, "duplicate_of": out.name, "pages": 1}
            (GT / f"{dup.stem}.json").write_text(json.dumps(g2, indent=2, ensure_ascii=False), encoding="utf-8")
            manifest.append(g2["_meta"] | {"id": "inv02_dup"})
    shutil.rmtree(work)
    (ROOT / "data" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {len(manifest)} files to {INBOX}")


if __name__ == "__main__":
    main()
