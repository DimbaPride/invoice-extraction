"""Turn an input file into either a text layer or page images for the LLM."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber
import pymupdf
from PIL import Image

PDF_EXT = {".pdf"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}
SUPPORTED = PDF_EXT | IMG_EXT
MIN_CHARS_PER_PAGE = 80     # below this a PDF page is treated as a scan
MAX_PAGES = 12
MAX_SIDE_PX = 2000
RENDER_DPI = 130


@dataclass
class Prepared:
    path: Path
    mode: str                      # "text" | "image"
    pages: int
    text: str | None = None        # text-layer text, pages separated by markers
    images: list[Path] = field(default_factory=list)
    note: str = ""


def extract_text_layer(path: Path) -> tuple[list[str], int]:
    pages = []
    with pdfplumber.open(path) as pdf:
        n = len(pdf.pages)
        for p in pdf.pages[:MAX_PAGES]:
            pages.append(p.extract_text(layout=True) or "")
    return pages, n


def render_pdf_pages(path: Path, dest: Path, dpi: int = RENDER_DPI) -> list[Path]:
    out = []
    with pymupdf.open(path) as d:
        for i, page in enumerate(d):
            if i >= MAX_PAGES:
                break
            p = dest / f"{path.stem}_p{i + 1}.png"
            page.get_pixmap(dpi=dpi).save(p)
            out.append(p)
    return out


def prepare_image(path: Path, dest: Path) -> Path:
    """Downscale very large photos and convert exotic formats so every backend accepts them."""
    im = Image.open(path)
    im.load()
    ext = path.suffix.lower()
    need = ext not in {".png", ".jpg", ".jpeg", ".webp"} or max(im.size) > MAX_SIDE_PX
    if not need:
        return path
    im = im.convert("RGB")
    if max(im.size) > MAX_SIDE_PX:
        s = MAX_SIDE_PX / max(im.size)
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    out = dest / f"{path.stem}_prepared.png"
    im.save(out)
    return out


def prepare(path: Path, workdir: Path) -> Prepared:
    workdir.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext in IMG_EXT:
        return Prepared(path, "image", 1, images=[prepare_image(path, workdir)], note="image file")
    if ext not in PDF_EXT:
        raise ValueError(f"unsupported file type: {ext}")
    pages, n = extract_text_layer(path)
    chars = sum(len(t.strip()) for t in pages)
    if pages and chars / max(len(pages), 1) >= MIN_CHARS_PER_PAGE:
        text = "\n".join(f"===== PAGE {i} of {n} =====\n{t}" for i, t in enumerate(pages, 1))
        return Prepared(path, "text", n, text=text, note="text layer")
    return Prepared(path, "image", n, images=render_pdf_pages(path, workdir), note="no text layer: rendered pages")
