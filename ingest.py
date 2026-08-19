
import logging
import re
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

import config

log = logging.getLogger("ingest")

HTML_TAGS_TO_DROP = ["script", "style", "nav", "header", "footer", "form", "noscript"]

# (x0, y0, x1, y1, text)
Cell = tuple[float, float, float, float, str]
Row = dict  # {"y0": float, "y1": float, "items": [(x0, x1, text)]}


def detect_level(text: str, filename: str) -> str:
    fn = filename.lower()
    fn_has_grad = re.search(r"\bgraduate", fn) or any(k in fn for k in ["master", "2nd cycle"])
    fn_has_undergrad = any(k in fn for k in ["undergraduate", "undergrduate", "bachelor", "1st cycle"])
    if fn_has_grad and fn_has_undergrad:
        return "both"
    if fn_has_undergrad:
        return "undergraduate"
    if fn_has_grad:
        return "graduate"
    t = text.lower()
    has_grad = any(k in t for k in ["graduate", "graduate studies", "master", "2nd cycle", "assistantships"])
    has_undergrad = any(k in t for k in ["undergraduate", "bachelor", "1st cycle"])
    if has_grad and has_undergrad:
        return "both"
    if has_grad:
        return "graduate"
    if has_undergrad:
        return "undergraduate"
    return "both"


def detect_year(filename: str, text: str = "") -> str:
    """Detect academic year (e.g. 2026-2027) from filename, then content."""
    sep = r"[-/\u2013\u2014]"  # hyphen, slash, en-dash, em-dash
    patterns = [
        re.compile(r"(20\d{2})" + sep + r"(20\d{2}|2\d)"),  # 2026-2027 | 2026-27
        re.compile(r"(\d{2})" + sep + r"(\d{2})"),  # 26-27 (fallback)
    ]

    def academic_year(a: str, b: str) -> str | None:
        a = int(a)
        b = int(b)
        if b < 100:  # "26-27" -> 2026-2027
            b += 2000 if a >= 100 else 2000
        if a < 100:  # normalize 26 -> 2026
            a += 2000
        if not (2000 <= a <= 2100) or not (2000 <= b <= 2100):
            return None
        if a < 2020:  # reject ranges like "grades 10-11"
            return None
        if b - a not in (1, 2):  # academic years span 1-2 years
            return None
        return f"{a}-{b}"

    for source in (filename, text):
        for pat in patterns:
            m = pat.search(source)
            if m:
                result = academic_year(m.group(1), m.group(2))
                if result:
                    return result
    return ""


def detect_doc_type(filename: str) -> str:
    t = filename.lower()
    if "tuition" in t or "fees" in t or "cost of credit" in t:
        return "tuition"
    if "scholarship" in t or "financial aid" in t or "assistantships" in t:
        return "scholarship"
    if "admission" in t or "admissions" in t:
        return "admission"
    return "catalog"


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def _line_cells(page) -> list[Cell]:
    """Cells = text line boxes from PyMuPDF's structured extraction."""
    cells: list[Cell] = []
    data = page.get_text("dict")
    for block in data.get("blocks", []):
        if block.get("type") != 0:  # only text blocks
            continue
        for line in block.get("lines", []):
            bbox = line["bbox"]
            text = "".join(span.get("text", "") for span in line.get("spans", [])).strip()
            if text:
                cells.append((bbox[0], bbox[1], bbox[2], bbox[3], text))
    return cells


def _ocr_cells(page, ocr) -> list[Cell]:
    """Cells = OCR line boxes from RapidOCR (fallback for vector-only PDFs)."""
    import numpy as np

    pix = page.get_pixmap(dpi=300)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    gray = np.dot(img[..., :3], [0.299, 0.587, 0.114]).astype(np.uint8)
    result, _ = ocr(gray)
    cells: list[Cell] = []
    for item in result or []:
        pts, text, score = item
        text = text.strip()
        if not _is_clean_ocr(text, score):
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cells.append((min(xs), min(ys), max(xs), max(ys), text))
    return cells


def _page_tolerance(cells: list[Cell], ocr_mode: bool) -> float:
    """Vertical tolerance used to group cells into rows.

    - OCR pages: cells of one row can be detected tens of pixels apart (OCR
      measures each cell box independently), so derive the tolerance from the
      observed row pitch (median spacing between well-separated y0 values).
    - Text pages: PyMuPDF line boxes are baseline-accurate, so half the median
      line height is enough.
    """
    import statistics

    heights = [c[3] - c[1] for c in cells]
    med_h = statistics.median(heights)
    if not ocr_mode:
        return 0.5 * med_h
    ys = sorted(set(round(c[1]) for c in cells))
    gaps = [ys[i + 1] - ys[i] for i in range(len(ys) - 1)]
    row_pitch_gaps = [g for g in gaps if g > 1.5 * med_h]
    if len(row_pitch_gaps) >= 3:
        return 0.5 * statistics.median(row_pitch_gaps)
    return 0.5 * med_h


def _cluster_rows(cells: list[Cell], tolerance: float) -> list[Row]:
    """Group cell boxes into rows by vertical proximity.

    Each cell joins the nearest existing row whose mean y0 is within
    `tolerance`. This keeps a row's cells together even when OCR reports them
    at slightly different y-offsets, while never merging genuinely different
    rows (their y0 spacing exceeds the tolerance).
    """
    rows: list[Row] = []
    for x0, y0, x1, y1, text in sorted(cells, key=lambda c: (c[1], c[0])):
        best = None
        best_d = float("inf")
        for r in rows:
            d = abs(y0 - r["yc"])
            if d <= tolerance and d < best_d:
                best, best_d = r, d
        if best is not None:
            best["items"].append((x0, y0, x1, text))
            best["items"].sort(key=lambda it: it[0])
            n = len(best["items"])
            best["yc"] = ((n - 1) * best["yc"] + y0) / n
        else:
            rows.append({"y0": y0, "yc": y0, "items": [(x0, y0, x1, text)]})
    rows.sort(key=lambda r: r["y0"])
    return rows


def _split_overmerged(rows: list[Row], split_gap: float) -> list[Row]:
    """Safety net: split any row whose cells have a large internal y0 gap.

    Guards against OCR pages where adjacent rows are closer than the
    tolerance (defensive; should rarely fire).
    """
    out: list[Row] = []
    for r in rows:
        items = sorted(r["items"], key=lambda it: (it[1], it[0]))
        groups: list[list] = []
        cur = [items[0]]
        for it in items[1:]:
            if it[1] - cur[-1][1] > split_gap:
                groups.append(cur)
                cur = [it]
            else:
                cur.append(it)
        groups.append(cur)
        for g in groups:
            g.sort(key=lambda it: it[0])
            if len(g) == len(items):
                out.append(r)
            else:
                out.append(
                    {
                        "y0": min(it[1] for it in g),
                        "yc": sum(it[1] for it in g) / len(g),
                        "items": g,
                    }
                )
    out.sort(key=lambda r: r["y0"])
    return out


def _align_rows(rows: list[Row]) -> list[tuple[float, list[str]]]:
    """Map each row's cells onto shared column slots.

    The column template is the longest row that contains a digit, so merged
    header rows (which are alphabetic) never set the column count. Empty cells
    are preserved: a row missing a column keeps an empty slot, so values never
    shift left and get misaligned with the header.
    """
    if not rows:
        return []
    data_rows = [r for r in rows if any(any(c.isdigit() for c in it[3]) for it in r["items"])]
    if not data_rows:
        return [(r["y0"], [it[3] for it in r["items"]]) for r in rows]
    template = max(data_rows, key=lambda r: len(r["items"]))
    col_starts = [it[0] for it in template["items"]]
    aligned: list[tuple[float, list[str]]] = []
    for r in rows:
        slots: list[list[str]] = [[] for _ in col_starts]
        for x0, _y0, _x1, text in r["items"]:
            idx = min(range(len(col_starts)), key=lambda i: abs(col_starts[i] - x0))
            slots[idx].append(text)
        aligned.append((r["y0"], [" ".join(s) if s else "" for s in slots]))
    return aligned


def _render_blocks(aligned: list[tuple[float, list[str]]]) -> list[tuple[float, str]]:
    """Split aligned rows into Markdown tables (>=2 filled cells) + prose."""
    blocks: list[tuple[float, str]] = []
    prose: list[str] = []
    prose_y = 0.0
    table: list[list[str]] = []
    table_y = 0.0

    def flush_prose() -> None:
        nonlocal prose
        if prose:
            blocks.append((prose_y, "\n".join(prose)))
            prose = []

    def flush_table() -> None:
        nonlocal table
        if table:
            ncols = max(len(r) for r in table)
            padded = [r + [""] * (ncols - len(r)) for r in table]
            md = [
                "| " + " | ".join(padded[0]) + " |",
                "| " + " | ".join(["---"] * ncols) + " |",
            ]
            md += ["| " + " | ".join(r) + " |" for r in padded[1:]]
            blocks.append((table_y, "\n".join(md)))
            table = []

    for y0, row in aligned:
        filled = [c for c in row if c]
        if len(filled) >= 2:
            flush_prose()
            if not table:
                table_y = y0
            table.append(row)
        else:
            flush_table()
            if filled:
                if not prose:
                    prose_y = y0
                prose.append(filled[0])
    flush_prose()
    flush_table()
    blocks.sort(key=lambda b: b[0])
    return blocks


def _reconstruct_markdown(cells: list[Cell], ocr_mode: bool) -> list[tuple[float, str]]:
    if not cells:
        return []
    import statistics

    tol = _page_tolerance(cells, ocr_mode)
    rows = _split_overmerged(_cluster_rows(cells, tol), 0.9 * statistics.median(c[3] - c[1] for c in cells))
    return _render_blocks(_align_rows(rows))


def _table_markdown(rows: list[list[str]]) -> str:
    """Render a grid (from find_tables().extract()) as a Markdown table."""
    rows = [[("" if c is None else str(c)).strip() for c in row] for row in rows]
    rows = [r for r in rows if any(c for c in r)]
    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    padded = [r + [""] * (ncols - len(r)) for r in rows]
    md = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * ncols) + " |",
    ]
    md += ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join(md)


def _inside_table(cell: Cell, rects: list[tuple[float, float, float, float]]) -> bool:
    """True when the cell's center falls inside one of the table rectangles."""
    cx = (cell[0] + cell[2]) / 2
    cy = (cell[1] + cell[3]) / 2
    for rx0, ry0, rx1, ry1 in rects:
        if rx0 - 2 <= cx <= rx1 + 2 and ry0 - 2 <= cy <= ry1 + 2:
            return True
    return False


def extract_pdf(path: Path) -> str:
    """Extract page content preserving table rows/columns.

    - Embedded-text pages: find_tables() + row reconstruction for the rest.
    - Vector-only pages: OCR fallback + row reconstruction.
    - Same-schema tables on later pages are merged (multi-page tables).
    """
    doc = pymupdf.open(path)
    ocr = None
    parts: list[tuple[int, float, str]] = []  # (page, y0, markdown)
    active_table: list | None = None  # [col_count, header_row, rows, y0]
    for pno, page in enumerate(doc):
        text = page.get_text().strip()
        if len(text) >= config.OCR_MIN_TEXT_CHARS:
            tables = page.find_tables()
            if tables.tables:
                log.info(
                    "%s: page %d: find_tables() found %d table(s) (text extraction)",
                    path.name, pno, len(tables.tables),
                )
                rects = [(t.bbox[0], t.bbox[1], t.bbox[2], t.bbox[3]) for t in tables.tables]
                outside = [c for c in _line_cells(page) if not _inside_table(c, rects)]
                parts.extend((pno, y0, md) for y0, md in _reconstruct_markdown(outside, ocr_mode=False))
                for t in sorted(tables.tables, key=lambda t: t.bbox[1]):
                    rows = [[("" if c is None else str(c)).strip() for c in row] for row in t.extract()]
                    rows = [r for r in rows if any(r)]
                    if not rows:
                        continue
                    ncols = max(len(r) for r in rows)
                    header = tuple(rows[0] + [""] * (ncols - len(rows[0])))
                    if (
                        active_table
                        and active_table[0] == ncols
                        and active_table[1] == header
                    ):
                        active_table[2].extend(rows[1:])
                        log.info(
                            "%s: page %d: table continues table from an earlier page (schema match, %d rows)",
                            path.name, pno, len(active_table[2]),
                        )
                    else:
                        if active_table:
                            parts.append((active_table[4], active_table[3], _table_markdown(active_table[2])))
                        active_table = [ncols, header, rows[:], t.bbox[1], pno]
            else:
                log.info("%s: page %d: no tables detected (text extraction)", path.name, pno)
                parts.extend((pno, y0, md) for y0, md in _reconstruct_markdown(_line_cells(page), ocr_mode=False))
        else:
            if ocr is None:
                from rapidocr_onnxruntime import RapidOCR

                ocr = RapidOCR()
            cells = _ocr_cells(page, ocr)
            log.info(
                "%s: page %d: no embedded text -> OCR fallback (%d line(s), row reconstruction)",
                path.name, pno, len(cells),
            )
            parts.extend((pno, y0, md) for y0, md in _reconstruct_markdown(cells, ocr_mode=True))
    if active_table:
        parts.append((active_table[4], active_table[3], _table_markdown(active_table[2])))
    doc.close()
    parts.sort(key=lambda b: (b[0], b[1]))
    return "\n\n".join(md for _, _, md in parts)


def _is_clean_ocr(text: str, score: float) -> bool:
    if len(text) < 2 or score < 0.9:
        return False
    if any(c.isdigit() for c in text):
        return True  # keep fee values like "117", "5,591,250"
    letters = sum(1 for c in text if c.isalpha())
    if letters == 0:
        return False
    ascii_letters = sum(1 for c in text if c.isascii() and c.isalpha())
    return ascii_letters / letters >= 0.5


# ---------------------------------------------------------------------------
# HTML extraction
# ---------------------------------------------------------------------------

def extract_html(path: Path) -> str:
    html = path.read_text(encoding="utf-8", errors="ignore")

    def cleaned_soup(drop_forms: bool) -> BeautifulSoup:
        soup = BeautifulSoup(html, "lxml")
        drop = [t for t in HTML_TAGS_TO_DROP if not (t == "form" and not drop_forms)]
        drop += ["input", "button", "select", "textarea"]
        for tag in soup.find_all(drop):
            tag.decompose()
        return soup

    soup = cleaned_soup(drop_forms=True)
    body = soup.body or soup
    body_text = body.get_text(" ", strip=True)
    if len(body_text) < 200:
        # SharePoint .aspx pages wrap all content in a single <form>; dropping
        # the form empties them. Retry keeping forms (controls still removed).
        soup = cleaned_soup(drop_forms=False)
        body = soup.body or soup
        body_text = body.get_text(" ", strip=True)
    if len(body_text) < 200:
        return ""
    # A JS-rendered shell shows only a "please enable scripts/JavaScript"
    # notice. A *saved* page can carry that banner AND the real content, so
    # remove the banner before deciding the page is an empty shell.
    banner = re.compile(
        r"you may be trying to access this site from a secured browser on the "
        r"server\.\s*please enable (?:scripts|javascript) and reload this page\.?",
        re.IGNORECASE,
    )
    cleaned = banner.sub("", body_text)
    if "enable scripts" in cleaned.lower() or "enable javascript" in cleaned.lower():
        return ""

    lines = []
    seen_tables = set()
    # SharePoint pages (BOU "UOB _ ... Admissions.html") render their content
    # as divs + <strong> titles inside ms-rtestate-field rich-text containers,
    # which the block-tag walker below would otherwise drop entirely.
    rich_fields = soup.find_all("div", class_="ms-rtestate-field")
    if rich_fields:
        for rf in rich_fields:
            blocks = _rich_text_blocks(rf)
            for kind, text in blocks:
                if kind == "h2":
                    lines.append(f"\n## {text}")
                elif kind == "h3":
                    lines.append(f"\n### {text}")
                elif kind == "bullets":
                    for b in text:
                        lines.append(f"- {b}")
                elif kind == "table":
                    if text not in seen_tables:
                        seen_tables.add(text)
                        lines.append("\n" + text)
                elif kind == "para" and text:
                    lines.append(text)
        return "\n".join(lines)

    block_tags = ("h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "table", "blockquote")
    for tag in soup.find_all(block_tags):
        if tag.find_parent(block_tags) is not None:
            continue  # skip nested blocks (already covered by an ancestor)
        txt = tag.get_text(" ", strip=True)
        if not txt:
            continue
        if tag.name.startswith("h"):
            lines.append(f"\n{'#' * int(tag.name[1])} {txt}")
        elif tag.name == "table":
            if tag.find_parent("table") is not None:
                continue  # skip nested tables (duplicate content)
            md = _table_to_markdown(tag)
            sig = md.strip()
            if sig and sig not in seen_tables:
                seen_tables.add(sig)
                lines.append("\n" + md)
        elif tag.name == "li":
            lines.append(f"- {txt}")
        else:
            lines.append(txt)
    return "\n".join(lines)


def _rich_text_blocks(container):
    """Flatten a SharePoint ms-rtestate-field into ordered (kind, text) blocks.

    <strong>/<em> titles become h2/h3 headings, <ul>/<ol> become bullet lists,
    tables stay as markdown, and plain text runs become paragraphs. This mirrors
    the visual layout so heading->bullet sections survive for the deterministic
    admission reader.
    """
    out: list[tuple[str, object]] = []

    def text_of(el) -> str:
        return (el.get_text(" ", strip=True).replace(" | ", " / ")
                .replace("\u200b", " ").replace("\xa0", " "))

    def walk(el, depth: int = 0):
        for child in el.children:
            if getattr(child, "name", None) is None:
                txt = str(child).strip()
                if txt:
                    out.append(("para", txt))
                continue
            name = child.name.lower()
            if name in ("script", "style", "input", "button", "select", "textarea"):
                continue
            if name in ("ul", "ol"):
                bullets: list[str] = []
                for li in child.find_all("li", recursive=False):
                    bullets.append(text_of(li).lstrip("-•"))
                if bullets:
                    out.append(("bullets", bullets))
                continue
            if name == "table":
                md = _table_to_markdown(child)
                if md.strip():
                    out.append(("table", md.strip()))
                continue
            if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
                out.append(("h2" if name in ("h1", "h2") else "h3", text_of(child)))
                continue
            if name in ("strong", "b", "em", "span", "font"):
                txt = text_of(child)
                if not txt:
                    continue
                # Only use strong/em as a heading when it dominates its own
                # block (i.e. the parent carries no other text), otherwise it
                # is emphasis inside a paragraph.
                siblings_text = " ".join(
                    text_of(s) for s in child.parent.children if s is not child
                    and getattr(s, "name", None) in ("strong", "b", "em", "span")
                )
                if name in ("strong", "b") and len(txt) <= 160:
                    out.append(("h3", txt))
                    continue
                if depth >= 2 and len(txt) <= 160:
                    out.append(("h3", txt))
                    continue
                out.append(("para", txt))
                continue
            if name in ("div", "p", "section", "article", "blockquote"):
                # Only leading direct text (before the first nested element)
                # belongs to this block; text after a <strong>/<div> child is
                # that child's content and would otherwise leak into this para.
                own_parts: list[str] = []
                for c in child.children:
                    if getattr(c, "name", None) is not None:
                        break
                    own_parts.append(str(c))
                own = "".join(own_parts).strip()
                if own:
                    out.append(("para", own))
                walk(child, depth + 1)
                continue
            txt = text_of(child)
            if txt:
                out.append(("para", txt))

    walk(container)
    # Collapse adjacent paragraphs and drop table cells that only repeat the
    # surrounding paragraph text.
    merged: list[tuple[str, object]] = []
    for kind, text in out:
        if kind == "para":
            text = re.sub(r"\s+", " ", text).strip()
            if not text:
                continue
            if merged and merged[-1][0] == "para":
                merged[-1] = ("para", f"{merged[-1][1]} {text}")
            else:
                merged.append((kind, text))
        else:
            merged.append((kind, text))
    return merged


def _table_to_markdown(table) -> str:
    """Convert a table to markdown rows, expanding rowspan/colspan cells."""
    intro = ""
    rows = []
    carry = {}  # col index -> (row remaining, text) from rowspans
    for tr in table.find_all("tr"):
        cells = tr.find_all(["td", "th"], recursive=False)
        row = []
        col = 0
        pending = dict(carry)
        for cell in cells:
            while pending.get(col, (0, ""))[0] > 0:
                row.append(pending[col][1])
                pending[col] = (pending[col][0] - 1, pending[col][1])
                if pending[col][0] == 0:
                    pending.pop(col)
                col += 1
            text = cell.get_text(" ", strip=True).replace(" | ", " / ")
            if len(text) > 1500:
                # hidden "summary" cell duplicating the whole table — keep the lead sentence
                intro = text.split(". ")[0] + "."
                col += int(cell.get("colspan") or 1)
                continue
            rowspan = int(cell.get("rowspan") or 1)
            colspan = int(cell.get("colspan") or 1)
            row.append(text)
            if rowspan > 1:
                pending[col] = (rowspan - 1, text)
            col += colspan
        for c in list(pending):
            if pending[c][0] > 0:
                row.append(pending[c][1])
                pending[c] = (pending[c][0] - 1, pending[c][1])
        rows.append(row)

    md_lines = []
    for row in rows:
        cleaned = [c for c in row if c]
        # collapse duplicate consecutive cells from rowspans
        deduped = [cleaned[0]] if cleaned else []
        for c in cleaned[1:]:
            if c != deduped[-1]:
                deduped.append(c)
        if not deduped:
            continue
        if all(c == deduped[0] for c in deduped) and len(deduped) > 1:
            deduped = deduped[:1]
        md_lines.append("| " + " | ".join(deduped) + " |")
    if intro:
        md_lines.insert(0, intro)
    # only add a separator if the first row looks like a short header
    if len(md_lines) > 1 and len(md_lines[0]) < 300:
        header = md_lines[0]
        cols = header.count("|") // 2
        md_lines.insert(1, "| " + " | ".join(["---"] * cols) + " |")
    return "\n".join(md_lines)


def to_markdown(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def source_files() -> list[Path]:
    files = []
    for ext in ("*.pdf", "*.html"):
        files.extend(config.DATA_DIR.glob(f"**/{ext}"))
    return [f for f in files if "_files" not in str(f)]


def parse_file(path: Path) -> tuple[str, dict]:
    meta = {
        "source": str(path.relative_to(config.BASE_DIR)),
        "university": path.parent.name.upper(),
        "format": path.suffix.lstrip("."),
    }
    raw = extract_pdf(path) if path.suffix.lower() == ".pdf" else extract_html(path)
    meta["level"] = detect_level(raw[:4000], path.name)
    meta["year"] = detect_year(path.name, raw)
    meta["doc_type"] = detect_doc_type(path.name)
    return to_markdown(raw), meta


def main() -> None:
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")

    uni_filter = None
    if len(sys.argv) > 1:
        uni_filter = sys.argv[1].upper()

    config.DOCS_DIR.mkdir(exist_ok=True)
    count = 0
    for path in source_files():
        if uni_filter and path.parent.name.upper() != uni_filter:
            continue
        try:
            text, meta = parse_file(path)
        except Exception as exc:
            print(f"[FAIL] {path.name}: {exc}")
            continue
        if not text:
            print(f"[EMPTY] {path.name}")
            continue
        out = config.DOCS_DIR / f"{meta['university']}-{path.stem[:50]}.md"
        header = "\n".join(f"{k}: {v}" for k, v in meta.items())
        out.write_text(f"---\n{header}\n---\n\n{text}", encoding="utf-8")
        print(f"[OK]   {out.name} ({len(text)} chars)")
        count += 1
    print(f"\nDone. {count} docs written to {config.DOCS_DIR}")


if __name__ == "__main__":
    main()
