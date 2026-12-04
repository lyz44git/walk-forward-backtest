"""Part 10 (design/text_signal_plan.md): parse EDGAR index files and filing pages, and clean a filing's main document."""
from __future__ import annotations

import html
import re

FORMS = ("10-K", "10-K405", "10-KSB", "10-Q")

_IDX_LINE = re.compile(r"^(?P<form>\S+(?: \S+)*?)\s{2,}(?P<company>.+?)\s{2,}(?P<cik>\d+)\s+(?P<date>\d{4}-\d{2}-\d{2})\s+"
                       r"(?P<path>edgar/data/\S+)\s*$")


def parse_form_index(text: str) -> list[dict]:
    """Rows of an EDGAR full-index form.idx file whose form is one of FORMS (amendments excluded)."""
    rows = []
    for line in text.splitlines():
        m = _IDX_LINE.match(line)
        if not m or m["form"] not in FORMS:
            continue
        accession = m["path"].rsplit("/", 1)[-1].removesuffix(".txt")
        rows.append({"form": m["form"], "cik": int(m["cik"]), "date_filed": m["date"], "accession": accession,
                     "path": m["path"]})
    return rows


_ACCEPTED = re.compile(r'<div class="infoHead">Accepted</div>\s*<div class="info">([^<]+)</div>', re.I)
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.I | re.S)
_CELL = re.compile(r"<td[^>]*>(.*?)</td>", re.I | re.S)
_HREF = re.compile(r'href="([^"]+)"', re.I)


def parse_index_page(page: str, form: str) -> tuple[str | None, str | None]:
    """(acceptance time, URL path of the main document) from a filing's -index.htm page."""
    accepted = _ACCEPTED.search(page)
    main = None
    for row in _ROW.findall(page):
        cells = _CELL.findall(row)
        if len(cells) < 4:
            continue
        doc_type = re.sub(r"<[^>]+>", "", cells[3]).strip()
        href = _HREF.search(cells[2])
        if href and doc_type == form:
            main = href.group(1)
            break
    if main and main.startswith("/ix?doc="):
        main = main[len("/ix?doc="):]
    if main and main.endswith("/"):  # pre-2001 index pages link the form to the firm's folder, not to a document
        main = None
    return (accepted.group(1).strip() if accepted else None), main


_DROP_BLOCKS = re.compile(r"<(ix:header|table|script|style|xbrl)\b.*?</\1\s*>", re.I | re.S)
_HIDDEN = re.compile(r'<div[^>]*display:\s*none[^>]*>.*?</div>', re.I | re.S)
_TAG = re.compile(r"<[^>]+>")
_SGML_DOC = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)
_SGML_TEXT = re.compile(r"<TEXT>(.*?)</TEXT>", re.S | re.I)
_SPACE = re.compile(r"[ \t\r\f\v ]+")
_LINES = re.compile(r"\n\s*\n+")


_SGML_TYPE = re.compile(r"<TYPE>\s*([^\s<]+)", re.I)


def clean_document(raw: str, form: str | None = None) -> str:
    """Prose of a filing's main document: tables, inline-XBRL headers, scripts and markup removed. In a full .txt
    submission the main document is the first whose <TYPE> is the form, or the first document when none is."""
    docs = _SGML_DOC.findall(raw)
    if docs:
        typed = [d for d in docs if form and (t := _SGML_TYPE.search(d)) and t.group(1).upper() == form.upper()]
        doc = typed[0] if typed else docs[0]
        inner = _SGML_TEXT.search(doc)
        raw = inner.group(1) if inner else doc
    text = _DROP_BLOCKS.sub(" ", raw)
    text = _HIDDEN.sub(" ", text)
    text = re.sub(r"<(br|p|div|tr|li|h\d)\b[^>]*>", "\n", text, flags=re.I)
    text = _TAG.sub(" ", text)
    text = html.unescape(text)
    text = _SPACE.sub(" ", text)
    text = _LINES.sub("\n\n", text)
    return text.strip()
