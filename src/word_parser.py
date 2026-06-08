from __future__ import annotations

import io

from tabulate import tabulate

from .pdf_parser import PageData

# Word namespace URI
_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_WORDS_PER_PAGE = 500


def is_word_file(filename: str) -> bool:
    return filename.lower().endswith(".docx")


def _para_style(elem) -> str:
    """Return the w:pStyle val of a paragraph element, or ''."""
    pPr = elem.find(f"{{{_W}}}pPr")
    if pPr is None:
        return ""
    pStyle = pPr.find(f"{{{_W}}}pStyle")
    if pStyle is None:
        return ""
    return pStyle.get(f"{{{_W}}}val", "")


def _para_text(elem) -> str:
    """Concatenate all w:t text nodes inside a paragraph element."""
    return "".join(t.text or "" for t in elem.iter(f"{{{_W}}}t")).strip()


def _table_to_markdown(tbl_elem) -> str:
    """Convert a w:tbl element to a Markdown pipe table."""
    rows: list[list[str]] = []
    for tr in tbl_elem.iter(f"{{{_W}}}tr"):
        row: list[str] = []
        for tc in tr.findall(f"{{{_W}}}tc"):
            cell_text = "".join(t.text or "" for t in tc.iter(f"{{{_W}}}t")).strip()
            row.append(cell_text)
        if row:
            rows.append(row)
    if not rows:
        return ""
    return tabulate(rows, headers="firstrow", tablefmt="pipe")


def parse_word(file_bytes: bytes) -> list[PageData]:
    """
    Parse a .docx file into a list of PageData.
    Splits the document into logical sections using Heading 1/2 as boundaries.
    Sections longer than ~500 words are sub-divided. Tables are kept as Markdown.
    """
    from docx import Document  # lazy import to avoid top-level load time

    doc = Document(io.BytesIO(file_bytes))
    body = doc.element.body

    # Collect sections: each section = {"heading": str, "paras": list[str], "tables": list[str]}
    sections: list[dict] = []
    current: dict = {"heading": "", "paras": [], "tables": []}

    for child in body:
        raw_tag = child.tag
        tag = raw_tag.split("}")[-1] if "}" in raw_tag else raw_tag

        if tag == "p":
            text = _para_text(child)
            if not text:
                continue
            style = _para_style(child).lower()
            if "heading1" in style or "heading2" in style or style in ("heading1", "heading2", "1", "2"):
                # Flush current section and start a new one
                if current["paras"] or current["tables"]:
                    sections.append(current)
                current = {"heading": text, "paras": [], "tables": []}
            else:
                current["paras"].append(text)

        elif tag == "tbl":
            md = _table_to_markdown(child)
            if md:
                current["tables"].append(md)

    if current["paras"] or current["tables"] or current["heading"]:
        sections.append(current)

    if not sections:
        return [PageData(page_num=1, page_width=0.0, page_height=0.0, is_irrelevant=True)]

    # Convert sections → PageData, splitting large sections by word budget
    pages: list[PageData] = []
    page_num = 1

    for sec in sections:
        heading_prefix = f"## {sec['heading']}\n\n" if sec["heading"] else ""
        body_text = "\n\n".join(sec["paras"])
        full_text = (heading_prefix + body_text).strip()
        words = full_text.split()

        if not words and not sec["tables"]:
            continue

        # Split into sub-pages if section is too large
        num_sub = max(1, (len(words) + _WORDS_PER_PAGE - 1) // _WORDS_PER_PAGE) if words else 1

        for sub in range(num_sub):
            chunk_words = words[sub * _WORDS_PER_PAGE: (sub + 1) * _WORDS_PER_PAGE]
            chunk_text = " ".join(chunk_words)
            # Tables belong to the first sub-page of each section only
            chunk_tables = sec["tables"] if sub == 0 else []

            pages.append(PageData(
                page_num=page_num,
                page_width=0.0,
                page_height=0.0,
                text_blocks=[],
                tables_md=chunk_tables,
                raw_text=chunk_text,
                is_irrelevant=not chunk_text.strip() and not chunk_tables,
            ))
            page_num += 1

    return pages if pages else [PageData(page_num=1, page_width=0.0, page_height=0.0, is_irrelevant=True)]
