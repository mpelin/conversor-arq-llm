from __future__ import annotations

import io
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import pdfplumber
from tabulate import tabulate


@dataclass
class TextBlock:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    is_table: bool = False


@dataclass
class PageData:
    page_num: int
    page_width: float
    page_height: float
    text_blocks: list[TextBlock] = field(default_factory=list)
    tables_md: list[str] = field(default_factory=list)
    raw_text: str = ""
    is_irrelevant: bool = False


def _bbox_overlap(b1: tuple, b2: tuple, threshold: float = 0.5) -> bool:
    """Check if bbox b1 overlaps with b2 by more than threshold of b1's area."""
    ix0 = max(b1[0], b2[0])
    iy0 = max(b1[1], b2[1])
    ix1 = min(b1[2], b2[2])
    iy1 = min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    intersection = (ix1 - ix0) * (iy1 - iy0)
    area_b1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    return area_b1 > 0 and (intersection / area_b1) >= threshold


def parse_pdf(pdf_bytes: bytes) -> list[PageData]:
    """
    Extract text blocks (with bbox) and tables from a PDF.
    Returns one PageData per page.
    """
    pages: list[PageData] = []

    fitz_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    plumber_doc = pdfplumber.open(io.BytesIO(pdf_bytes))

    for page_idx in range(len(fitz_doc)):
        fitz_page = fitz_doc[page_idx]
        plumber_page = plumber_doc.pages[page_idx]

        width = fitz_page.rect.width
        height = fitz_page.rect.height

        # --- Extract tables via pdfplumber ---
        raw_tables = plumber_page.extract_tables() or []
        table_bboxes: list[tuple] = []
        tables_md: list[str] = []

        for raw_table in raw_tables:
            if not raw_table:
                continue
            # Clean None cells
            cleaned = [
                [cell if cell is not None else "" for cell in row]
                for row in raw_table
            ]
            md = tabulate(cleaned, headers="firstrow", tablefmt="pipe")
            tables_md.append(md)

            # Get bbox from pdfplumber's table finder
            found = plumber_page.find_tables()
            for ft in found:
                table_bboxes.append(ft.bbox)

        # --- Extract text blocks via PyMuPDF ---
        text_blocks: list[TextBlock] = []
        raw_lines: list[str] = []

        dict_data = fitz_page.get_text("dict")
        for block in dict_data.get("blocks", []):
            if block.get("type") != 0:  # skip image blocks
                continue

            block_bbox = block["bbox"]  # (x0, y0, x1, y1)
            lines_text = []
            for line in block.get("lines", []):
                span_text = " ".join(
                    s["text"] for s in line.get("spans", []) if s.get("text", "").strip()
                )
                if span_text.strip():
                    lines_text.append(span_text)

            if not lines_text:
                continue

            block_text = "\n".join(lines_text)

            # Mark block as table region if it overlaps with any detected table bbox
            is_table = any(_bbox_overlap(block_bbox, tb) for tb in table_bboxes)

            tb = TextBlock(
                text=block_text,
                x0=block_bbox[0],
                y0=block_bbox[1],
                x1=block_bbox[2],
                y1=block_bbox[3],
                is_table=is_table,
            )
            text_blocks.append(tb)
            if not is_table:
                raw_lines.append(block_text)

        raw_text = "\n\n".join(raw_lines)

        pages.append(
            PageData(
                page_num=page_idx + 1,
                page_width=width,
                page_height=height,
                text_blocks=text_blocks,
                tables_md=tables_md,
                raw_text=raw_text,
            )
        )

    fitz_doc.close()
    plumber_doc.close()

    return pages


def is_scanned_pdf(pages: list[PageData]) -> bool:
    """Return True if the majority of pages have no extractable text (scanned/image PDF)."""
    empty = sum(1 for p in pages if not p.raw_text.strip())
    return len(pages) > 0 and (empty / len(pages)) >= 0.7
