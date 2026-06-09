from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

from .pdf_parser import PageData, TextBlock


def _fix_encoding(text: str) -> str:
    """Fix UTF-8 text extracted as latin-1 (common PDF artifact: 'SumÃ¡rio' → 'Sumário')."""
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text

# Fraction of pages a text must appear in to be flagged as header/footer
# Lowered from 0.60 → 0.50: catches headers present in ~half the pages
_REPEAT_THRESHOLD = 0.50

# Score at or above which a page is considered irrelevant
# Lowered to 40: any page with 3+ TOC-format lines (score 40) is immediately removed
_IRRELEVANCE_THRESHOLD = 40

# Headings that unambiguously introduce an irrelevant section
_IRRELEVANT_HEADINGS = re.compile(
    r"^\s*("
    r"sumário|índice|índice analítico|índice geral|"
    r"table of contents|contents|index|"
    r"lista de figuras|lista de tabelas|lista de abreviaturas|lista de siglas|"
    r"list of figures|list of tables|list of abbreviations|"
    r"glossário|glossary|abreviaturas|siglas|"
    r"referências|referencias|bibliography|references|works cited|further reading"
    r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Patterns that identify a single TOC entry line
_TOC_LINE_RE = re.compile(
    r"(\.{3,}\s*\d+\s*$"           # texto ..... 42
    r"|\t\d{1,4}\s*$"               # texto\t3
    r"|^\s*\d{1,4}\s*$"             # linha contendo só um número (pág. solta)
    r")",
    re.MULTILINE,
)


def _normalize(text: str) -> str:
    """Lowercase, remove digits (page numbers) and collapse whitespace."""
    t = text.lower().strip()
    t = re.sub(r"\d+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def detect_repeated_elements(
    pages: list[PageData],
) -> tuple[set[str], set[str]]:
    """
    Return (header_normalized_texts, footer_normalized_texts).
    A text is flagged if it appears in >= REPEAT_THRESHOLD of pages.
    """
    if not pages:
        return set(), set()

    top_counter: Counter = Counter()
    bottom_counter: Counter = Counter()

    for page in pages:
        h = page.page_height
        top_texts: set[str] = set()
        bottom_texts: set[str] = set()
        for block in page.text_blocks:
            if block.is_table:
                continue
            norm = _normalize(block.text)
            if not norm:
                continue
            if block.y0 < h * 0.10:
                top_texts.add(norm)
            if block.y1 > h * 0.90:
                bottom_texts.add(norm)
        for t in top_texts:
            top_counter[t] += 1
        for t in bottom_texts:
            bottom_counter[t] += 1

    threshold_count = max(1, int(len(pages) * _REPEAT_THRESHOLD))
    headers = {t for t, c in top_counter.items() if c >= threshold_count}
    footers = {t for t, c in bottom_counter.items() if c >= threshold_count}
    return headers, footers


def _count_toc_lines(lines: list[str]) -> int:
    """Count lines that match any known TOC entry format."""
    count = 0
    for line in lines:
        if re.search(r"\.{2,}\s*\d+\s*$", line):
            count += 1  # texto ..... 42
        elif re.search(r"\t\d{1,4}\s*$", line):
            count += 1  # texto<tab>3
        elif re.search(r"^.{3,70}\s{2,}\d{1,4}\s*$", line) and len(line) < 80:
            count += 1  # Intro   3  (espaços duplos antes do número)
    return count


def _score_irrelevance(page: PageData) -> int:
    text = page.raw_text
    words = text.split()
    score = 0

    if len(words) < 30:
        score += 30

    # Cover page: first 2 pages with very few words
    if page.page_num <= 2 and len(words) < 60:
        score += 20

    # Unambiguous section heading — check both original and encoding-fixed text
    # (PDFs often extract UTF-8 as latin-1: 'SumÃ¡rio' instead of 'Sumário')
    text_fixed = _fix_encoding(text)
    if _IRRELEVANT_HEADINGS.search(text) or _IRRELEVANT_HEADINGS.search(text_fixed):
        score += 30

    # TOC line detection — multi-format
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    toc_count = _count_toc_lines(lines)

    if toc_count >= 3:      # lowered from 4: catches sparse last TOC pages
        score += 40
    elif toc_count >= 1:    # lowered from 2
        score += 20

    # Ratio signal: ≥40% of lines look like TOC entries
    if lines and toc_count / len(lines) >= 0.40:
        score += 20

    # Short-lines signal: >70% of lines have < 10 words (typical of TOC/index)
    if len(lines) > 5:
        short = sum(1 for l in lines if len(l.split()) < 10)
        if short / len(lines) > 0.70:
            score += 15

    return min(score, 100)


def _strip_toc_lines(text: str) -> str:
    """Remove individual lines that look like TOC entries from otherwise valid pages."""
    clean_lines = [
        line for line in text.splitlines()
        if not _TOC_LINE_RE.search(line)
    ]
    return "\n".join(clean_lines)


def clean_text(text: str) -> str:
    """Remove whitespace artifacts, normalize special characters."""
    # Remove soft hyphens
    text = text.replace("­", "")
    # Normalize various dash/quote characters to ASCII
    text = text.replace("–", "-").replace("—", "-")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "'").replace("’", "'")
    # Collapse repeated dots (TOC artifacts)
    text = re.sub(r"\.{4,}", "...", text)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing whitespace per line
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


def preprocess(
    pages: list[PageData],
    remove_headers_footers: bool = True,
    remove_irrelevant: bool = True,
    clean_whitespace: bool = True,
) -> list[PageData]:
    """
    Apply structural cleaning to pages.
    Returns a new list of PageData with cleaned content.
    """
    headers, footers = set(), set()
    if remove_headers_footers:
        headers, footers = detect_repeated_elements(pages)

    result: list[PageData] = []
    for page in pages:
        # Mark irrelevant pages
        if remove_irrelevant and _score_irrelevance(page) >= _IRRELEVANCE_THRESHOLD:
            result.append(replace(page, is_irrelevant=True))
            continue

        # Filter out header/footer blocks
        filtered_blocks: list[TextBlock] = []
        for block in page.text_blocks:
            if block.is_table:
                filtered_blocks.append(block)
                continue
            if remove_headers_footers and _normalize(block.text) in headers | footers:
                continue
            filtered_blocks.append(block)

        # Reconstruct raw_text from filtered non-table blocks
        raw_parts = [b.text for b in filtered_blocks if not b.is_table]
        raw_text = "\n\n".join(raw_parts)

        if clean_whitespace:
            raw_text = clean_text(raw_text)

        # Strip residual TOC lines from pages that weren't entirely removed
        raw_text = _strip_toc_lines(raw_text)

        result.append(
            replace(page, text_blocks=filtered_blocks, raw_text=raw_text)
        )

    return result


def get_stats(original: list[PageData], cleaned: list[PageData]) -> dict:
    removed = sum(1 for p in cleaned if p.is_irrelevant)
    total_tables = sum(len(p.tables_md) for p in cleaned if not p.is_irrelevant)
    original_chars = sum(len(p.raw_text) for p in original)
    cleaned_chars = sum(len(p.raw_text) for p in cleaned if not p.is_irrelevant)
    return {
        "total_pages": len(original),
        "removed_pages": removed,
        "processed_pages": len(original) - removed,
        "tables_found": total_tables,
        "original_chars": original_chars,
        "cleaned_chars": cleaned_chars,
    }
