from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace

from .pdf_parser import PageData, TextBlock

# Fraction of pages a text must appear in to be flagged as header/footer
_REPEAT_THRESHOLD = 0.6

# Score at or above which a page is considered irrelevant
_IRRELEVANCE_THRESHOLD = 70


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


def _score_irrelevance(page: PageData) -> int:
    text = page.raw_text
    words = text.split()
    score = 0

    if len(words) < 30:
        score += 30

    # TOC pattern: lines ending in dots + number
    toc_matches = re.findall(r"[.\s]{3,}\d+\s*$", text, re.MULTILINE)
    if len(toc_matches) >= 4:
        score += 40

    # Cover page: first 2 pages with very few words
    if page.page_num <= 2 and len(words) < 60:
        score += 20

    # Bibliography / references section header
    bib_pattern = r"^\s*(references|bibliography|works cited|further reading|referências|bibliografia)\s*$"
    if re.search(bib_pattern, text, re.IGNORECASE | re.MULTILINE):
        score += 35

    # Standalone index heading on sparse page
    if re.search(r"^\s*(index|índice|sumário|contents|table of contents)\s*$", text, re.IGNORECASE | re.MULTILINE):
        if len(words) < 100:
            score += 25

    return min(score, 100)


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
