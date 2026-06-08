from __future__ import annotations

import re
from dataclasses import dataclass, field

from .pdf_parser import PageData

_HEADING_PATTERN = re.compile(
    r"^(?:#{1,6}\s.{1,80}|[A-Z][A-Z\s\d\-:]{2,79}|(?:[A-Z][a-z]+\s){1,8}[A-Z][a-z]+)$"
)


def _is_heading(line: str) -> bool:
    return bool(_HEADING_PATTERN.match(line.strip())) and len(line.strip()) < 100


def _rough_token_count(text: str) -> int:
    """Fast approximation: ~4 chars per token."""
    return max(1, len(text) // 4)


def _split_into_sentences(paragraph: str) -> list[str]:
    """
    Split a paragraph into sentences.
    Avoids splitting on decimal numbers, abbreviations, and ellipsis.
    """
    # Protect common abbreviations and decimal numbers
    protected = re.sub(r"(\b(?:Dr|Mr|Mrs|Ms|Prof|Fig|Eq|No|Vol|vs|etc|al|e\.g|i\.e)\.)(\s)", r"\1<PROTECT>\2", paragraph)
    protected = re.sub(r"(\d+\.\d+)", lambda m: m.group().replace(".", "<DECIMAL>"), protected)

    # Split on sentence-ending punctuation followed by whitespace + capital
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", protected)

    # Restore protected tokens
    sentences = [p.replace("<PROTECT>", "").replace("<DECIMAL>", ".") for p in parts]
    return [s.strip() for s in sentences if s.strip()]


@dataclass
class Chunk:
    index: int
    text: str
    page_refs: list[int] = field(default_factory=list)
    token_estimate: int = 0

    def __post_init__(self):
        if self.token_estimate == 0:
            self.token_estimate = _rough_token_count(self.text)


def build_chunks(
    pages: list[PageData],
    chunk_size_tokens: int = 800,
    overlap_sentences: int = 2,
    respect_headings: bool = True,
) -> list[Chunk]:
    """
    Split cleaned page text into overlapping semantic chunks.
    Tables (Markdown) are kept as atomic units — never split across chunks.
    """
    # Build a list of (content, page_num, is_table) segments
    segments: list[tuple[str, int, bool]] = []
    for page in pages:
        if page.is_irrelevant:
            continue
        # Non-table text
        if page.raw_text.strip():
            segments.append((page.raw_text, page.page_num, False))
        # Tables as atomic markdown blocks
        for table_md in page.tables_md:
            segments.append((table_md, page.page_num, True))

    if not segments:
        return []

    # Flatten segments into paragraphs with page tracking
    @dataclass
    class Para:
        text: str
        page: int
        is_table: bool
        is_heading: bool = False

    paras: list[Para] = []
    for content, pnum, is_table in segments:
        if is_table:
            paras.append(Para(text=content, page=pnum, is_table=True))
            continue
        for raw_para in re.split(r"\n{2,}", content):
            stripped = raw_para.strip()
            if not stripped:
                continue
            heading = respect_headings and _is_heading(stripped.splitlines()[0])
            paras.append(Para(text=stripped, page=pnum, is_table=False, is_heading=heading))

    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_pages: set[int] = set()
    current_tokens: int = 0
    overlap_buffer: list[str] = []  # last N sentences of previous chunk

    def flush(overlap_buf: list[str]) -> list[str]:
        nonlocal current_parts, current_pages, current_tokens
        if not current_parts:
            return overlap_buf
        chunk_text = "\n\n".join(current_parts)
        # Prepend overlap from previous chunk
        if overlap_buf:
            chunk_text = " ".join(overlap_buf) + "\n\n" + chunk_text
        chunks.append(
            Chunk(
                index=len(chunks),
                text=chunk_text,
                page_refs=sorted(current_pages),
            )
        )
        # Compute new overlap: last N sentences of the current chunk content
        sentences_in_chunk: list[str] = []
        for part in current_parts:
            sentences_in_chunk.extend(_split_into_sentences(part))
        new_overlap = sentences_in_chunk[-overlap_sentences:] if overlap_sentences else []
        current_parts = []
        current_pages = set()
        current_tokens = 0
        return new_overlap

    for para in paras:
        para_tokens = _rough_token_count(para.text)
        force_break = respect_headings and para.is_heading

        # If adding this para would exceed chunk size (or it's a heading), flush first
        if (current_tokens + para_tokens > chunk_size_tokens and current_parts) or force_break:
            overlap_buffer = flush(overlap_buffer)

        # If a single paragraph exceeds chunk size, split it into sentences
        if para_tokens > chunk_size_tokens and not para.is_table:
            sentences = _split_into_sentences(para.text)
            for sentence in sentences:
                s_tokens = _rough_token_count(sentence)
                if current_tokens + s_tokens > chunk_size_tokens and current_parts:
                    overlap_buffer = flush(overlap_buffer)
                current_parts.append(sentence)
                current_pages.add(para.page)
                current_tokens += s_tokens
        else:
            current_parts.append(para.text)
            current_pages.add(para.page)
            current_tokens += para_tokens

    # Flush remaining content
    flush(overlap_buffer)

    return chunks
