from __future__ import annotations

import json
import re
from datetime import date

from .ai_optimizer import OptimizedChunk
from .token_counter import TokenReport


def _strip_markdown(text: str) -> str:
    """Convert Markdown to plain ASCII-friendly text."""
    # Convert markdown headings to underlined style
    def heading_to_plain(m: re.Match) -> str:
        level = len(m.group(1))
        title = m.group(2).strip()
        char = "=" if level == 1 else "-"
        return f"{title}\n{char * len(title)}"

    text = re.sub(r"^(#{1,6})\s+(.+)$", heading_to_plain, text, flags=re.MULTILINE)

    # Convert pipe tables to padded text
    lines = text.splitlines()
    result: list[str] = []
    for line in lines:
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            result.append("  ".join(cells))
        else:
            result.append(line)
    text = "\n".join(result)

    # Remove bold/italic markers
    text = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}(.+?)_{1,3}", r"\1", text)

    return text.strip()


def to_markdown(
    chunks: list[OptimizedChunk],
    source_filename: str,
    reports: list[TokenReport],
) -> str:
    lines: list[str] = [
        f"# {source_filename}",
        "",
        f"_Processado em {date.today()}_",
        "",
    ]

    if reports:
        r = reports[0]
        lines += [
            f"**Redução de tokens ({r.model_name}):** {r.original_tokens:,} → {r.optimized_tokens:,} "
            f"({r.reduction_pct}% de economia)",
            "",
            "---",
            "",
        ]

    for chunk in chunks:
        text = chunk.compressed_text if chunk.compressed_text else chunk.original.text
        lines.append(text)
        lines.append("")

    return "\n".join(lines)


def to_plain_text(
    chunks: list[OptimizedChunk],
    source_filename: str,
    reports: list[TokenReport],
) -> str:
    md = to_markdown(chunks, source_filename, reports)
    return _strip_markdown(md)


def to_json(
    chunks: list[OptimizedChunk],
    source_filename: str,
    reports: list[TokenReport],
) -> str:
    payload = {
        "source_file": source_filename,
        "processing_date": str(date.today()),
        "stats": [
            {
                "model": r.model_name,
                "original_tokens": r.original_tokens,
                "optimized_tokens": r.optimized_tokens,
                "reduction_pct": r.reduction_pct,
                "cost_original_usd": r.cost_original,
                "cost_optimized_usd": r.cost_optimized,
            }
            for r in reports
        ],
        "chunks": [
            {
                "index": c.original.index,
                "page_refs": c.original.page_refs,
                "original_text": c.original.text,
                "compressed_text": c.compressed_text or c.original.text,
                "input_tokens_used": c.input_tokens,
                "output_tokens_used": c.output_tokens,
            }
            for c in chunks
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
