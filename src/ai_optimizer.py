from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import anthropic

if TYPE_CHECKING:
    import openai as _openai_type

from .chunker import Chunk

_SYSTEM_PROMPT = """You are a text compression specialist. Your task is to compress technical document excerpts to reduce LLM token consumption while preserving ALL factual content.

Rules:
- Remove filler phrases (e.g., "It is worth noting that", "As mentioned above", "In conclusion")
- Remove redundant restatements of the same idea
- Preserve ALL numbers, names, dates, technical terms, and cited facts
- Preserve ALL logical relationships (cause-effect, conditions, sequences)
- Keep markdown formatting (tables, headings, lists) intact
- For tables: preserve ALL cell values exactly — you may remove only fully empty rows or columns
- Target 40-60% of original length; never exceed original length
- Output ONLY the compressed text — no preamble, no commentary, no "Here is the compressed version:"
"""


@dataclass
class OptimizedChunk:
    original: Chunk
    compressed_text: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def final_text(self) -> str:
        return self.compressed_text if self.compressed_text else self.original.text


def _build_user_prompt(chunk: Chunk) -> str:
    return (
        "Compress the following document excerpt:\n\n"
        "<excerpt>\n"
        f"{chunk.text}\n"
        "</excerpt>"
    )


def optimize_chunk(
    client: anthropic.Anthropic,
    chunk: Chunk,
    model: str,
    max_retries: int = 3,
) -> OptimizedChunk:
    """Send one chunk to Claude for semantic compression."""
    prompt = _build_user_prompt(chunk)
    last_exc: Exception | None = None

    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max(256, chunk.token_estimate),
                system=_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            compressed = response.content[0].text.strip()

            orig_len = len(chunk.text)
            # Reject if output is nearly identical (already dense) or suspiciously short
            if len(compressed) > orig_len * 0.95:
                compressed = None  # use original
            elif len(compressed) < orig_len * 0.10:
                compressed = None  # likely truncation

            return OptimizedChunk(
                original=chunk,
                compressed_text=compressed,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )

        except anthropic.RateLimitError as exc:
            last_exc = exc
            wait = 2 ** (attempt + 1)
            time.sleep(wait)
        except anthropic.APIError as exc:
            last_exc = exc
            break

    # On failure, return chunk unchanged
    return OptimizedChunk(original=chunk, compressed_text=None)


def optimize_chunk_openai_compat(
    client: "_openai_type.OpenAI",
    chunk: Chunk,
    model: str,
    max_retries: int = 3,
) -> OptimizedChunk:
    """Send one chunk to an OpenAI-compatible endpoint (e.g. LM Studio) for compression."""
    import openai

    prompt = _build_user_prompt(chunk)

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                max_tokens=max(256, chunk.token_estimate),
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            compressed = response.choices[0].message.content or ""
            compressed = compressed.strip()

            orig_len = len(chunk.text)
            if len(compressed) > orig_len * 0.95:
                compressed = None
            elif len(compressed) < orig_len * 0.10:
                compressed = None

            input_tokens = response.usage.prompt_tokens if response.usage else 0
            output_tokens = response.usage.completion_tokens if response.usage else 0

            return OptimizedChunk(
                original=chunk,
                compressed_text=compressed,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )

        except openai.RateLimitError:
            time.sleep(2 ** (attempt + 1))
        except openai.APIError:
            break

    return OptimizedChunk(original=chunk, compressed_text=None)


def optimize_all(
    client: anthropic.Anthropic | None,
    chunks: list[Chunk],
    model: str,
    progress_callback: Callable[[int, int], None] | None = None,
    provider: str = "claude",
    openai_client: "_openai_type.OpenAI | None" = None,
) -> list[OptimizedChunk]:
    """
    Compress all chunks sequentially.
    provider: "claude" uses Anthropic client; "lmstudio" uses openai_client.
    progress_callback(current, total) is called after each chunk.
    """
    results: list[OptimizedChunk] = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        if provider == "lmstudio" and openai_client is not None:
            result = optimize_chunk_openai_compat(openai_client, chunk, model)
        else:
            result = optimize_chunk(client, chunk, model)
        results.append(result)
        if progress_callback:
            progress_callback(i + 1, total)

    return results


def wrap_without_ai(chunks: list[Chunk]) -> list[OptimizedChunk]:
    """Wrap raw chunks as OptimizedChunk without calling the API."""
    return [OptimizedChunk(original=c) for c in chunks]


def get_optimization_stats(results: list[OptimizedChunk]) -> dict:
    compressed_count = sum(1 for r in results if r.compressed_text is not None)
    total_input_tokens = sum(r.input_tokens for r in results)
    total_output_tokens = sum(r.output_tokens for r in results)
    original_chars = sum(len(r.original.text) for r in results)
    compressed_chars = sum(len(r.final_text) for r in results)
    return {
        "total_chunks": len(results),
        "compressed_chunks": compressed_count,
        "unchanged_chunks": len(results) - compressed_count,
        "total_input_tokens_used": total_input_tokens,
        "total_output_tokens_used": total_output_tokens,
        "original_chars": original_chars,
        "compressed_chars": compressed_chars,
        "char_reduction_pct": round((1 - compressed_chars / max(1, original_chars)) * 100, 1),
    }
