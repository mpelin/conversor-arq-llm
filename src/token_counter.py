from __future__ import annotations

from dataclasses import dataclass

import tiktoken
import anthropic
import streamlit as st

# Published input token pricing (USD per 1M tokens) — update as needed
_PRICING: dict[str, float] = {
    # OpenAI
    "gpt-4o": 2.50,
    "gpt-4o-mini": 0.15,
    "gpt-4-turbo": 10.00,
    "gpt-3.5-turbo": 0.50,
    # Claude
    "claude-opus-4-8": 15.00,
    "claude-sonnet-4-6": 3.00,
    "claude-haiku-4-5": 0.80,
}

_OPENAI_ENCODINGS: dict[str, str] = {
    "gpt-4o": "o200k_base",
    "gpt-4o-mini": "o200k_base",
    "gpt-4-turbo": "cl100k_base",
    "gpt-3.5-turbo": "cl100k_base",
}

OPENAI_MODELS = list(_OPENAI_ENCODINGS.keys())
CLAUDE_MODELS = [m for m in _PRICING if m.startswith("claude")]


@dataclass
class TokenReport:
    model_name: str
    original_tokens: int
    optimized_tokens: int

    @property
    def reduction_pct(self) -> float:
        if self.original_tokens == 0:
            return 0.0
        return round((1 - self.optimized_tokens / self.original_tokens) * 100, 1)

    @property
    def cost_original(self) -> float:
        price = _PRICING.get(self.model_name, 0.0)
        return round(self.original_tokens * price / 1_000_000, 4)

    @property
    def cost_optimized(self) -> float:
        price = _PRICING.get(self.model_name, 0.0)
        return round(self.optimized_tokens * price / 1_000_000, 4)


@st.cache_resource
def _get_tiktoken_encoding(encoding_name: str):
    return tiktoken.get_encoding(encoding_name)


def count_openai_tokens(text: str, model: str) -> int:
    encoding_name = _OPENAI_ENCODINGS.get(model, "cl100k_base")
    enc = _get_tiktoken_encoding(encoding_name)
    return len(enc.encode(text))


def count_claude_tokens(client: anthropic.Anthropic, text: str, model: str) -> int:
    response = client.messages.count_tokens(
        model=model,
        messages=[{"role": "user", "content": text}],
    )
    return response.input_tokens


def build_reports(
    original_text: str,
    optimized_text: str,
    openai_model: str,
    claude_model: str,
    client: anthropic.Anthropic | None,
) -> list[TokenReport]:
    """Count tokens for both model families and return comparison reports."""
    reports: list[TokenReport] = []

    # OpenAI
    orig_oai = count_openai_tokens(original_text, openai_model)
    opt_oai = count_openai_tokens(optimized_text, openai_model)
    reports.append(TokenReport(openai_model, orig_oai, opt_oai))

    # Claude
    if client is not None:
        try:
            orig_cl = count_claude_tokens(client, original_text, claude_model)
            opt_cl = count_claude_tokens(client, optimized_text, claude_model)
        except Exception:
            # Fallback: rough estimate (Claude tokenizer is ~similar to cl100k for prose)
            orig_cl = count_openai_tokens(original_text, "gpt-4-turbo")
            opt_cl = count_openai_tokens(optimized_text, "gpt-4-turbo")
        reports.append(TokenReport(claude_model, orig_cl, opt_cl))

    return reports
