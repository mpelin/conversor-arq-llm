from __future__ import annotations

import os

import anthropic


def get_lmstudio_client(base_url: str) -> "openai.OpenAI | None":
    """
    Return an OpenAI-compatible client pointed at a local LM Studio server.
    Returns None if the server is unreachable.
    """
    try:
        import openai
        client = openai.OpenAI(base_url=base_url, api_key="lm-studio")
        client.models.list()  # quick connectivity test
        return client
    except Exception:
        return None


def list_lmstudio_models(base_url: str) -> list[str]:
    """Return model IDs available on the LM Studio server, or [] if unreachable."""
    try:
        import openai
        client = openai.OpenAI(base_url=base_url, api_key="lm-studio")
        models = client.models.list()
        return [m.id for m in models.data]
    except Exception:
        return []


def _get_secret(key: str) -> str:
    """Read a secret from os.environ (local .env) or st.secrets (Streamlit Cloud)."""
    value = os.environ.get(key, "").strip()
    if value:
        return value
    try:
        import streamlit as st
        return (st.secrets.get(key) or "").strip()
    except Exception:
        return ""


def get_anthropic_client() -> anthropic.Anthropic | None:
    """
    Return an Anthropic client. Works locally (via .env) and on Streamlit Cloud (via secrets).
    Returns None if the key is not configured.
    """
    api_key = _get_secret("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    return anthropic.Anthropic(api_key=api_key)


def format_number(n: int | float, decimals: int = 0) -> str:
    """Format a number with thousands separator."""
    if decimals:
        return f"{n:,.{decimals}f}"
    return f"{int(n):,}"


def truncate_text(text: str, max_chars: int = 500) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"
