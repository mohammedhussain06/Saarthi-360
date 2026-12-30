"""Central configuration, rate limiter, and LLM factory for TC Franchise Copilot."""

from __future__ import annotations

import os
from typing import Any, Optional

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash-lite")

_RATE_LIMITER = InMemoryRateLimiter(
    requests_per_second=0.2,
    check_every_n_seconds=0.1,
    max_bucket_size=3,
)

_LLM_OVERRIDE: Optional[Any] = None


def set_llm_override(llm: Optional[Any]) -> None:
    """Allow offline tests to inject a fake LLM."""
    global _LLM_OVERRIDE
    _LLM_OVERRIDE = llm


def _resolve_api_key() -> str:
    """Resolve Gemini API key from environment variables or Streamlit secrets."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if key:
        return key
    try:
        import streamlit as st

        return str(st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY") or "")
    except Exception:
        return ""


def get_llm(model_name: Optional[str] = None) -> Any:
    """Return a rate-limited Gemini chat model with automatic fallback."""
    if _LLM_OVERRIDE is not None:
        return _LLM_OVERRIDE

    api_key = _resolve_api_key()
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY. Copy .env.example to .env and add your key.")

    chosen = model_name or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", GEMINI_FALLBACK_MODEL)
    primary = ChatGoogleGenerativeAI(
        model=chosen,
        api_key=api_key,
        temperature=0,
        max_retries=2,
        rate_limiter=_RATE_LIMITER,
    )

    if fallback_model and chosen != fallback_model:
        fallback = ChatGoogleGenerativeAI(
            model=fallback_model,
            api_key=api_key,
            temperature=0,
            max_retries=2,
            rate_limiter=_RATE_LIMITER,
        )
        return primary.with_fallbacks([fallback])  # type: ignore[return-value]

    return primary
