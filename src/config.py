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


def get_llm(model_name: Optional[str] = None) -> Any:
    """Return a rate-limited Gemini chat model with automatic fallback."""
    if _LLM_OVERRIDE is not None:
        return _LLM_OVERRIDE

    if not GEMINI_API_KEY:
        raise ValueError("Missing GEMINI_API_KEY. Copy .env.example to .env and add your key.")

    chosen = model_name or GEMINI_MODEL
    primary = ChatGoogleGenerativeAI(
        model=chosen,
        api_key=GEMINI_API_KEY,
        temperature=0,
        max_retries=2,
        rate_limiter=_RATE_LIMITER,
    )

    if GEMINI_FALLBACK_MODEL and chosen != GEMINI_FALLBACK_MODEL:
        fallback = ChatGoogleGenerativeAI(
            model=GEMINI_FALLBACK_MODEL,
            api_key=GEMINI_API_KEY,
            temperature=0,
            max_retries=2,
            rate_limiter=_RATE_LIMITER,
        )
        return primary.with_fallbacks([fallback])  # type: ignore[return-value]

    return primary
