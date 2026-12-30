"""Pure-Python safety guardrails: PII redaction, quote verification, and coverage math."""

from __future__ import annotations

import re
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_PHONE_CANDIDATE_RE = re.compile(r"(?<!\w)(?:\+\d[\d\s\-()]{6,}\d|\(?\d[\d\s\-()]{8,}\d)\b")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Strip email addresses, URLs, and real phone numbers before sending CV text to an LLM."""
    cleaned, email_count = _EMAIL_RE.subn("[REDACTED_EMAIL]", text or "")
    cleaned, url_count = _URL_RE.subn("[REDACTED_URL]", cleaned)

    phone_count = 0

    def _replace_phone(match: re.Match[str]) -> str:
        nonlocal phone_count
        candidate = match.group(0)
        digit_count = sum(ch.isdigit() for ch in candidate)
        # Match only real phone numbers: starts with '+' or contains 10+ digits
        # so date ranges like '2019 - 2021' (8 digits) are never redacted.
        if candidate.startswith("+") or digit_count >= 10:
            phone_count += 1
            return "[REDACTED_PHONE]"
        return candidate

    cleaned = _PHONE_CANDIDATE_RE.sub(_replace_phone, cleaned)
    return cleaned, {
        "emails": email_count,
        "urls": url_count,
        "phones": phone_count,
    }


def verify_cv_quotes(
    skill_checks: list[dict[str, Any]],
    redacted_cv_text: str,
) -> dict[str, Any]:
    """Verify every claimed skill match against an exact substring in the CV.

    If the LLM invents a quote not present in the CV, downgrade that claim to
    'Missing' and log it so recruiters never act on hallucinated evidence.
    """
    norm_cv = _normalize_ws(redacted_cv_text)
    verified_checks: list[dict[str, Any]] = []
    unverified_removed: list[str] = []

    matched_count = 0
    partial_count = 0
    missing_count = 0

    for item in skill_checks:
        req = str(item.get("requirement") or "").strip()
        status = str(item.get("status") or "Missing")
        quote = str(item.get("evidence_quote") or "").strip()

        if status in {"Matched", "Partial"}:
            norm_quote = _normalize_ws(quote)
            word_count = len(norm_quote.split())
            has_redacted = "[redacted_" in norm_quote
            if (
                not norm_quote
                or len(norm_quote) < 3
                or word_count < 4
                or has_redacted
                or norm_quote not in norm_cv
            ):
                unverified_removed.append(req)
                verified_checks.append(
                    {
                        "requirement": req,
                        "status": "Missing",
                        "evidence_quote": "",
                        "verified": False,
                    }
                )
                missing_count += 1
                continue

            if status == "Matched":
                matched_count += 1
            else:
                partial_count += 1

            verified_checks.append(
                {
                    "requirement": req,
                    "status": status,
                    "evidence_quote": quote,
                    "verified": True,
                }
            )
        else:
            missing_count += 1
            verified_checks.append(
                {
                    "requirement": req,
                    "status": "Missing",
                    "evidence_quote": "",
                    "verified": True,
                }
            )

    total = len(verified_checks)
    coverage_pct = round(100.0 * (matched_count + 0.5 * partial_count) / total, 1) if total else 0.0

    return {
        "skill_checks": verified_checks,
        "matched_count": matched_count,
        "partial_count": partial_count,
        "missing_count": missing_count,
        "total_requirements": total,
        "coverage_pct": coverage_pct,
        "unverified_claims_removed": unverified_removed,
    }
