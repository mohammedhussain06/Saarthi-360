"""Node 2: Redact PII, match CV against JD requirements, and verify every quote in Python."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm
from src.guardrails import redact_pii, verify_cv_quotes
from src.schemas import CVAnalysisLLM
from src.state import CopilotState

_MATCH_PROMPT = """You compare a candidate's PII-redacted CV against must-have skills from a JD.
STRICT RULES:
1. Never invent skills or auto-reject anyone.
2. For each `must_have_skill`, return `status` ('Matched', 'Partial', or 'Missing').
3. If 'Matched' or 'Partial', copy an EXACT verbatim substring (`evidence_quote`, at least 4 words) from a work, project, or certification line in the CV. A city name or contact line alone is never evidence of experience — do not quote header/contact lines or `[REDACTED_...]` placeholders. If not explicitly in the CV, mark 'Missing' with an empty quote.
4. Provide up to 3 practical `follow_up_questions` for the Franchise Partner to ask on the phone.
"""


def match_cv(state: CopilotState) -> dict[str, Any]:
    """Redact CV PII, run LLM evidence matching, and verify quotes deterministically."""
    raw_cv = (state.get("cv_text") or "").strip()
    redacted_cv, pii_counts = redact_pii(raw_cv)
    jd_guide = state.get("jd_guide") or {}
    must_haves = list(jd_guide.get("must_have_skills") or [])

    if not redacted_cv:
        empty_checks = [
            {"requirement": req, "status": "Missing", "evidence_quote": ""}
            for req in must_haves
        ]
        verified = verify_cv_quotes(empty_checks, "")
        verified["follow_up_questions"] = ["Ask candidate to send an updated CV before screening."]
        return {
            "redacted_cv_text": "",
            "pii_redactions": pii_counts,
            "cv_match": verified,
            "errors": ["Empty CV provided."],
        }

    llm = get_llm().with_structured_output(CVAnalysisLLM)
    payload = {
        "role_title": jd_guide.get("role_title", ""),
        "must_have_skills": must_haves,
        "redacted_cv": redacted_cv,
    }
    messages = [
        SystemMessage(content=_MATCH_PROMPT),
        HumanMessage(content=json.dumps(payload, indent=2)),
    ]

    errors: list[str] = []
    raw_checks: list[dict[str, Any]] = []
    follow_ups: list[str] = []

    for attempt in range(2):
        try:
            result = llm.invoke(messages)
            parsed = result if isinstance(result, CVAnalysisLLM) else CVAnalysisLLM.model_validate(result)
            raw_checks = [item.model_dump() for item in parsed.skill_checks]
            follow_ups = list(parsed.follow_up_questions)
            break
        except Exception as exc:
            if attempt == 1:
                errors.append(f"CV matching LLM error: {type(exc).__name__}")
                raw_checks = [
                    {"requirement": req, "status": "Missing", "evidence_quote": ""}
                    for req in must_haves
                ]

    verified = verify_cv_quotes(raw_checks, redacted_cv)
    verified["follow_up_questions"] = follow_ups
    if verified["unverified_claims_removed"]:
        errors.append(
            "Guardrail removed unverified skill claim(s) lacking an exact CV quote: "
            + ", ".join(verified["unverified_claims_removed"])
        )

    return {
        "redacted_cv_text": redacted_cv,
        "pii_redactions": pii_counts,
        "cv_match": verified,
        "errors": errors,
    }
