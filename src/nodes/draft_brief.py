"""Node 4: Assemble the final Head Office / client submission brief deterministically."""

from __future__ import annotations

from typing import Any

from src.schemas import ClientBrief
from src.state import CopilotState


def draft_brief(state: CopilotState) -> dict[str, Any]:
    """Build a traceable ClientBrief strictly from verified quotes and partner notes."""
    jd_guide = state.get("jd_guide") or {}
    cv_match = state.get("cv_match") or {}
    role_title = str(jd_guide.get("role_title") or "Target Role")
    decision = str(state.get("partner_decision") or "Hold / Needs Clarification")
    partner_notes = str(state.get("partner_notes") or "").strip()

    matched = cv_match.get("matched_count", 0)
    partial = cv_match.get("partial_count", 0)
    total = cv_match.get("total_requirements", 0)
    cov = cv_match.get("coverage_pct", 0.0)

    strengths: list[str] = []
    gaps: list[str] = []
    for item in cv_match.get("skill_checks") or []:
        req = item.get("requirement", "")
        status = item.get("status", "Missing")
        quote = item.get("evidence_quote", "")
        if status in {"Matched", "Partial"} and quote:
            strengths.append(f"{req} ({status}): \"{quote}\"")
        else:
            gaps.append(f"Missing or unverified in CV: {req}")

    if partner_notes:
        gaps.append(f"Recruiter call notes: {partner_notes}")

    next_step = (
        "Submit candidate profile to Talent Corner Head Office / client for interview scheduling."
        if "shortlist" in decision.lower()
        else "Keep candidate on hold pending clarification of missing requirements."
    )

    brief = ClientBrief(
        role_title=role_title,
        partner_decision=decision,
        verified_match_summary=(
            f"Verified {matched} full and {partial} partial matches out of {total} must-have "
            f"requirements ({cov}% evidence-backed coverage)."
        ),
        key_strengths_with_proof=strengths or ["No verified must-have quotes found in CV."],
        gaps_and_call_notes=gaps or ["No major skill gaps identified."],
        recommended_next_step=next_step,
    )

    return {"client_brief": brief.model_dump()}
