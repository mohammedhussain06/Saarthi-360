"""Node 3: Human-in-the-loop pause where the Franchise Partner makes the final call."""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from src.state import CopilotState


def partner_review(state: CopilotState) -> dict[str, Any]:
    """Pause with interrupt() so the human recruiter enters call notes and final decision."""
    response = interrupt(
        {
            "jd_guide": state.get("jd_guide"),
            "cv_match": state.get("cv_match"),
            "pii_redactions": state.get("pii_redactions"),
        }
    )

    if isinstance(response, dict):
        decision = str(response.get("decision") or "Hold / Needs Clarification").strip()
        notes = str(response.get("notes") or "").strip()
    else:
        decision = "Shortlist for Head Office"
        notes = str(response or "").strip()

    return {
        "partner_decision": decision,
        "partner_notes": notes or "No additional call notes entered.",
    }
