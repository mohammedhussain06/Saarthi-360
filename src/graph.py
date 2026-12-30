"""LangGraph StateGraph assembly for TC Franchise Copilot."""

from __future__ import annotations

from typing import Any, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes.decode_jd import decode_jd
from src.nodes.draft_brief import draft_brief
from src.nodes.match_cv import match_cv
from src.nodes.partner_review import partner_review
from src.state import CopilotState


def build_initial_state(jd_text: str, cv_text: str) -> CopilotState:
    """Create a fresh CopilotState dictionary."""
    return {
        "jd_text": jd_text.strip(),
        "cv_text": cv_text.strip(),
        "redacted_cv_text": "",
        "pii_redactions": {"emails": 0, "urls": 0, "phones": 0},
        "jd_guide": None,
        "cv_match": None,
        "partner_decision": None,
        "partner_notes": "",
        "client_brief": None,
        "errors": [],
    }


def build_graph(checkpointer: Optional[Any] = None):
    """Compile the 4-step human-in-the-loop Copilot StateGraph."""
    builder = StateGraph(CopilotState)

    builder.add_node("decode_jd", decode_jd)
    builder.add_node("match_cv", match_cv)
    builder.add_node("partner_review", partner_review)
    builder.add_node("draft_brief", draft_brief)

    builder.add_edge(START, "decode_jd")
    builder.add_edge("decode_jd", "match_cv")
    builder.add_edge("match_cv", "partner_review")
    builder.add_edge("partner_review", "draft_brief")
    builder.add_edge("draft_brief", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
