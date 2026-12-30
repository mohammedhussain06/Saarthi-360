"""Node 1: Decode a Head Office JD into plain English and 5 screening questions."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm
from src.schemas import JDGuide
from src.state import CopilotState

_DECODE_PROMPT = """You help Talent Corner franchise partners understand corporate job descriptions quickly.
Given a JD:
1. Summarize what the role actually does in 2 plain-English sentences (avoid jargon).
2. Extract `must_have_skills`: keep every single item from the JD's Must-Have / Required section—never drop one. If a single bullet packs several distinct requirements (for example, 'Fluent in English and Hindi; Mumbai local market experience'), split them into separate atomic items. Extract up to 5 `good_to_have_skills`.
3. List up to 4 `red_flags_to_watch` during screening.
4. Write 3 to 5 phone `screening_questions` that a non-technical recruiter can ask, each with a `good_answer_hint`.
"""


def decode_jd(state: CopilotState) -> dict[str, Any]:
    """Produce a structured JDGuide from the Head Office JD."""
    jd_text = (state.get("jd_text") or "").strip()
    if not jd_text:
        return {
            "jd_guide": {
                "role_title": "Unspecified Role",
                "domain_summary": "No job description was provided.",
                "must_have_skills": ["Relevant work experience"],
                "good_to_have_skills": [],
                "red_flags_to_watch": ["Unclear job scope"],
                "screening_questions": [
                    {
                        "question": "Can you walk me through your most recent role?",
                        "good_answer_hint": "Clear explanation of responsibilities and outcomes.",
                    },
                    {
                        "question": "What notice period and compensation range are you targeting?",
                        "good_answer_hint": "Matches client timeline and budget.",
                    },
                    {
                        "question": "Are you comfortable with the target work location?",
                        "good_answer_hint": "Clear confirmation.",
                    },
                ],
            },
            "errors": ["Empty JD provided; used minimal fallback guide."],
        }

    llm = get_llm().with_structured_output(JDGuide)
    messages = [
        SystemMessage(content=_DECODE_PROMPT),
        HumanMessage(content=f"Job Description:\n{jd_text}"),
    ]

    last_exc: Exception | None = None
    for _ in range(2):
        try:
            result = llm.invoke(messages)
            guide = result if isinstance(result, JDGuide) else JDGuide.model_validate(result)
            return {"jd_guide": guide.model_dump()}
        except Exception as exc:  # pragma: no cover - defensive retry
            last_exc = exc

    return {
        "jd_guide": {
            "role_title": "Target Role",
            "domain_summary": "JD analysis fell back to basic mode due to an LLM error.",
            "must_have_skills": ["Core role experience"],
            "good_to_have_skills": [],
            "red_flags_to_watch": [],
            "screening_questions": [
                {
                    "question": "Walk me through your relevant experience for this role.",
                    "good_answer_hint": "Concrete examples matching the JD.",
                },
                {
                    "question": "What is your current notice period?",
                    "good_answer_hint": "Aligned with client urgency.",
                },
                {
                    "question": "Why are you looking for a change right now?",
                    "good_answer_hint": "Clear, realistic motivation.",
                },
            ],
        },
        "errors": [f"JD decoding error: {type(last_exc).__name__}"],
    }
