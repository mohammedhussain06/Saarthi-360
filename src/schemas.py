"""Pydantic structured output schemas for TC Franchise Copilot."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ScreeningQuestion(BaseModel):
    """One phone-screening question with guidance for a non-technical partner."""

    question: str = Field(description="Clear question the Franchise Partner can ask on a call.")
    good_answer_hint: str = Field(description="What a strong candidate answer sounds like in plain English.")


class JDGuide(BaseModel):
    """Plain-English breakdown of a Head Office JD for a Franchise Partner."""

    role_title: str = Field(description="Clean role title from the JD.")
    domain_summary: str = Field(description="2-sentence plain-English explanation of what this role actually does.")
    must_have_skills: list[str] = Field(min_length=1, max_length=10, description="Non-negotiable requirements.")
    good_to_have_skills: list[str] = Field(default_factory=list, max_length=5, description="Bonus skills.")
    red_flags_to_watch: list[str] = Field(default_factory=list, max_length=4, description="Common mismatch signals.")
    screening_questions: list[ScreeningQuestion] = Field(
        min_length=3,
        max_length=5,
        description="Targeted screening questions with plain-English answer hints.",
    )


class SkillEvidence(BaseModel):
    """Single skill check backed by a verbatim quote from the candidate's CV."""

    requirement: str = Field(description="Must-have skill from the JD.")
    status: Literal["Matched", "Partial", "Missing"] = Field(description="Match status.")
    evidence_quote: str = Field(
        default="",
        description="Exact verbatim substring copied from the CV if Matched or Partial; empty if Missing.",
    )


class CVAnalysisLLM(BaseModel):
    """Structured CV comparison output produced by the LLM before Python quote verification."""

    skill_checks: list[SkillEvidence] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Specific gaps or claims the Franchise Partner should verify on the phone.",
    )


class ClientBrief(BaseModel):
    """Final candidate submission brief sent by the Franchise Partner to Head Office / client."""

    role_title: str
    partner_decision: str
    verified_match_summary: str
    key_strengths_with_proof: list[str]
    skill_gaps: list[str]
    recruiter_notes: str = ""
    recommended_next_step: str
