"""Typed LangGraph state for TC Franchise Copilot."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional
from typing_extensions import TypedDict


class CopilotState(TypedDict):
    jd_text: str                                                        # Raw job description provided by Head Office
    cv_text: str                                                        # Raw candidate CV text uploaded by the Franchise Partner
    redacted_cv_text: str                                               # PII-redacted CV text sent safely to the LLM
    pii_redactions: dict[str, int]                                      # Counts of emails, phones, and URLs stripped before LLM call
    jd_guide: Optional[dict[str, Any]]                                  # Plain-English JD breakdown, red flags, and 5 screening questions
    cv_match: Optional[dict[str, Any]]                                  # Evidence-backed skill matches verified against exact CV quotes
    partner_decision: Optional[str]                                     # Human decision collected via interrupt() ('Shortlist' or 'Hold')
    partner_notes: str                                                  # Call notes entered by the Franchise Partner during review
    client_brief: Optional[dict[str, Any]]                              # Final Head Office / client submission summary
    errors: Annotated[list[str], operator.add]                          # Non-fatal warnings logged during execution
