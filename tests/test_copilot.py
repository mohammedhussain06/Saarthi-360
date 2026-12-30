"""Offline test suite for TC Franchise Copilot (PII redaction, quote guardrail, HITL)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from docx import Document
from langgraph.types import Command

from src.config import set_llm_override
from src.graph import build_graph, build_initial_state
from src.guardrails import redact_pii, verify_cv_quotes
from src.nodes.decode_jd import decode_jd
from src.parsers import extract_text_from_upload
from src.schemas import CVAnalysisLLM, JDGuide, ScreeningQuestion, SkillEvidence


@pytest.fixture(autouse=True)
def reset_llm():
    set_llm_override(None)
    yield
    set_llm_override(None)


class _FakeStructured:
    def __init__(self, schema: Any, handler: Any) -> None:
        self.schema = schema
        self.handler = handler

    def invoke(self, messages: list[Any]) -> Any:
        return self.handler(self.schema, messages)


class _FakeLLM:
    def __init__(self, cv_checks: list[SkillEvidence] | None = None) -> None:
        self.cv_checks = cv_checks

    def _handle(self, schema: Any, messages: list[Any]) -> Any:
        if schema is JDGuide:
            return JDGuide(
                role_title="Senior Relationship Manager",
                domain_summary="Manages HNI wealth portfolios and regulatory compliance in Mumbai.",
                must_have_skills=["NISM Series V-A", "AUM INR 30 Cr+"],
                good_to_have_skills=["PMS"],
                red_flags_to_watch=["Retail teller ops only"],
                screening_questions=[
                    ScreeningQuestion(question="What AUM did you manage?", good_answer_hint="30 Cr+ HNI portfolio."),
                    ScreeningQuestion(question="Is your NISM V-A active?", good_answer_hint="Valid license date."),
                    ScreeningQuestion(question="How do you run SEBI KYC?", good_answer_hint="Risk profiling before onboarding."),
                ],
            )
        if schema is CVAnalysisLLM:
            payload = json.loads(str(messages[-1].content))
            # Confirm PII was redacted before LLM ever saw the CV text
            assert "ananya@example.com" not in payload["redacted_cv"]
            assert "98201" not in payload["redacted_cv"]
            checks = self.cv_checks or [
                SkillEvidence(
                    requirement="NISM Series V-A",
                    status="Matched",
                    evidence_quote="Active NISM Series V-A Mutual Fund Distributor certified",
                ),
                SkillEvidence(
                    requirement="AUM INR 30 Cr+",
                    status="Matched",
                    evidence_quote="managing an HNI portfolio of INR 65 Cr AUM",
                ),
            ]
            return CVAnalysisLLM(skill_checks=checks, follow_up_questions=["Confirm notice period."])
        raise ValueError(f"Unsupported schema: {schema}")

    def with_structured_output(self, schema: Any) -> _FakeStructured:
        return _FakeStructured(schema, self._handle)


def test_pii_redaction_strips_email_phone_url():
    raw = "Call +91 98201 44510 or email test.user@example.com or visit https://linkedin.com/in/test"
    cleaned, counts = redact_pii(raw)
    assert "test.user@example.com" not in cleaned
    assert "98201" not in cleaned
    assert "https://linkedin.com" not in cleaned
    assert counts == {"emails": 1, "urls": 1, "phones": 1}


def test_pii_redaction_keeps_date_ranges_and_counts_strong_cv_phone():
    text_with_dates = "Priority Banking RM, HDFC Bank, Mumbai (2019 - 2021) | Call 9820144510"
    cleaned_dates, date_counts = redact_pii(text_with_dates)
    assert "2019 - 2021" in cleaned_dates
    assert "9820144510" not in cleaned_dates
    assert date_counts["phones"] == 1

    strong_cv = Path("samples/bfsi_cv_strong.txt").read_text(encoding="utf-8")
    cleaned_cv, cv_counts = redact_pii(strong_cv)
    assert "2019 - 2021" in cleaned_cv
    assert cv_counts["phones"] == 1
    assert cv_counts["emails"] == 1
    assert cv_counts["urls"] == 1


def test_quote_verifier_removes_hallucinated_skill_quotes():
    cv = "Managed retail branch cash reconciliation in Pune."
    checks = [
        {
            "requirement": "NISM Series V-A",
            "status": "Matched",
            "evidence_quote": "Holds NISM Series V-A license",  # Hallucinated: NOT in CV!
        },
        {
            "requirement": "Branch Operations",
            "status": "Matched",
            "evidence_quote": "retail branch cash reconciliation",
        },
    ]
    out = verify_cv_quotes(checks, cv)
    assert out["unverified_claims_removed"] == ["NISM Series V-A"]
    assert out["matched_count"] == 1
    assert out["missing_count"] == 1
    assert out["coverage_pct"] == 50.0


def test_quote_verifier_rejects_header_contact_and_short_city_quotes():
    strong_cv = Path("samples/bfsi_cv_strong.txt").read_text(encoding="utf-8")
    redacted_cv, _ = redact_pii(strong_cv)
    checks = [
        {
            "requirement": "Client Communication",
            "status": "Matched",
            "evidence_quote": "Email: [REDACTED_EMAIL] | Phone: [REDACTED_PHONE]",
        },
        {
            "requirement": "Mumbai Local Market Experience",
            "status": "Matched",
            "evidence_quote": "Location: Mumbai, Maharashtra",  # Only 3 words (< 4)
        },
    ]
    out = verify_cv_quotes(checks, redacted_cv)
    assert out["unverified_claims_removed"] == [
        "Client Communication",
        "Mumbai Local Market Experience",
    ]
    assert out["matched_count"] == 0
    assert out["missing_count"] == 2
    assert out["coverage_pct"] == 0.0


def test_e2e_hitl_pause_and_resume():
    set_llm_override(_FakeLLM())
    graph = build_graph()
    config = {"configurable": {"thread_id": "tc-test-1"}}

    cv_text = (
        "Ananya | ananya@example.com | +91 98201 44510\n"
        "Currently managing an HNI portfolio of INR 65 Cr AUM.\n"
        "Active NISM Series V-A Mutual Fund Distributor certified."
    )
    paused = graph.invoke(build_initial_state("Need RM in Mumbai", cv_text), config=config)
    assert "__interrupt__" in paused

    resumed = graph.invoke(
        Command(resume={"decision": "Shortlist for Head Office", "notes": "30 day notice, fluent Hindi."}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    brief = resumed["client_brief"]
    assert brief["partner_decision"] == "Shortlist for Head Office"
    assert "100.0%" in brief["verified_match_summary"]
    assert brief["recruiter_notes"] == "30 day notice, fluent Hindi."
    assert brief["skill_gaps"] == ["No major skill gaps identified."]


def test_docx_upload_extracts_paragraphs_and_tables():
    doc = Document()
    doc.add_paragraph("Ananya Deshmukh — Wealth Manager")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "NISM Series V-A"
    table.rows[0].cells[1].text = "INR 65 Cr AUM"
    buf = io.BytesIO()
    doc.save(buf)

    text = extract_text_from_upload("ananya_cv.docx", buf.getvalue())
    assert "Wealth Manager" in text
    assert "NISM Series V-A" in text
    assert "INR 65 Cr AUM" in text


def test_image_upload_uses_multimodal_ocr_and_handles_pdf(monkeypatch: pytest.MonkeyPatch):
    class _VisionFakeLLM:
        def invoke(self, messages: list[Any]) -> Any:
            content = messages[0].content
            assert any(part.get("type") == "image_url" for part in content)
            return SimpleNamespace(content="Rohan Kulkarni\nExperience: 5 years in BFSI")

    set_llm_override(_VisionFakeLLM())
    ocr_text = extract_text_from_upload("resume_photo.jpg", b"\xff\xd8\xff\xe0fake-jpeg-bytes")
    assert "Rohan Kulkarni" in ocr_text
    assert "5 years in BFSI" in ocr_text

    # Mock PdfReader for pure-Python offline PDF test
    import src.parsers as parsers_mod

    class _FakePdfReader:
        def __init__(self, stream: Any) -> None:
            self.pages = [SimpleNamespace(extract_text=lambda: "Page 1: Senior RM Mumbai")]

    monkeypatch.setattr(parsers_mod, "PdfReader", _FakePdfReader)
    pdf_text = extract_text_from_upload("candidate.pdf", b"%PDF-1.4 fake")
    assert "Senior RM Mumbai" in pdf_text


def test_decode_jd_sample_yields_consistent_must_have_count_across_two_runs():
    sample_jd = Path("samples/bfsi_jd.txt").read_text(encoding="utf-8")

    class _ConsistentDecodeLLM:
        def with_structured_output(self, schema: Any) -> Any:
            assert schema is JDGuide

            class _Runner:
                def invoke(self, messages: list[Any]) -> JDGuide:
                    system_prompt = str(messages[0].content).lower()
                    assert "split" in system_prompt
                    assert "every" in system_prompt
                    return JDGuide(
                        role_title="Senior Relationship Manager — Wealth & BFSI (Mumbai)",
                        domain_summary="Manages HNI wealth portfolios and regulatory compliance in Mumbai.",
                        must_have_skills=[
                            "4+ years in Wealth Management or Priority Banking with HNI clients",
                            "Active NISM Series V-A Mutual Fund Distributor certification",
                            "Proven track record managing AUM of INR 30 Cr or higher",
                            "Strong knowledge of SEBI compliance",
                            "Client risk profiling",
                            "Fluent in English and Hindi",
                            "Mumbai local market experience",
                        ],
                        good_to_have_skills=["PMS"],
                        red_flags_to_watch=["Retail teller experience only"],
                        screening_questions=[
                            ScreeningQuestion(question="What AUM have you managed?", good_answer_hint="INR 30 Cr+ HNI."),
                            ScreeningQuestion(question="Is your NISM Series V-A active?", good_answer_hint="Valid cert."),
                            ScreeningQuestion(question="How do you run SEBI risk profiling?", good_answer_hint="Pre-onboarding KYC."),
                        ],
                    )

            return _Runner()

    set_llm_override(_ConsistentDecodeLLM())
    state = build_initial_state(sample_jd, "")
    run1 = decode_jd(state)["jd_guide"]
    run2 = decode_jd(state)["jd_guide"]

    assert len(run1["must_have_skills"]) == len(run2["must_have_skills"])
    assert len(run1["must_have_skills"]) == 7


def test_ui_partner_decision_starts_unselected_disables_submit_and_warns_below_50():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path))
    at.session_state["paused_payload"] = {
        "jd_guide": {
            "role_title": "Senior Relationship Manager",
            "domain_summary": "Manages HNI portfolios.",
            "red_flags_to_watch": [],
            "screening_questions": [],
        },
        "cv_match": {
            "coverage_pct": 25.0,
            "skill_checks": [
                {"requirement": "NISM Series V-A", "status": "Missing", "evidence_quote": ""},
            ],
            "follow_up_questions": ["Confirm NISM status."],
            "unverified_claims_removed": [],
        },
        "pii_redactions": {"emails": 1, "phones": 1, "urls": 0},
    }
    at.run()

    assert at.radio[0].value is None
    finalize_btn = next(b for b in at.button if b.label == "Finalize Submission Brief")
    assert finalize_btn.disabled is True
    assert len(at.warning) == 0

    at.radio[0].set_value("Shortlist for Head Office").run()
    finalize_btn_after = next(b for b in at.button if b.label == "Finalize Submission Brief")
    assert finalize_btn_after.disabled is False
    assert any("50%" in w.value for w in at.warning)


def test_quota_and_api_key_error_messages():
    from app import _friendly_error_message

    quota_msg = "The free AI quota is busy. Please try again in a minute."
    assert _friendly_error_message(RuntimeError("HTTP 429 Too Many Requests")) == quota_msg
    assert _friendly_error_message(RuntimeError("Quota exceeded for gemini-3.5-flash-lite")) == quota_msg
    assert _friendly_error_message(RuntimeError("RESOURCE_EXHAUSTED: try later")) == quota_msg

    key_msg = "Missing or invalid GEMINI_API_KEY in .env or Secrets."
    assert _friendly_error_message(RuntimeError("Invalid API key provided")) == key_msg
    assert _friendly_error_message(RuntimeError("PERMISSION_DENIED: bad credentials")) == key_msg

    generic_msg = "Could not process the JD/CV right now. Please try again."
    assert _friendly_error_message(RuntimeError("Unexpected gemini response format")) == generic_msg


def test_brief_exporters_produce_valid_pdf_jpeg_and_markdown():
    from src.exporter import format_brief_markdown, render_brief_jpeg, render_brief_pdf

    sample_brief = {
        "role_title": "Senior Relationship Manager — Wealth & BFSI",
        "partner_decision": "Shortlist for Head Office",
        "verified_match_summary": "Verified 2 full and 0 partial matches out of 2 requirements (100.0% coverage).",
        "key_strengths_with_proof": ['NISM Series V-A (Matched): "Active NISM Series V-A Mutual Fund Distributor"'],
        "skill_gaps": ["No major skill gaps identified."],
        "recruiter_notes": "Confirmed 30-day notice period.",
        "recommended_next_step": "Submit candidate profile to Head Office.",
    }

    md_out = format_brief_markdown(sample_brief)
    assert "## Recruiter Notes" in md_out
    assert "Confirmed 30-day notice period." in md_out

    pdf_bytes = render_brief_pdf(sample_brief)
    assert pdf_bytes.startswith(b"%PDF-")

    jpg_bytes = render_brief_jpeg(sample_brief)
    assert jpg_bytes.startswith(b"\xff\xd8\xff")
