"""Clean Streamlit UI for Saarthi 360 (AI Franchise Recruitment Copilot for Talent Corner)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from src.graph import build_graph, build_initial_state
from src.parsers import SUPPORTED_EXTENSIONS, extract_text_from_upload

st.set_page_config(page_title="Saarthi 360 — Talent Corner AI Copilot", layout="wide")

_SAMPLES_DIR = Path("samples")


@st.cache_resource
def get_copilot_graph():
    """Keep compiled LangGraph + InMemorySaver across Streamlit reruns."""
    return build_graph(checkpointer=InMemorySaver())


def _init_session() -> None:
    defaults: dict[str, Any] = {
        "thread_id": f"saarthi-{uuid.uuid4().hex[:8]}",
        "jd_input": "",
        "cv_input": "",
        "jd_file_sig": None,
        "cv_file_sig": None,
        "paused_payload": None,
        "final_state": None,
        "steps_log": [],
        "run_error": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_session() -> None:
    st.session_state.thread_id = f"saarthi-{uuid.uuid4().hex[:8]}"
    st.session_state.jd_input = ""
    st.session_state.cv_input = ""
    st.session_state.jd_file_sig = None
    st.session_state.cv_file_sig = None
    st.session_state.paused_payload = None
    st.session_state.final_state = None
    st.session_state.steps_log = []
    st.session_state.run_error = None
    st.session_state.pop("partner_decision_radio", None)
    st.session_state.pop("partner_notes_input", None)


def _load_sample(cv_filename: str) -> None:
    jd_path = _SAMPLES_DIR / "bfsi_jd.txt"
    cv_path = _SAMPLES_DIR / cv_filename
    if jd_path.exists():
        st.session_state.jd_input = jd_path.read_text(encoding="utf-8")
    if cv_path.exists():
        st.session_state.cv_input = cv_path.read_text(encoding="utf-8")


def _handle_upload(uploaded_file: Any, text_key: str, sig_key: str) -> None:
    """Parse an uploaded TXT, PDF, Word (.docx), or JPG/PNG file once per upload."""
    if uploaded_file is None:
        return
    sig = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get(sig_key) == sig:
        return
    try:
        with st.spinner(f"Reading {uploaded_file.name}..."):
            extracted = extract_text_from_upload(uploaded_file.name, uploaded_file.getvalue())
        st.session_state[text_key] = extracted
        st.session_state[sig_key] = sig
        st.session_state.run_error = None
    except Exception as exc:
        st.session_state.run_error = str(exc)


def _format_brief_markdown(brief: dict[str, Any]) -> str:
    lines = [
        f"# Saarthi 360 — Candidate Submission Brief: {brief.get('role_title', '')}",
        f"**Partner Decision:** {brief.get('partner_decision', '')}",
        "",
        "## Verified Match Summary",
        brief.get("verified_match_summary", ""),
        "",
        "## Key Strengths (Quoted from CV)",
    ]
    for s in brief.get("key_strengths_with_proof") or []:
        lines.append(f"- {s}")
    lines.extend(["", "## Skill Gaps"])
    for g in brief.get("skill_gaps") or []:
        lines.append(f"- {g}")
    lines.extend(["", "## Recruiter Notes", brief.get("recruiter_notes") or "No additional call notes entered."])
    lines.extend(["", "## Next Step", brief.get("recommended_next_step", "")])
    return "\n".join(lines) + "\n"


def _friendly_error_message(exc: Exception) -> str:
    """Map technical exceptions to plain-English user messages."""
    msg = str(exc).lower()
    if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "The free AI quota is busy. Please try again in a minute."
    if "api key" in msg or "api_key" in msg or "permission" in msg:
        return "Missing or invalid GEMINI_API_KEY in .env or Secrets."
    return "Could not process the JD/CV right now. Please try again."


def _run_stream(payload: Any, thread_id: str) -> None:
    graph = get_copilot_graph()
    config = {"configurable": {"thread_id": thread_id}}
    steps = list(st.session_state.steps_log)

    with st.container(border=True):
        st.markdown("**Saarthi 360 Progress**")
        log_box = st.empty()

        def _draw() -> None:
            log_box.markdown("\n".join(f"- {s}" for s in steps) if steps else "_Starting..._")

        _draw()
        interrupt_val = None
        for chunk in graph.stream(payload, config=config, stream_mode="updates"):
            if not isinstance(chunk, dict):
                continue
            if "__interrupt__" in chunk:
                intr = chunk["__interrupt__"]
                if intr:
                    interrupt_val = getattr(intr[0], "value", intr[0])
                continue
            for node_name in chunk:
                labels = {
                    "decode_jd": "Decoded JD into plain English & screening questions",
                    "match_cv": "Redacted PII & verified CV skills against exact quotes",
                    "partner_review": "Recorded Franchise Partner decision & call notes",
                    "draft_brief": "Generated Head Office submission brief",
                }
                if node_name in labels:
                    steps.append(labels[node_name])
                    st.session_state.steps_log = list(steps)
                    _draw()

    snap = graph.get_state(config)
    if interrupt_val is None and getattr(snap, "interrupts", None):
        interrupt_val = getattr(snap.interrupts[0], "value", snap.interrupts[0])

    if interrupt_val is not None:
        st.session_state.paused_payload = interrupt_val
        st.session_state.final_state = None
    else:
        st.session_state.paused_payload = None
        st.session_state.final_state = dict(snap.values)


def main() -> None:
    _init_session()

    col_title, col_reset = st.columns([4, 1], vertical_alignment="center")
    with col_title:
        st.title("Saarthi 360")
        st.caption(
            "Franchise Recruitment Copilot for Talent Corner — "
            "AI preps the evidence, humans make the hiring decision."
        )
        st.caption("Demo: please use sample or anonymised CVs. Nothing is stored.")
    with col_reset:
        if st.button("New Review", use_container_width=True):
            _reset_session()
            st.rerun()

    if st.session_state.run_error:
        st.error(st.session_state.run_error)

    # --- SCREEN 2: Partner Review (HITL Interrupt Pause) ---
    if st.session_state.paused_payload is not None:
        payload = st.session_state.paused_payload
        jd_guide = payload.get("jd_guide") or {}
        cv_match = payload.get("cv_match") or {}
        pii = payload.get("pii_redactions") or {}

        st.info(
            f"PII Safety Guardrail: Redacted {pii.get('emails', 0)} email(s), "
            f"{pii.get('phones', 0)} phone(s), and {pii.get('urls', 0)} URL(s) before calling the LLM."
        )

        col_jd, col_cv = st.columns(2)
        with col_jd:
            with st.container(border=True):
                st.subheader(f"1. JD Guide — {jd_guide.get('role_title', 'Role')}")
                st.write(jd_guide.get("domain_summary", ""))
                st.markdown("**Red Flags to Watch:**")
                for rf in jd_guide.get("red_flags_to_watch") or []:
                    st.markdown(f"- {rf}")
                st.markdown("**Phone-Screening Questions:**")
                for idx, sq in enumerate(jd_guide.get("screening_questions") or [], start=1):
                    st.markdown(f"**Q{idx}. {sq.get('question', '')}**")
                    st.caption(f"Look for: {sq.get('good_answer_hint', '')}")

        with col_cv:
            with st.container(border=True):
                st.subheader("2. Evidence-Backed CV Match")
                st.metric(
                    "Verified Requirement Coverage",
                    f"{cv_match.get('coverage_pct', 0.0)}%",
                    help="Computed in Python solely from verified CV quotes.",
                )
                if cv_match.get("unverified_claims_removed"):
                    st.warning(
                        "Guardrail removed unverified LLM claim(s) without an exact CV quote: "
                        + ", ".join(cv_match["unverified_claims_removed"])
                    )
                st.dataframe(
                    [
                        {
                            "Requirement": c["requirement"],
                            "Status": c["status"],
                            "Exact CV Quote": c["evidence_quote"] or "—",
                        }
                        for c in (cv_match.get("skill_checks") or [])
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                if cv_match.get("follow_up_questions"):
                    st.markdown("**Gaps to Verify on Call:**")
                    for fq in cv_match["follow_up_questions"]:
                        st.markdown(f"- {fq}")

        with st.container(border=True):
            st.subheader("3. Partner Review & Decision (Human-in-the-Loop)")
            decision = st.radio(
                "Your Decision",
                ["Shortlist for Head Office", "Hold / Needs Clarification"],
                index=None,
                horizontal=True,
                key="partner_decision_radio",
            )
            coverage_pct = float(cv_match.get("coverage_pct", 0.0))
            if decision and coverage_pct < 50.0 and "shortlist" in decision.lower():
                st.warning(
                    f"Low verified coverage ({coverage_pct}% < 50%). "
                    "Please verify missing skills on the call and explain your reasoning in the notes below before shortlisting."
                )
            notes = st.text_area(
                "Phone Screening Notes",
                placeholder="e.g. Candidate confirmed notice period is 30 days and active NISM V-A license.",
                key="partner_notes_input",
            )
            submitted = st.button(
                "Finalize Submission Brief",
                type="primary",
                disabled=(decision is None),
            )

        if submitted:
            try:
                _run_stream(Command(resume={"decision": decision, "notes": notes}), st.session_state.thread_id)
                st.rerun()
            except Exception as exc:
                st.session_state.run_error = _friendly_error_message(exc)
                st.rerun()
        return

    # --- SCREEN 3: Final Head Office / Client Brief ---
    if st.session_state.final_state is not None:
        brief = st.session_state.final_state.get("client_brief") or {}
        cv_match_final = st.session_state.final_state.get("cv_match") or {}
        cov_final = float(cv_match_final.get("coverage_pct", 0.0))
        if cov_final < 50.0 and "shortlist" in str(brief.get("partner_decision", "")).lower():
            st.warning(
                f"Low coverage alert: candidate was shortlisted with {cov_final}% verified CV coverage (< 50%). "
                "Review the recruiter notes below before sending to Head Office."
            )

        with st.container(border=True):
            st.subheader(f"Submission Brief — {brief.get('role_title', '')}")
            st.markdown(f"**Partner Decision:** `{brief.get('partner_decision', '')}`")
            st.write(brief.get("verified_match_summary", ""))

            st.markdown("**Key Strengths (Verified CV Quotes)**")
            for item in brief.get("key_strengths_with_proof") or []:
                st.markdown(f"- {item}")

            st.markdown("**Skill Gaps**")
            for item in brief.get("skill_gaps") or []:
                st.markdown(f"- {item}")

            st.markdown("**Recruiter Notes**")
            st.write(brief.get("recruiter_notes") or "No additional call notes entered.")

            st.info(f"**Next Step:** {brief.get('recommended_next_step', '')}")

        md_text = _format_brief_markdown(brief)
        st.download_button(
            "Download Submission Brief (.md)",
            data=md_text,
            file_name="saarthi360_submission_brief.md",
            mime="text/markdown",
            type="primary",
        )
        return

    # --- SCREEN 1: Input JD & CV ---
    st.markdown("**Quick Samples (Talent Corner BFSI Role)**")
    s1, s2, _ = st.columns([1.4, 1.4, 2.2])
    if s1.button("Load Strong CV Sample", use_container_width=True):
        _load_sample("bfsi_cv_strong.txt")
        st.rerun()
    if s2.button("Load Gap CV Sample", use_container_width=True):
        _load_sample("bfsi_cv_gap.txt")
        st.rerun()

    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            jd_upload = st.file_uploader(
                "Upload Head Office JD (PDF, Word, Image, or TXT)",
                type=list(SUPPORTED_EXTENSIONS),
                key="jd_uploader",
            )
            _handle_upload(jd_upload, "jd_input", "jd_file_sig")
            jd_text = st.text_area(
                "Head Office Job Description *",
                key="jd_input",
                height=240,
                placeholder="Upload a file above or paste the job description from Head Office...",
            )
        with c2:
            cv_upload = st.file_uploader(
                "Upload Candidate CV (PDF, Word, Image, or TXT)",
                type=list(SUPPORTED_EXTENSIONS),
                key="cv_uploader",
            )
            _handle_upload(cv_upload, "cv_input", "cv_file_sig")
            cv_text = st.text_area(
                "Candidate CV *",
                key="cv_input",
                height=240,
                placeholder="Upload PDF/Word/JPG/PNG/TXT above or paste CV text (emails/phones auto-redacted)...",
            )

        run_clicked = st.button("Decode JD & Match CV", type="primary")

    if run_clicked:
        if not jd_text.strip() or not cv_text.strip():
            st.error("Please provide both a Job Description and a Candidate CV.")
        else:
            st.session_state.thread_id = f"saarthi-{uuid.uuid4().hex[:8]}"
            st.session_state.steps_log = []
            st.session_state.run_error = None
            try:
                _run_stream(build_initial_state(jd_text, cv_text), st.session_state.thread_id)
                st.rerun()
            except Exception as exc:
                st.session_state.run_error = _friendly_error_message(exc)
                st.rerun()


if __name__ == "__main__":
    main()
