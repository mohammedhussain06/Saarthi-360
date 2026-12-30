# Saarthi 360 — AI Franchise Recruitment Copilot

An AI JD-to-Shortlist & Screening Assistant designed for **Talent Corner's Franchise Partner Network**.

**Live Demo:** https://saarthi-360-ddygntbgv88pc2tnp9ck5d.streamlit.app/

## Why It Exists
Talent Corner Head Office secures corporate job orders across IT, BFSI, Engineering, and CXO roles, while Franchise Partners source and screen candidates independently. **Saarthi 360** helps partners decode unfamiliar JDs, verify CV evidence, and prepare structured submission briefs while keeping the **human recruiter in complete control**:

1. **Multi-Format Upload (`src/parsers.py`):** Accepts **PDF (`.pdf`), Word (`.docx`), Images (`.jpg`, `.jpeg`, `.png` via Gemini Vision OCR), and Text (`.txt`, `.md`)** for both JDs and CVs.
2. **JD Decoder (`src/nodes/decode_jd.py`):** Translates any Head Office JD into plain English, red flags, and 3–5 targeted phone-screening questions with answer hints.
3. **Safety-Checked CV Matching (`src/nodes/match_cv.py` & `src/guardrails.py`):**
   - Strips candidate emails, phone numbers, and URLs before calling Gemini.
   - Verifies every matched skill against an **exact verbatim quote** in the CV (hallucinated, redacted, or `< 4`-word claims are downgraded to `Missing` in Python).
   - Never auto-rejects any candidate.
4. **Human-in-the-Loop Decision (`src/nodes/partner_review.py`):** Pauses via LangGraph `interrupt()` so the Franchise Partner records call notes and chooses *Shortlist* or *Hold* on the same `thread_id`.
5. **1-Click Submission Brief (`src/nodes/draft_brief.py` & `src/exporter.py`):** Outputs a traceable Head Office / client brief with separate Skill Gaps and Recruiter Notes sections, downloadable as **Markdown (`.md`), PDF (`.pdf`), or JPEG (`.jpg`)**.

## Folder Structure
```text
tc-franchise-copilot/
├── app.py                     # Streamlit UI with 1-click BFSI sample loader & HITL pause/resume
├── src/
│   ├── config.py              # Free-tier Gemini Flash-Lite (temperature=0) + rate limiter + fallback
│   ├── parsers.py             # Modular PDF, DOCX, TXT, and image (OCR) text extraction
│   ├── exporter.py            # Markdown, PDF (fpdf2), and JPEG (Pillow) brief exporters
│   ├── state.py               # Typed CopilotState
│   ├── schemas.py             # Pydantic models (JDGuide, CVAnalysisLLM, ClientBrief)
│   ├── guardrails.py          # PII redaction & exact CV quote verification
│   ├── graph.py               # 4-node LangGraph StateGraph + InMemorySaver
│   └── nodes/                 # decode_jd.py, match_cv.py, partner_review.py, draft_brief.py
├── samples/                   # Built-in Talent Corner BFSI sample JD & CVs
└── tests/                     # Offline pytest tests (parsers, exporters, PII, quote verification, HITL)
```

## Quick Start
```bash
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
copy .env.example .env   # Add your free GEMINI_API_KEY

# Run offline tests (0 API calls)
pytest -v

# Launch Saarthi 360 UI
python -m streamlit run app.py
```

## Known Limitations
- **Sample data only:** Validated on synthetic BFSI sample JDs/CVs (`samples/`) and offline unit tests; not yet benchmarked on live Talent Corner production postings or real partner calls.
- **Candidate names are not redacted:** `redact_pii()` strips emails, phone numbers, and URLs before calling the LLM, but candidate names and street/city text remain in the CV.
- **Free-tier API privacy:** This prototype uses the free-tier Gemini API, where prompts may be logged or reviewed under free-tier terms. Before uploading real candidate resumes in production, switch to a paid/enterprise LLM tier with zero-data-retention.
