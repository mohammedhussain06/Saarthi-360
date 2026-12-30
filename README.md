# Saarthi 360 — AI Franchise Recruitment Copilot

An AI JD-to-Shortlist & Screening Assistant designed for **Talent Corner's Franchise Partner Network**.

## Why It Exists
Talent Corner Head Office secures corporate job orders across IT, BFSI, Engineering, and CXO roles, while Franchise Partners source and screen candidates independently. **Saarthi 360** cuts screening prep from ~45 minutes to ~2 minutes while keeping the **human recruiter in complete control**:

1. **Multi-Format Upload (`src/parsers.py`):** Accepts **PDF (`.pdf`), Word (`.docx`), Images (`.jpg`, `.jpeg`, `.png` via Gemini Vision OCR), and Text (`.txt`, `.md`)** for both JDs and CVs.
2. **JD Decoder (`src/nodes/decode_jd.py`):** Translates any Head Office JD into plain English, red flags, and 3–5 targeted phone-screening questions with answer hints.
3. **Safety-Checked CV Matching (`src/nodes/match_cv.py` & `src/guardrails.py`):**
   - Strips candidate PII (emails, phones, URLs) before calling Gemini.
   - Verifies every matched skill against an **exact verbatim quote** in the CV (hallucinated claims are removed automatically in Python).
   - Never auto-rejects any candidate.
4. **Human-in-the-Loop Decision (`src/nodes/partner_review.py`):** Pauses via LangGraph `interrupt()` so the Franchise Partner records call notes and chooses *Shortlist* or *Hold* on the same `thread_id`.
5. **1-Click Submission Brief (`src/nodes/draft_brief.py`):** Outputs a traceable Head Office / client brief from verified quotes and partner notes.

## Folder Structure
```text
tc-franchise-copilot/
├── app.py                     # Streamlit UI with 1-click BFSI sample loader & HITL pause/resume
├── src/
│   ├── config.py              # Free-tier Gemini Flash-Lite + rate limiter + fallback
│   ├── parsers.py             # Modular PDF, DOCX, TXT, and image (OCR) text extraction
│   ├── state.py               # Typed CopilotState
│   ├── schemas.py             # Pydantic models (JDGuide, CVAnalysisLLM, ClientBrief)
│   ├── guardrails.py          # PII redaction & exact CV quote verification
│   ├── graph.py               # 4-node LangGraph StateGraph + InMemorySaver
│   └── nodes/                 # decode_jd.py, match_cv.py, partner_review.py, draft_brief.py
├── samples/                   # Built-in Talent Corner BFSI sample JD & CVs
└── tests/                     # Offline pytest tests (parsers, PII, quote verification, HITL)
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
