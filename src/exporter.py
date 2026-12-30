"""Modular brief exporters for Markdown, PDF, and JPEG image downloads."""

from __future__ import annotations

import io
import textwrap
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from PIL import Image, ImageDraw, ImageFont


def _latin_safe(text: str) -> str:
    """Replace common Unicode punctuation with ASCII equivalents for standard PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u20b9": "INR ",
    }
    cleaned = text or ""
    for src_ch, dst_ch in replacements.items():
        cleaned = cleaned.replace(src_ch, dst_ch)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def format_brief_markdown(brief: dict[str, Any]) -> str:
    """Format a ClientBrief dict as clean Markdown."""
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
    lines.extend(
        ["", "## Recruiter Notes", brief.get("recruiter_notes") or "No additional call notes entered."]
    )
    lines.extend(["", "## Next Step", brief.get("recommended_next_step", "")])
    return "\n".join(lines) + "\n"


def render_brief_pdf(brief: dict[str, Any]) -> bytes:
    """Render a ClientBrief dict into a clean, readable PDF document."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _write_block(text: str, line_height: float) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            pdf.epw,
            line_height,
            _latin_safe(text),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            wrapmode="CHAR",
        )

    pdf.set_font("Helvetica", style="B", size=16)
    _write_block("Saarthi 360 - Submission Brief", 9)

    pdf.set_font("Helvetica", style="B", size=12)
    _write_block(f"Role: {brief.get('role_title', '')}", 7)
    pdf.set_font("Helvetica", size=10)
    _write_block(f"Partner Decision: {brief.get('partner_decision', '')}", 6)
    pdf.ln(3)

    sections: list[tuple[str, list[str]]] = [
        ("Verified Match Summary", [str(brief.get("verified_match_summary") or "")]),
        (
            "Key Strengths (Quoted from CV)",
            [f"- {item}" for item in (brief.get("key_strengths_with_proof") or [])],
        ),
        (
            "Skill Gaps",
            [f"- {item}" for item in (brief.get("skill_gaps") or [])],
        ),
        (
            "Recruiter Notes",
            [str(brief.get("recruiter_notes") or "No additional call notes entered.")],
        ),
        ("Next Step", [str(brief.get("recommended_next_step") or "")]),
    ]

    for heading, body_lines in sections:
        pdf.set_font("Helvetica", style="B", size=11)
        _write_block(heading, 7)
        pdf.set_font("Helvetica", size=10)
        for line in body_lines:
            _write_block(line, 5.5)
        pdf.ln(2)

    return bytes(pdf.output())


def _load_font(size: int) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - Pillow < 10.1 fallback
        return ImageFont.load_default()


def render_brief_jpeg(brief: dict[str, Any]) -> bytes:
    """Render a ClientBrief dict into a clean, shareable JPEG summary card."""
    width = 1200
    margin = 48
    wrap_chars = 95

    title_font = _load_font(28)
    heading_font = _load_font(20)
    body_font = _load_font(17)

    # Pre-compute wrapped lines so image height fits the brief cleanly
    blocks: list[tuple[str, str, int]] = [
        ("Saarthi 360 - Candidate Submission Brief", "title", 40),
        (f"Role: {brief.get('role_title', '')}", "heading", 30),
        (f"Partner Decision: {brief.get('partner_decision', '')}", "body", 32),
    ]

    sections: list[tuple[str, list[str]]] = [
        ("Verified Match Summary", [str(brief.get("verified_match_summary") or "")]),
        (
            "Key Strengths (Quoted from CV)",
            [f"- {item}" for item in (brief.get("key_strengths_with_proof") or [])],
        ),
        ("Skill Gaps", [f"- {item}" for item in (brief.get("skill_gaps") or [])]),
        (
            "Recruiter Notes",
            [str(brief.get("recruiter_notes") or "No additional call notes entered.")],
        ),
        ("Next Step", [str(brief.get("recommended_next_step") or "")]),
    ]

    for heading, items in sections:
        blocks.append((heading, "heading", 30))
        for raw_line in items:
            wrapped = textwrap.wrap(_latin_safe(raw_line), width=wrap_chars) or [""]
            for idx, wline in enumerate(wrapped):
                gap = 26 if idx < len(wrapped) - 1 else 30
                blocks.append((wline, "body", gap))
        blocks.append(("", "spacer", 12))

    total_height = margin * 2 + sum(step for _, _, step in blocks)
    img = Image.new("RGB", (width, max(600, total_height)), color="#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Clean border around the brief card
    draw.rectangle([(16, 16), (width - 16, img.height - 16)], outline="#CBD5E1", width=2)

    y = margin
    for text, kind, step in blocks:
        if kind == "title":
            draw.text((margin, y), _latin_safe(text), fill="#0F172A", font=title_font)
        elif kind == "heading":
            draw.text((margin, y), _latin_safe(text), fill="#4F46E5", font=heading_font)
        elif kind == "body":
            draw.text((margin, y), _latin_safe(text), fill="#1E293B", font=body_font)
        y += step

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()
