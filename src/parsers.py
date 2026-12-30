"""Modular text extraction for TXT, PDF, Word (.docx), and image uploads."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

from docx import Document
from langchain_core.messages import HumanMessage
from pypdf import PdfReader

from src.config import get_llm

SUPPORTED_EXTENSIONS: tuple[str, ...] = ("txt", "md", "pdf", "docx", "jpg", "jpeg", "png")

_IMAGE_MIME_TYPES: dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}

_OCR_PROMPT = (
    "Transcribe all readable text from this document image verbatim. "
    "Preserve headings and bullet points cleanly. Do not summarize, interpret, or invent any text."
)


def extract_text_from_pdf(raw_bytes: bytes) -> str:
    """Extract selectable text from all pages of a PDF file."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(p for p in pages if p).strip()
    if not text:
        raise ValueError(
            "This PDF appears to be a scanned image with no selectable text. "
            "Please upload it as a JPG/PNG screenshot or paste the text directly."
        )
    return text


def extract_text_from_docx(raw_bytes: bytes) -> str:
    """Extract paragraphs and table text from a Word (.docx) file."""
    doc = Document(io.BytesIO(raw_bytes))
    blocks: list[str] = []

    for para in doc.paragraphs:
        cleaned = para.text.strip()
        if cleaned:
            blocks.append(cleaned)

    # Many resumes use 2-column tables for skills/experience
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                blocks.append(" | ".join(dict.fromkeys(cells)))

    text = "\n".join(blocks).strip()
    if not text:
        raise ValueError("No readable text was found inside this Word (.docx) file.")
    return text


def extract_text_from_image(raw_bytes: bytes, mime_type: str) -> str:
    """Use Gemini multimodal vision to transcribe text from a JPG/JPEG/PNG document."""
    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    message = HumanMessage(
        content=[
            {"type": "text", "text": _OCR_PROMPT},
            {"type": "image_url", "image_url": f"data:{mime_type};base64,{b64}"},
        ]
    )
    llm = get_llm()
    response: Any = llm.invoke([message])
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = [
            str(item.get("text", "")) if isinstance(item, dict) else str(item)
            for item in content
        ]
        text = "\n".join(p for p in parts if p).strip()
    else:
        text = str(content or "").strip()

    if not text:
        raise ValueError("Could not read any text from this image. Try a clearer photo or paste the text.")
    return text


def extract_text_from_upload(filename: str, raw_bytes: bytes) -> str:
    """Route an uploaded file to the right parser by extension."""
    ext = Path(filename or "").suffix.lower()
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    if ext in {".txt", ".md"}:
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError(f"Uploaded file '{filename}' contains no text.")
        return text

    if ext == ".pdf":
        return extract_text_from_pdf(raw_bytes)

    if ext == ".docx":
        return extract_text_from_docx(raw_bytes)

    if ext == ".doc":
        raise ValueError("Legacy '.doc' binary files are not supported. Please save as '.docx' or '.pdf'.")

    if ext in _IMAGE_MIME_TYPES:
        return extract_text_from_image(raw_bytes, _IMAGE_MIME_TYPES[ext])

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported formats: {', '.join(SUPPORTED_EXTENSIONS)}."
    )
