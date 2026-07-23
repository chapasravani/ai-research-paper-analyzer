"""
pdf_reader.py
=============
PDF ingestion utilities. Reads an entire research paper PDF, page by page,
preserving reading order, and returns clean, concatenated plain text ready
for downstream LLM agents.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from pypdf import PdfReader

from utils import get_logger

logger = get_logger(__name__)


class PDFReadError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


def _clean_page_text(text: str) -> str:
    """Normalize whitespace and strip common PDF extraction artifacts."""
    if not text:
        return ""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract and concatenate text from every page of a PDF, in order.

    Args:
        pdf_path: Filesystem path to the PDF file.

    Returns:
        The full extracted text of the document, with page boundaries
        marked for traceability.

    Raises:
        PDFReadError: If the file does not exist, is not a valid PDF, or
            no text could be extracted (e.g. a purely scanned/image PDF).
    """
    path = Path(pdf_path)
    if not path.exists():
        raise PDFReadError(f"PDF file not found: {pdf_path}")

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001 - surface as domain-specific error
        raise PDFReadError(f"Failed to open PDF '{pdf_path}': {exc}") from exc

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            raise PDFReadError(
                f"PDF '{pdf_path}' is encrypted and could not be decrypted: {exc}"
            ) from exc

    page_texts: List[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to extract text from page %d: %s", page_number, exc)
            raw = ""
        cleaned = _clean_page_text(raw)
        if cleaned:
            page_texts.append(f"[PAGE {page_number}]\n{cleaned}")

    if not page_texts:
        raise PDFReadError(
            f"No extractable text found in '{pdf_path}'. "
            "The document may be a scanned image without OCR."
        )

    full_text = "\n\n".join(page_texts)
    logger.info(
        "Extracted %d pages / %d characters from '%s'",
        len(page_texts),
        len(full_text),
        pdf_path,
    )
    return full_text
