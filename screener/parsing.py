"""Step 1: PDF to numbered lines.

Lines are the unit of evidence: the judge cites line IDs and the verifier
checks quotes against them, so numbering must be stable and 1-based.
We do not OCR. A scanned PDF with no text layer is rejected with a clear error
rather than scored as an empty (and therefore 0-scoring) resume.
"""

import pymupdf as fitz

from screener.schemas import ResumeLine


class EmptyResumeError(ValueError):
    """Raised when a file has no extractable text (e.g. a scanned image PDF)."""


def lines_from_text(text: str) -> list[ResumeLine]:
    """Split text into numbered, non-empty, whitespace-normalised lines."""
    cleaned = [" ".join(raw.split()) for raw in text.splitlines()]
    kept = [line for line in cleaned if line]
    return [ResumeLine(id=i, text=line) for i, line in enumerate(kept, start=1)]


def extract_text(pdf_bytes: bytes) -> str:
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several types for corrupt files
        raise EmptyResumeError(f"Not a readable PDF: {exc}") from exc
    with doc:
        # sort=True orders text blocks top-to-bottom, left-to-right, which keeps
        # two-column layouts from interleaving mid-sentence as often.
        return "\n".join(page.get_text("text", sort=True) for page in doc)


def parse_pdf(pdf_bytes: bytes) -> list[ResumeLine]:
    lines = lines_from_text(extract_text(pdf_bytes))
    if not lines:
        raise EmptyResumeError("No extractable text found. Scanned PDFs are not supported (no OCR).")
    return lines
