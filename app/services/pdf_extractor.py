from pathlib import Path
import re
from typing import Sequence

import fitz

from app.models.document import PageContent

PDF_MAGIC_BYTES = b"%PDF-"


class PDFExtractionError(Exception):
    """Base exception for PDF validation and extraction failures."""


class EmptyFileError(PDFExtractionError):
    """Raised when an uploaded file has zero bytes."""


class InvalidPDFError(PDFExtractionError):
    """Raised when a file is not a valid PDF (e.g. bad magic bytes)."""


class EncryptedPDFError(PDFExtractionError):
    """Raised when a PDF is password-protected / encrypted."""


class CorruptedPDFError(PDFExtractionError):
    """Raised when a PDF cannot be parsed or has no readable pages."""


def _order_blocks_column_aware(
    blocks: Sequence[tuple[float, float, float, float, str]],
) -> list[tuple[float, float, float, float, str]]:
    """Order text blocks in column-aware reading order using vertical-first XY-cut."""
    if len(blocks) <= 1:
        return list(blocks)

    # 1. Try vertical cut (separates side-by-side columns)
    sorted_x = sorted(blocks, key=lambda b: (b[0], b[1]))
    max_x1 = sorted_x[0][2]
    for i in range(1, len(sorted_x)):
        if sorted_x[i][0] >= max_x1 - 1.0:
            left = _order_blocks_column_aware(sorted_x[:i])
            right = _order_blocks_column_aware(sorted_x[i:])
            return left + right
        if sorted_x[i][2] > max_x1:
            max_x1 = sorted_x[i][2]

    # 2. Try horizontal cut (separates rows/paragraphs top-to-bottom)
    sorted_y = sorted(blocks, key=lambda b: (b[1], b[0]))
    max_y1 = sorted_y[0][3]
    for i in range(1, len(sorted_y)):
        if sorted_y[i][1] >= max_y1 - 1.0:
            top = _order_blocks_column_aware(sorted_y[:i])
            bottom = _order_blocks_column_aware(sorted_y[i:])
            return top + bottom
        if sorted_y[i][3] > max_y1:
            max_y1 = sorted_y[i][3]

    # 3. Fallback for overlapping blocks
    return sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and rejoin words hyphenated across lines while keeping paragraphs."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin hyphenated words across line breaks only when the next line starts with lowercase
    text = re.sub(r"([A-Za-z])-\n[ \t]*([a-z])", r"\1\2", text)

    # Normalize horizontal whitespace per line
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse 3+ newlines into a single blank line (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(
    pdf_bytes: bytes,
    ocr_min_char_threshold: int = 50,
) -> list[PageContent]:
    """Validate PDF bytes and extract cleaned text page by page."""
    if not pdf_bytes:
        raise EmptyFileError("Uploaded file is empty.")

    if not pdf_bytes.startswith(PDF_MAGIC_BYTES):
        raise InvalidPDFError("File does not start with valid PDF magic bytes (%PDF-).")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedPDFError(f"Could not open PDF: {exc}") from exc

    try:
        if doc.needs_pass:
            raise EncryptedPDFError("PDF is password-protected and cannot be extracted.")

        if doc.page_count == 0:
            raise CorruptedPDFError("PDF contains no pages.")

        pages: list[PageContent] = []
        for idx in range(doc.page_count):
            try:
                page = doc.load_page(idx)
                raw_blocks = page.get_text("blocks")
            except Exception as exc:
                raise CorruptedPDFError(
                    f"Failed to read page {idx + 1}: {exc}"
                ) from exc

            # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
            # block_type 0 = text, block_type 1 = image
            text_blocks = [
                (b[0], b[1], b[2], b[3], b[4])
                for b in raw_blocks
                if len(b) >= 7 and b[6] == 0 and isinstance(b[4], str) and b[4].strip()
            ]

            ordered_blocks = _order_blocks_column_aware(text_blocks)
            joined = "\n\n".join(b[4].strip() for b in ordered_blocks)
            cleaned = clean_extracted_text(joined)
            char_count = len(cleaned)

            pages.append(
                PageContent(
                    page_number=idx + 1,
                    text=cleaned,
                    char_count=char_count,
                    needs_ocr=char_count < ocr_min_char_threshold,
                )
            )

        return pages
    finally:
        doc.close()
