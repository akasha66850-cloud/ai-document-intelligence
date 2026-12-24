from pathlib import Path
from typing import Awaitable, BinaryIO, Callable

from app.config import settings
from app.models.document import DocumentRecord
from app.services.ocr import OCRError, ocr_pdf_pages
from app.services.pdf_extractor import (
    EmptyFileError,
    InvalidPDFError,
    PDFExtractionError,
    PDF_MAGIC_BYTES,
    extract_pdf_pages,
)
from app.services.storage import DocumentStorage, compute_sha256

CHUNK_SIZE = 64 * 1024  # 64 KB


class FileTooLargeError(PDFExtractionError):
    """Raised when an uploaded file exceeds the configured size limit."""


def validate_pdf_extension(filename: str | None) -> None:
    """Ensure the provided filename has a .pdf extension."""
    if Path(filename or "").suffix.lower() != ".pdf":
        raise InvalidPDFError("Only .pdf files are accepted.")


async def read_async_stream_with_limit(
    read_fn: Callable[[int], Awaitable[bytes]],
    max_bytes: int,
) -> bytes:
    """Read an async byte stream in chunks, aborting as soon as max_bytes is exceeded."""
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = await read_fn(CHUNK_SIZE)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def read_sync_stream_with_limit(stream: BinaryIO, max_bytes: int) -> bytes:
    """Read a sync file-like stream in chunks, aborting as soon as max_bytes is exceeded."""
    chunks: list[bytes] = []
    total_size = 0
    while True:
        chunk = stream.read(CHUNK_SIZE)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise FileTooLargeError(
                f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def ingest_pdf_with_ocr(
    filename: str | None,
    pdf_bytes: bytes,
    storage: DocumentStorage,
    max_upload_size_bytes: int,
    ocr_min_char_threshold: int = 50,
    owner_id: str = "default",
    run_ocr: bool = True,
    ocr_languages: str | None = None,
    ocr_dpi: int | None = None,
    ocr_max_image_dim: int | None = None,
    ocr_page_timeout_seconds: int | None = None,
    ocr_low_confidence_threshold: float | None = None,
    ocr_user_page_limit: int | None = None,
    tesseract_cmd: str | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> tuple[DocumentRecord, bool, str | None]:
    """Validate, deduplicate, extract, optionally OCR scanned pages, and persist a PDF."""
    validate_pdf_extension(filename)

    if len(pdf_bytes) > max_upload_size_bytes:
        raise FileTooLargeError(
            f"File exceeds maximum allowed size of {max_upload_size_bytes // (1024 * 1024)} MB."
        )

    if not pdf_bytes:
        raise EmptyFileError("Uploaded file is empty.")

    if not pdf_bytes.startswith(PDF_MAGIC_BYTES):
        raise InvalidPDFError("Invalid PDF file: missing %PDF- magic bytes.")

    sha256 = compute_sha256(pdf_bytes)
    existing = storage.find_by_sha256(sha256, owner_id=owner_id)
    if existing is not None:
        return existing, True, None

    pages = extract_pdf_pages(
        pdf_bytes,
        ocr_min_char_threshold=ocr_min_char_threshold,
    )

    ocr_warning: str | None = None
    if run_ocr and any(p.needs_ocr for p in pages):
        try:
            ocr_result = ocr_pdf_pages(
                pdf_bytes=pdf_bytes,
                pages=pages,
                data_dir=storage.data_dir,
                owner_id=owner_id,
                languages=ocr_languages or settings.ocr_languages,
                dpi=ocr_dpi or settings.ocr_dpi,
                max_image_dim=ocr_max_image_dim or settings.ocr_max_image_dim,
                page_timeout_seconds=ocr_page_timeout_seconds or settings.ocr_page_timeout_seconds,
                low_confidence_threshold=(
                    ocr_low_confidence_threshold
                    if ocr_low_confidence_threshold is not None
                    else settings.ocr_low_confidence_threshold
                ),
                ocr_min_char_threshold=ocr_min_char_threshold,
                user_page_limit=(
                    ocr_user_page_limit
                    if ocr_user_page_limit is not None
                    else settings.ocr_user_page_limit
                ),
                tesseract_cmd=tesseract_cmd if tesseract_cmd is not None else settings.tesseract_cmd,
                progress_cb=progress_cb,
            )
            pages = ocr_result.pages
            ocr_warning = ocr_result.warning
        except OCRError as exc:
            # Keep the upload and leave scanned pages marked needs_ocr
            ocr_warning = str(exc)

    record, is_duplicate = storage.save_document(
        filename=filename,
        pdf_bytes=pdf_bytes,
        pages=pages,
        sha256=sha256,
        owner_id=owner_id,
    )
    return record, is_duplicate, ocr_warning


def ingest_pdf_bytes(
    filename: str | None,
    pdf_bytes: bytes,
    storage: DocumentStorage,
    max_upload_size_bytes: int,
    ocr_min_char_threshold: int = 50,
    owner_id: str = "default",
    run_ocr: bool = True,
) -> tuple[DocumentRecord, bool]:
    """Validate, deduplicate, extract, and persist an uploaded PDF."""
    record, is_duplicate, _ = ingest_pdf_with_ocr(
        filename=filename,
        pdf_bytes=pdf_bytes,
        storage=storage,
        max_upload_size_bytes=max_upload_size_bytes,
        ocr_min_char_threshold=ocr_min_char_threshold,
        owner_id=owner_id,
        run_ocr=run_ocr,
    )
    return record, is_duplicate
