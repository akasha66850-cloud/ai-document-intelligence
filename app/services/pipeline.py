from pathlib import Path
from typing import Callable
from uuid import UUID

from app.config import settings
from app.models.chunk import DocumentChunksRecord
from app.models.document import DocumentRecord
from app.services.chunker import chunk_and_save_document, delete_chunks
from app.services.ocr import OCRRunResult, ocr_pdf_pages
from app.services.storage import DocumentStorage
from app.services.vector_store import ChromaVectorStore


def rechunk_and_invalidate_vectors(
    document: DocumentRecord,
    data_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    vector_store: ChromaVectorStore | None = None,
    storage: DocumentStorage | None = None,
) -> DocumentChunksRecord:
    """Re-chunk a document, remove any old vectors, and clear needs_rechunk."""
    record = chunk_and_save_document(
        document,
        data_dir=data_dir,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    store = vector_store or ChromaVectorStore(data_dir)
    store.delete_document_vectors(document.document_id)
    doc_storage = storage or DocumentStorage(data_dir)
    doc_storage.set_needs_rechunk(document.document_id, needs_rechunk=False)
    return record


def run_ocr_on_existing_document(
    document_id: UUID,
    storage: DocumentStorage,
    data_dir: Path,
    owner_id: str = "default",
    vector_store: ChromaVectorStore | None = None,
    languages: str | None = None,
    dpi: int | None = None,
    max_image_dim: int | None = None,
    page_timeout_seconds: int | None = None,
    low_confidence_threshold: float | None = None,
    ocr_min_char_threshold: int | None = None,
    user_page_limit: int | None = None,
    tesseract_cmd: str | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> tuple[DocumentRecord, OCRRunResult]:
    """Run OCR on needs_ocr pages of an existing document and safely invalidate stale artifacts."""
    doc = storage.get_document(document_id, owner_id=owner_id)
    if doc is None:
        raise FileNotFoundError(f"Document {document_id} not found.")

    pdf_bytes = storage.get_pdf_bytes(document_id, owner_id=owner_id)
    if pdf_bytes is None:
        raise FileNotFoundError(f"PDF file for document {document_id} not found.")

    ocr_result = ocr_pdf_pages(
        pdf_bytes=pdf_bytes,
        pages=doc.pages,
        data_dir=data_dir,
        owner_id=owner_id,
        languages=languages or settings.ocr_languages,
        dpi=dpi or settings.ocr_dpi,
        max_image_dim=max_image_dim or settings.ocr_max_image_dim,
        page_timeout_seconds=page_timeout_seconds or settings.ocr_page_timeout_seconds,
        low_confidence_threshold=(
            low_confidence_threshold
            if low_confidence_threshold is not None
            else settings.ocr_low_confidence_threshold
        ),
        ocr_min_char_threshold=(
            ocr_min_char_threshold
            if ocr_min_char_threshold is not None
            else settings.ocr_min_char_threshold
        ),
        user_page_limit=(
            user_page_limit
            if user_page_limit is not None
            else settings.ocr_user_page_limit
        ),
        tesseract_cmd=tesseract_cmd if tesseract_cmd is not None else settings.tesseract_cmd,
        progress_cb=progress_cb,
    )

    if ocr_result.text_changed:
        # Remove vectors first so old content cannot stay searchable if removal fails
        if (Path(data_dir) / "chroma").exists() or vector_store is not None:
            store = vector_store or ChromaVectorStore(data_dir)
            store.delete_document_vectors(document_id)
        delete_chunks(document_id, data_dir)
        storage.keyword_path(document_id).unlink(missing_ok=True)
        updated_doc = storage.update_document_pages(
            document_id=document_id,
            pages=ocr_result.pages,
            needs_rechunk=True,
            owner_id=owner_id,
        )
    else:
        updated_doc = storage.update_document_pages(
            document_id=document_id,
            pages=ocr_result.pages,
            needs_rechunk=doc.needs_rechunk,
            owner_id=owner_id,
        )

    assert updated_doc is not None
    return updated_doc, ocr_result
