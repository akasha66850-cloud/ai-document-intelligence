from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from app.config import Settings, settings
from app.models.document import (
    DocumentRecord,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.ingestion import (
    FileTooLargeError,
    ingest_pdf_with_ocr,
    read_async_stream_with_limit,
    validate_pdf_extension,
)
from app.services.pdf_extractor import (
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    InvalidPDFError,
)
from app.services.storage import DocumentStorage, OwnershipError

router = APIRouter(prefix="/documents", tags=["documents"])


def get_settings() -> Settings:
    return settings


def get_storage(cfg: Settings = Depends(get_settings)) -> DocumentStorage:
    return DocumentStorage(cfg.data_dir)


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    cfg: Settings = Depends(get_settings),
    storage: DocumentStorage = Depends(get_storage),
) -> DocumentUploadResponse:
    """Upload a single PDF, extract text page-by-page (with OCR on scanned pages), and store as JSON."""
    try:
        validate_pdf_extension(file.filename)
        pdf_bytes = await read_async_stream_with_limit(file.read, cfg.max_upload_size_bytes)
        record, is_duplicate, ocr_warning = ingest_pdf_with_ocr(
            filename=file.filename,
            pdf_bytes=pdf_bytes,
            storage=storage,
            max_upload_size_bytes=cfg.max_upload_size_bytes,
            ocr_min_char_threshold=cfg.ocr_min_char_threshold,
            owner_id="default",
            run_ocr=True,
            ocr_languages=cfg.ocr_languages,
            ocr_dpi=cfg.ocr_dpi,
            ocr_max_image_dim=cfg.ocr_max_image_dim,
            ocr_page_timeout_seconds=cfg.ocr_page_timeout_seconds,
            ocr_low_confidence_threshold=cfg.ocr_low_confidence_threshold,
            ocr_user_page_limit=cfg.ocr_user_page_limit,
            tesseract_cmd=cfg.tesseract_cmd,
        )
    except FileTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE
            if hasattr(status, "HTTP_413_CONTENT_TOO_LARGE")
            else status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except (EmptyFileError, InvalidPDFError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except (EncryptedPDFError, CorruptedPDFError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    if is_duplicate:
        response.status_code = status.HTTP_200_OK

    return DocumentUploadResponse(
        **record.model_dump(),
        duplicate=is_duplicate,
        ocr_warning=ocr_warning,
    )


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    storage: DocumentStorage = Depends(get_storage),
) -> list[DocumentSummary]:
    """List all uploaded documents."""
    return storage.list_documents()


@router.get("/{document_id}", response_model=DocumentRecord)
def get_document(
    document_id: UUID,
    storage: DocumentStorage = Depends(get_storage),
) -> DocumentRecord:
    """Retrieve a single document and its extracted pages by UUID."""
    try:
        record = storage.get_document(document_id)
    except OwnershipError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return record


@router.delete("/{document_id}")
def delete_document(
    document_id: UUID,
    storage: DocumentStorage = Depends(get_storage),
) -> dict[str, object]:
    """Delete a stored document, its extracted JSON, chunks, and vectors by UUID."""
    try:
        deleted = storage.delete_document(document_id)
    except OwnershipError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {document_id} not found.",
        )
    return {"deleted": True, "document_id": str(document_id)}
