from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, Field


class DocumentStatus(str, Enum):
    EXTRACTED = "extracted"


class ExtractionMethod(str, Enum):
    TEXT = "text"
    OCR = "ocr"


class PageContent(BaseModel):
    """Extracted text and metadata for a single PDF page."""

    page_number: int = Field(..., ge=1, description="1-based page number")
    text: str = Field(..., description="Cleaned extracted text for this page")
    char_count: int = Field(..., ge=0, description="Character count of cleaned text")
    needs_ocr: bool = Field(
        ..., description="True when the page has little or no extractable text"
    )
    extraction_method: ExtractionMethod = ExtractionMethod.TEXT
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    low_ocr_confidence: bool = False
    ocr_error: str | None = None


class DocumentRecord(BaseModel):
    """Persisted document representation consumed by downstream RAG modules."""

    document_id: UUID
    filename: str
    sha256: str
    uploaded_at: datetime
    page_count: int = Field(..., ge=1)
    status: DocumentStatus = DocumentStatus.EXTRACTED
    owner_id: str = "default"
    needs_rechunk: bool = False
    pages: list[PageContent]


class DocumentSummary(BaseModel):
    """Lightweight metadata returned when listing documents."""

    document_id: UUID
    filename: str
    sha256: str
    uploaded_at: datetime
    page_count: int = Field(..., ge=1)
    status: DocumentStatus
    owner_id: str = "default"
    needs_rechunk: bool = False


class DocumentUploadResponse(DocumentRecord):
    """Response returned by POST /documents."""

    duplicate: bool = False
    ocr_warning: str | None = None
