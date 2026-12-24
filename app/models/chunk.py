from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field, model_validator


class ChunkSettings(BaseModel):
    """Configuration for recursive token-aware text chunking."""

    chunk_size: int = Field(default=500, gt=0, description="Maximum tokens per chunk")
    chunk_overlap: int = Field(
        default=75, ge=0, description="Target maximum overlap tokens between consecutive chunks"
    )
    encoding_name: str = Field(default="cl100k_base", description="tiktoken encoding name")

    @model_validator(mode="after")
    def validate_overlap_lt_size(self) -> "ChunkSettings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        return self


class DocumentChunk(BaseModel):
    """A single chunk of document text with page citation span."""

    chunk_id: UUID
    document_id: UUID
    chunk_index: int = Field(..., ge=0)
    text: str
    token_count: int = Field(..., ge=1)
    page_start: int = Field(..., ge=1)
    page_end: int = Field(..., ge=1)


class DocumentChunksRecord(BaseModel):
    """Persisted chunking output for a document."""

    document_id: UUID
    created_at: datetime
    settings: ChunkSettings
    needs_ocr_pages: list[int] = Field(default_factory=list)
    chunks: list[DocumentChunk]
