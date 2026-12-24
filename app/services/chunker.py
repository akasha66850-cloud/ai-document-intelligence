from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
from uuid import UUID, uuid4

from pydantic import ValidationError
import tiktoken

from app.models.chunk import ChunkSettings, DocumentChunk, DocumentChunksRecord
from app.models.document import DocumentRecord
from app.services.storage import _atomic_write_text

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingError(Exception):
    """Base exception for chunking failures."""


class InvalidChunkSettingsError(ChunkingError):
    """Raised when chunking parameters are invalid."""


class EmptyDocumentError(ChunkingError):
    """Raised when a document has no extractable text to chunk."""


@dataclass(frozen=True)
class _Segment:
    text: str
    page_number: int
    sep_before: str


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count BPE tokens for text using tiktoken."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text))


def _slice_word_unicode_safe(
    word: str,
    max_tokens: int,
    encoding_name: str,
) -> list[str]:
    """Split an oversized word on whole Unicode character boundaries without splitting codepoints."""
    pieces: list[str] = []
    pos = 0
    n = len(word)
    while pos < n:
        if count_tokens(word[pos : pos + 1], encoding_name) > max_tokens:
            raise InvalidChunkSettingsError(
                f"chunk_size ({max_tokens}) is too small to fit a single Unicode character."
            )
        lo = pos + 1
        hi = n
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if count_tokens(word[pos:mid], encoding_name) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pieces.append(word[pos:best])
        pos = best
    return pieces


def _split_oversized_unit(
    text: str,
    page_number: int,
    sep_before: str,
    chunk_size: int,
    encoding_name: str,
) -> list[_Segment]:
    """Recursively split text into segments (paragraphs -> sentences -> words -> Unicode chars)."""
    if count_tokens(text, encoding_name) <= chunk_size:
        return [_Segment(text=text, page_number=page_number, sep_before=sep_before)]

    # Split into words
    words = text.split()
    segments: list[_Segment] = []
    for idx, word in enumerate(words):
        word_sep = sep_before if idx == 0 else " "
        if count_tokens(word, encoding_name) <= chunk_size:
            segments.append(_Segment(text=word, page_number=page_number, sep_before=word_sep))
        else:
            char_pieces = _slice_word_unicode_safe(word, chunk_size, encoding_name)
            for p_idx, piece in enumerate(char_pieces):
                piece_sep = word_sep if p_idx == 0 else ""
                segments.append(
                    _Segment(text=piece, page_number=page_number, sep_before=piece_sep)
                )
    return segments


def _build_segments(
    document: DocumentRecord,
    chunk_size: int,
    encoding_name: str,
) -> list[_Segment]:
    """Convert non-empty document pages into ordered, size-bounded segments."""
    segments: list[_Segment] = []
    for page in document.pages:
        page_text = page.text.strip()
        if not page_text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n{2,}", page_text) if p.strip()]
        for p_idx, para in enumerate(paragraphs):
            para_sep = "\n\n" if segments or p_idx > 0 else ""
            if count_tokens(para, encoding_name) <= chunk_size:
                # Split into sentences so overlap can align on sentence boundaries
                sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
                for s_idx, sent in enumerate(sentences):
                    sent_sep = para_sep if s_idx == 0 else " "
                    segments.append(
                        _Segment(text=sent, page_number=page.page_number, sep_before=sent_sep)
                    )
            else:
                sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(para) if s.strip()]
                for s_idx, sent in enumerate(sentences):
                    sent_sep = para_sep if s_idx == 0 else " "
                    segments.extend(
                        _split_oversized_unit(
                            sent,
                            page_number=page.page_number,
                            sep_before=sent_sep,
                            chunk_size=chunk_size,
                            encoding_name=encoding_name,
                        )
                    )
    return segments


def _join_segments(segs: list[_Segment]) -> str:
    if not segs:
        return ""
    parts = [segs[0].text]
    for seg in segs[1:]:
        parts.append(seg.sep_before)
        parts.append(seg.text)
    return "".join(parts)


def chunk_document(
    document: DocumentRecord,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> DocumentChunksRecord:
    """Split a DocumentRecord into token-bounded overlapping chunks with page citations."""
    try:
        cfg = ChunkSettings(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
    except ValidationError as exc:
        raise InvalidChunkSettingsError(str(exc)) from exc

    needs_ocr_pages = [p.page_number for p in document.pages if p.needs_ocr]
    segments = _build_segments(document, cfg.chunk_size, cfg.encoding_name)
    if not segments:
        raise EmptyDocumentError("Document contains no extractable text to chunk.")

    chunks: list[DocumentChunk] = []
    start_idx = 0
    n = len(segments)

    while start_idx < n:
        end_idx = start_idx
        current = [segments[start_idx]]
        while end_idx + 1 < n:
            candidate = current + [segments[end_idx + 1]]
            if count_tokens(_join_segments(candidate), cfg.encoding_name) <= cfg.chunk_size:
                current = candidate
                end_idx += 1
            else:
                break

        chunk_text = _join_segments(current)
        tok_count = count_tokens(chunk_text, cfg.encoding_name)

        chunks.append(
            DocumentChunk(
                chunk_id=uuid4(),
                document_id=document.document_id,
                chunk_index=len(chunks),
                text=chunk_text,
                token_count=tok_count,
                page_start=current[0].page_number,
                page_end=current[-1].page_number,
            )
        )

        if end_idx == n - 1:
            break

        if cfg.chunk_overlap == 0:
            start_idx = end_idx + 1
            continue

        # Target maximum overlap, preferring segment boundaries and never emitting overlap-only chunks
        next_start = end_idx + 1
        for k in range(end_idx, start_idx, -1):
            overlap_segs = segments[k : end_idx + 1]
            overlap_tokens = count_tokens(_join_segments(overlap_segs), cfg.encoding_name)
            if overlap_tokens > cfg.chunk_overlap:
                break
            with_next_tokens = count_tokens(
                _join_segments(overlap_segs + [segments[end_idx + 1]]),
                cfg.encoding_name,
            )
            if with_next_tokens <= cfg.chunk_size:
                next_start = k
            else:
                break

        start_idx = next_start

    return DocumentChunksRecord(
        document_id=document.document_id,
        created_at=datetime.now(timezone.utc),
        settings=cfg,
        needs_ocr_pages=needs_ocr_pages,
        chunks=chunks,
    )


def save_chunks(record: DocumentChunksRecord, data_dir: Path) -> Path:
    """Persist DocumentChunksRecord atomically to data/chunks/{document_id}.json."""
    target = Path(data_dir) / "chunks" / f"{record.document_id}.json"
    _atomic_write_text(target, record.model_dump_json(indent=2))
    return target


def load_chunks(document_id: UUID, data_dir: Path) -> DocumentChunksRecord | None:
    """Load persisted chunks for a document, or None if not yet chunked."""
    target = Path(data_dir) / "chunks" / f"{document_id}.json"
    if not target.exists():
        return None
    return DocumentChunksRecord.model_validate_json(target.read_text(encoding="utf-8"))


def delete_chunks(document_id: UUID, data_dir: Path) -> bool:
    """Delete persisted chunks for a document if present."""
    target = Path(data_dir) / "chunks" / f"{document_id}.json"
    if not target.exists():
        return False
    target.unlink(missing_ok=True)
    return True


def chunk_and_save_document(
    document: DocumentRecord,
    data_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    encoding_name: str = "cl100k_base",
) -> DocumentChunksRecord:
    """Chunk a document and atomically replace data/chunks/{document_id}.json on success."""
    record = chunk_document(
        document,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        encoding_name=encoding_name,
    )
    save_chunks(record, data_dir)
    return record
