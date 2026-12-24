from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Iterator
from uuid import UUID, uuid4

from filelock import FileLock

from app.models.document import (
    DocumentRecord,
    DocumentStatus,
    DocumentSummary,
    PageContent,
)


class OwnershipError(PermissionError):
    """Raised when a user attempts to access or modify a document they do not own."""


def compute_sha256(data: bytes) -> str:
    """Compute hex SHA-256 digest for raw file bytes."""
    return hashlib.sha256(data).hexdigest()


def _sanitize_display_filename(filename: str | None) -> str:
    """Return a safe display-only basename (never used as a storage path)."""
    if not filename:
        return "document.pdf"
    name = Path(filename).name.strip()
    return name or "document.pdf"


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_", suffix=target.suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(target: Path, content: str) -> None:
    _atomic_write_bytes(target, content.encode("utf-8"))


class DocumentStorage:
    """Filesystem-backed storage for uploaded PDFs and extracted JSON records."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.uploads_dir = self.data_dir / "uploads"
        self.extracted_dir = self.data_dir / "extracted"
        self.chunks_dir = self.data_dir / "chunks"
        self.keyword_dir = self.data_dir / "keyword"
        self.index_path = self.data_dir / "index.json"
        self._lock_path = self.data_dir / "index.json.lock"
        self._thread_lock = threading.Lock()
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _index_lock(self) -> Iterator[None]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            lock = FileLock(str(self._lock_path), timeout=30)
            with lock:
                yield

    def _read_index_unlocked(self) -> dict[str, dict]:
        if not self.index_path.exists():
            return {}
        raw = self.index_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_index_unlocked(self, index: dict[str, dict]) -> None:
        _atomic_write_text(self.index_path, json.dumps(index, indent=2))

    def _pdf_path(self, document_id: UUID) -> Path:
        return self.uploads_dir / f"{document_id}.pdf"

    def _json_path(self, document_id: UUID) -> Path:
        return self.extracted_dir / f"{document_id}.json"

    def chunks_path(self, document_id: UUID) -> Path:
        return self.chunks_dir / f"{document_id}.json"

    def keyword_path(self, document_id: UUID) -> Path:
        return self.keyword_dir / f"{document_id}.json"

    @staticmethod
    def _assert_owner(record_owner: str, owner_id: str | None) -> None:
        if owner_id is not None and record_owner != owner_id:
            raise OwnershipError("You do not have permission to access this document.")

    def find_by_sha256(self, sha256: str, owner_id: str | None = None) -> DocumentRecord | None:
        """Return an existing DocumentRecord matching sha256 (and owner_id if scoped), if present."""
        with self._index_lock():
            index = self._read_index_unlocked()
            entry = index.get(sha256)
            if not entry:
                return None
            doc_id = UUID(entry["document_id"])
            entry_owner = entry.get("owner_id", "default")
            if owner_id is not None and entry_owner != owner_id:
                return None
        return self.get_document(doc_id, owner_id=owner_id)

    def save_document(
        self,
        filename: str | None,
        pdf_bytes: bytes,
        pages: list[PageContent],
        sha256: str | None = None,
        owner_id: str = "default",
        needs_rechunk: bool = False,
    ) -> tuple[DocumentRecord, bool]:
        """Persist PDF and extracted JSON atomically."""
        digest = sha256 or compute_sha256(pdf_bytes)
        display_name = _sanitize_display_filename(filename)

        with self._index_lock():
            index = self._read_index_unlocked()
            existing_entry = index.get(digest)
            if existing_entry and existing_entry.get("owner_id", "default") == owner_id:
                existing_id = UUID(existing_entry["document_id"])
                existing_path = self._json_path(existing_id)
                if existing_path.exists():
                    existing_record = DocumentRecord.model_validate_json(
                        existing_path.read_text(encoding="utf-8")
                    )
                    return existing_record, True

            doc_id = uuid4()
            record = DocumentRecord(
                document_id=doc_id,
                filename=display_name,
                sha256=digest,
                uploaded_at=datetime.now(timezone.utc),
                page_count=len(pages),
                status=DocumentStatus.EXTRACTED,
                owner_id=owner_id,
                needs_rechunk=needs_rechunk,
                pages=pages,
            )

            _atomic_write_bytes(self._pdf_path(doc_id), pdf_bytes)
            _atomic_write_text(self._json_path(doc_id), record.model_dump_json(indent=2))

            index[digest] = {
                "document_id": str(doc_id),
                "filename": display_name,
                "uploaded_at": record.uploaded_at.isoformat(),
                "page_count": record.page_count,
                "status": record.status.value,
                "owner_id": owner_id,
                "needs_rechunk": needs_rechunk,
            }
            self._write_index_unlocked(index)
            return record, False

    def get_document(self, document_id: UUID, owner_id: str | None = None) -> DocumentRecord | None:
        """Load a DocumentRecord by UUID, or None if not found. Enforces owner_id if provided."""
        json_path = self._json_path(document_id)
        if not json_path.exists():
            return None
        record = DocumentRecord.model_validate_json(json_path.read_text(encoding="utf-8"))
        self._assert_owner(record.owner_id, owner_id)
        return record

    def get_pdf_bytes(self, document_id: UUID, owner_id: str | None = None) -> bytes | None:
        """Load raw PDF bytes for document_id, enforcing ownership if owner_id is provided."""
        record = self.get_document(document_id, owner_id=owner_id)
        if record is None:
            return None
        pdf_path = self._pdf_path(document_id)
        if not pdf_path.exists():
            return None
        return pdf_path.read_bytes()

    def update_document_pages(
        self,
        document_id: UUID,
        pages: list[PageContent],
        needs_rechunk: bool,
        owner_id: str | None = None,
    ) -> DocumentRecord | None:
        """Atomically update extracted pages and needs_rechunk flag on an existing document."""
        with self._index_lock():
            json_path = self._json_path(document_id)
            if not json_path.exists():
                return None
            record = DocumentRecord.model_validate_json(json_path.read_text(encoding="utf-8"))
            self._assert_owner(record.owner_id, owner_id)

            updated = record.model_copy(
                update={
                    "pages": pages,
                    "page_count": len(pages),
                    "needs_rechunk": needs_rechunk,
                }
            )
            _atomic_write_text(json_path, updated.model_dump_json(indent=2))

            index = self._read_index_unlocked()
            if updated.sha256 in index:
                index[updated.sha256]["needs_rechunk"] = needs_rechunk
                index[updated.sha256]["page_count"] = updated.page_count
                self._write_index_unlocked(index)
            return updated

    def set_needs_rechunk(
        self,
        document_id: UUID,
        needs_rechunk: bool,
        owner_id: str | None = None,
    ) -> None:
        """Update the needs_rechunk flag for a document."""
        with self._index_lock():
            json_path = self._json_path(document_id)
            if not json_path.exists():
                return
            record = DocumentRecord.model_validate_json(json_path.read_text(encoding="utf-8"))
            self._assert_owner(record.owner_id, owner_id)
            if record.needs_rechunk == needs_rechunk:
                return
            updated = record.model_copy(update={"needs_rechunk": needs_rechunk})
            _atomic_write_text(json_path, updated.model_dump_json(indent=2))
            index = self._read_index_unlocked()
            if updated.sha256 in index:
                index[updated.sha256]["needs_rechunk"] = needs_rechunk
                self._write_index_unlocked(index)

    def list_documents(self, owner_id: str | None = None) -> list[DocumentSummary]:
        """Return lightweight summaries for stored documents, newest first."""
        with self._index_lock():
            index = self._read_index_unlocked()
            summaries = []
            for sha256, entry in index.items():
                entry_owner = entry.get("owner_id", "default")
                if owner_id is not None and entry_owner != owner_id:
                    continue
                summaries.append(
                    DocumentSummary(
                        document_id=UUID(entry["document_id"]),
                        filename=entry["filename"],
                        sha256=sha256,
                        uploaded_at=datetime.fromisoformat(entry["uploaded_at"]),
                        page_count=entry["page_count"],
                        status=DocumentStatus(entry["status"]),
                        owner_id=entry_owner,
                        needs_rechunk=bool(entry.get("needs_rechunk", False)),
                    )
                )
        summaries.sort(key=lambda s: s.uploaded_at, reverse=True)
        return summaries

    def delete_document(self, document_id: UUID, owner_id: str | None = None) -> bool:
        """Delete a document's PDF, JSON, chunks, keyword entry, and vectors. Returns False if missing."""
        with self._index_lock():
            index = self._read_index_unlocked()
            target_sha = next(
                (sha for sha, entry in index.items() if entry.get("document_id") == str(document_id)),
                None,
            )
            json_path = self._json_path(document_id)
            pdf_path = self._pdf_path(document_id)

            if target_sha is None and not json_path.exists() and not pdf_path.exists():
                return False

            if json_path.exists():
                record = DocumentRecord.model_validate_json(json_path.read_text(encoding="utf-8"))
                self._assert_owner(record.owner_id, owner_id)
            elif target_sha is not None:
                self._assert_owner(index[target_sha].get("owner_id", "default"), owner_id)

            if (self.data_dir / "chroma").exists():
                from app.services.vector_store import ChromaVectorStore

                ChromaVectorStore(self.data_dir).delete_document_vectors(document_id)

            if target_sha is not None:
                del index[target_sha]
                self._write_index_unlocked(index)

            json_path.unlink(missing_ok=True)
            pdf_path.unlink(missing_ok=True)
            self.chunks_path(document_id).unlink(missing_ok=True)
            self.keyword_path(document_id).unlink(missing_ok=True)
            return True
