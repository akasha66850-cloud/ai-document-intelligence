from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import UUID

import chromadb

from app.models.chunk import DocumentChunksRecord
from app.services.embedder import Embedder


class VectorStoreError(Exception):
    """Base exception for Chroma vector store operations."""


class ModelMismatchError(VectorStoreError):
    """Raised when the configured embedding model differs from the indexed model."""

    def __init__(self, stored_model: str, requested_model: str) -> None:
        self.stored_model = stored_model
        self.requested_model = requested_model
        super().__init__(
            f"Embedding model mismatch: index was built with '{stored_model}', "
            f"but current model is '{requested_model}'. Reset and rebuild the index to switch models."
        )


@dataclass(frozen=True)
class SearchResult:
    chunk_id: UUID
    document_id: UUID
    filename: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str
    score: float


class ChromaVectorStore:
    """ChromaDB-backed persistent vector store using cosine distance."""

    def __init__(
        self,
        data_dir: Path,
        collection_name: str = "rag_chunks",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.chroma_dir = self.data_dir / "chroma"
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def get_recorded_model(self) -> str | None:
        meta = self._collection.metadata or {}
        return meta.get("embedding_model")

    def check_model_compatibility(self, model_name: str) -> None:
        """Refuse to mix vectors from different embedding models."""
        recorded = self.get_recorded_model()
        if self._collection.count() > 0 and recorded and recorded != model_name:
            raise ModelMismatchError(stored_model=recorded, requested_model=model_name)

    def reset_index(self) -> None:
        """Delete and recreate the Chroma collection."""
        try:
            self._client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def is_document_indexed(
        self,
        document_id: UUID,
        expected_chunk_ids: list[UUID],
    ) -> bool:
        """Return True only when every expected chunk_id is present in Chroma for this document."""
        if not expected_chunk_ids:
            return False
        res = self._collection.get(
            where={"document_id": str(document_id)},
            include=[],
        )
        stored_ids = set(res.get("ids") or [])
        expected_ids = {str(cid) for cid in expected_chunk_ids}
        return stored_ids == expected_ids

    def delete_document_vectors(self, document_id: UUID) -> None:
        """Remove all vectors belonging to document_id and verify none remain."""
        doc_str = str(document_id)
        try:
            self._collection.delete(where={"document_id": doc_str})
            remaining = self._collection.get(where={"document_id": doc_str}, include=[])
            if remaining.get("ids"):
                raise VectorStoreError(
                    f"Failed to remove all vectors for document {document_id}."
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete vectors for document {document_id}: {exc}"
            ) from exc

    def index_document(
        self,
        filename: str,
        chunks_record: DocumentChunksRecord,
        embedder: Embedder,
        batch_size: int = 32,
        progress_cb: Callable[[float, str], None] | None = None,
    ) -> int:
        """Embed all chunks first, then replace old vectors for the document in batches."""
        self.check_model_compatibility(embedder.model_name)

        chunks = chunks_record.chunks
        if not chunks:
            raise VectorStoreError("Cannot index a document with zero chunks.")

        total = len(chunks)
        all_embeddings: list[list[float]] = []

        # Phase 1: Generate all embeddings before deleting old vectors
        for start in range(0, total, batch_size):
            batch = chunks[start : start + batch_size]
            batch_vecs = embedder.embed_texts(
                [c.text for c in batch],
                batch_size=batch_size,
            )
            all_embeddings.extend(batch_vecs)
            if progress_cb is not None:
                progress_cb(
                    0.5 * (len(all_embeddings) / total),
                    f"Embedded {len(all_embeddings)}/{total} chunks...",
                )

        # Phase 2: Remove old vectors for this document and insert new ones in batches
        self.delete_document_vectors(chunks_record.document_id)
        self._collection.modify(metadata={"embedding_model": embedder.model_name})

        inserted = 0
        for start in range(0, total, batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vecs = all_embeddings[start : start + batch_size]
            self._collection.upsert(
                ids=[str(c.chunk_id) for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                embeddings=batch_vecs,
                metadatas=[
                    {
                        "document_id": str(c.document_id),
                        "filename": filename,
                        "chunk_index": c.chunk_index,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                    }
                    for c in batch_chunks
                ],
            )
            inserted += len(batch_chunks)
            if progress_cb is not None:
                progress_cb(
                    0.5 + 0.5 * (inserted / total),
                    f"Stored {inserted}/{total} vectors...",
                )

        return inserted

    def search(
        self,
        query: str,
        embedder: Embedder,
        top_k: int = 5,
        document_id: UUID | None = None,
    ) -> list[SearchResult]:
        """Search indexed chunks by cosine similarity with optional document filter."""
        if not query or not query.strip():
            raise ValueError("Search query must not be empty.")

        self.check_model_compatibility(embedder.model_name)

        total_count = self._collection.count()
        if total_count == 0:
            return []

        where = {"document_id": str(document_id)} if document_id is not None else None
        if document_id is not None:
            doc_existing = self._collection.get(where=where, include=[])
            available = len(doc_existing.get("ids") or [])
            if available == 0:
                return []
            n_results = min(top_k, available)
        else:
            n_results = min(top_k, total_count)

        query_vec = embedder.embed_query(query)
        raw = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            results.append(
                SearchResult(
                    chunk_id=UUID(cid),
                    document_id=UUID(meta["document_id"]),
                    filename=str(meta["filename"]),
                    chunk_index=int(meta["chunk_index"]),
                    page_start=int(meta["page_start"]),
                    page_end=int(meta["page_end"]),
                    text=text,
                    score=1.0 - float(dist),
                )
            )
        return results
