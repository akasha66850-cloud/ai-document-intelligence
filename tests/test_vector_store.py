import math
from pathlib import Path
from uuid import uuid4

import pytest

from app.models.chunk import ChunkSettings, DocumentChunk, DocumentChunksRecord
from app.services.chunker import chunk_and_save_document
from app.services.embedder import OutOfMemoryError
from app.services.ingestion import ingest_pdf_bytes
from app.services.pipeline import rechunk_and_invalidate_vectors
from app.services.storage import DocumentStorage
from app.services.vector_store import ChromaVectorStore, ModelMismatchError
from tests.conftest import make_multipage_pdf, make_normal_pdf


class FakeEmbedder:
    """Deterministic local-keyword normalized embedder for fast offline tests."""

    def __init__(self, model_name: str = "fake/bge-m3", fail_after: int | None = None) -> None:
        self.model_name = model_name
        self.device = "cpu"
        self.fail_after = fail_after
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        t = text.lower()
        # 4-dimensional semantic toy basis: [rag, python, finance, general]
        raw = [
            1.0 if ("rag" in t or "retrieval" in t or "pipeline" in t) else 0.05,
            1.0 if ("python" in t or "fastapi" in t or "streamlit" in t) else 0.05,
            1.0 if ("invoice" in t or "revenue" in t or "budget" in t) else 0.05,
            0.2,
        ]
        norm = math.sqrt(sum(x * x for x in raw))
        return [x / norm for x in raw]

    def embed_texts(self, texts: list[str], batch_size: int | None = None) -> list[list[float]]:
        self.calls += 1
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise OutOfMemoryError("Simulated OOM during embedding batch.")
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_index_search_and_document_filter(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc1, _ = ingest_pdf_bytes("rag_guide.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    doc2, _ = ingest_pdf_bytes("multi_doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)

    c1 = chunk_and_save_document(doc1, data_dir, chunk_size=40, chunk_overlap=10)
    c2 = chunk_and_save_document(doc2, data_dir, chunk_size=40, chunk_overlap=10)

    progress_events: list[float] = []
    store.index_document(
        doc1.filename,
        c1,
        embedder,
        batch_size=1,
        progress_cb=lambda frac, _: progress_events.append(frac),
    )
    store.index_document(doc2.filename, c2, embedder, batch_size=2)

    assert len(progress_events) >= 2
    assert progress_events[-1] == pytest.approx(1.0)
    assert store.is_document_indexed(doc1.document_id, [c.chunk_id for c in c1.chunks])
    assert store.is_document_indexed(doc2.document_id, [c.chunk_id for c in c2.chunks])

    # Unfiltered search
    hits = store.search("RAG pipelines", embedder, top_k=5)
    assert len(hits) > 0
    assert hits[0].score > 0.5
    assert hits[0].filename in {"rag_guide.pdf", "multi_doc.pdf"}
    assert hits[0].page_start >= 1

    # Filtered search
    filtered = store.search("RAG pipelines", embedder, top_k=5, document_id=doc2.document_id)
    assert len(filtered) > 0
    assert all(h.document_id == doc2.document_id for h in filtered)
    assert all(h.filename == "multi_doc.pdf" for h in filtered)


def test_reindex_replaces_stale_vectors(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks_v1 = chunk_and_save_document(doc, data_dir, chunk_size=20, chunk_overlap=5)
    store.index_document(doc.filename, chunks_v1, embedder, batch_size=2)
    count_v1 = store.count()
    assert count_v1 == len(chunks_v1.chunks)

    # Re-chunk and re-index with larger chunk_size -> fewer chunks
    chunks_v2 = chunk_and_save_document(doc, data_dir, chunk_size=200, chunk_overlap=20)
    store.index_document(doc.filename, chunks_v2, embedder, batch_size=2)

    assert store.count() == len(chunks_v2.chunks)
    assert store.count() < count_v1
    assert store.is_document_indexed(doc.document_id, [c.chunk_id for c in chunks_v2.chunks])


def test_failed_reindexing_preserves_old_vectors(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    good_embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=30, chunk_overlap=5)
    store.index_document(doc.filename, chunks, good_embedder, batch_size=2)
    original_count = store.count()

    # Failing embedder on batch 1 during re-index must NOT delete existing vectors
    failing_embedder = FakeEmbedder(fail_after=1)
    with pytest.raises(OutOfMemoryError):
        store.index_document(doc.filename, chunks, failing_embedder, batch_size=1)

    assert store.count() == original_count
    assert store.is_document_indexed(doc.document_id, [c.chunk_id for c in chunks.chunks])


def test_partial_indexing_detected_as_not_indexed_and_retryable(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=25, chunk_overlap=5)
    assert len(chunks.chunks) >= 2

    store.index_document(doc.filename, chunks, embedder, batch_size=2)
    # Simulate partial write by deleting one chunk vector from Chroma
    store._collection.delete(ids=[str(chunks.chunks[0].chunk_id)])

    assert not store.is_document_indexed(doc.document_id, [c.chunk_id for c in chunks.chunks])

    # Retry indexing restores full indexed status
    store.index_document(doc.filename, chunks, embedder, batch_size=2)
    assert store.is_document_indexed(doc.document_id, [c.chunk_id for c in chunks.chunks])


def test_rechunking_removes_vectors_and_marks_not_indexed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks_v1 = chunk_and_save_document(doc, data_dir, chunk_size=40, chunk_overlap=10)
    store.index_document(doc.filename, chunks_v1, embedder)
    assert store.count() == len(chunks_v1.chunks)

    chunks_v2 = rechunk_and_invalidate_vectors(
        doc, data_dir, chunk_size=80, chunk_overlap=10, vector_store=store
    )
    assert store.count() == 0
    assert not store.is_document_indexed(doc.document_id, [c.chunk_id for c in chunks_v2.chunks])


def test_deleting_document_deletes_vectors(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=40, chunk_overlap=10)
    store.index_document(doc.filename, chunks, embedder)
    assert store.count() > 0

    assert storage.delete_document(doc.document_id) is True
    # Re-open store to verify persisted deletion
    reopened = ChromaVectorStore(data_dir)
    assert reopened.count() == 0


def test_model_mismatch_rejected_and_reset_allows_rebuild(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)

    doc, _ = ingest_pdf_bytes("doc.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=40, chunk_overlap=10)

    store.index_document(doc.filename, chunks, FakeEmbedder(model_name="BAAI/bge-m3"))

    other_embedder = FakeEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    with pytest.raises(ModelMismatchError) as exc_info:
        store.index_document(doc.filename, chunks, other_embedder)
    assert "BAAI/bge-m3" in str(exc_info.value)

    with pytest.raises(ModelMismatchError):
        store.search("test query", other_embedder)

    # Reset and rebuild with new model
    store.reset_index()
    assert store.count() == 0
    store.index_document(doc.filename, chunks, other_embedder)
    assert store.count() == len(chunks.chunks)


def test_empty_index_and_empty_query_handling(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    assert store.search("anything", embedder) == []
    with pytest.raises(ValueError):
        store.search("   ", embedder)
