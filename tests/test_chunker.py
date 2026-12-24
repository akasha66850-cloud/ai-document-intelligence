from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest

from app.config import Settings
from app.models.document import DocumentRecord, PageContent
from app.services.chunker import (
    EmptyDocumentError,
    InvalidChunkSettingsError,
    chunk_and_save_document,
    chunk_document,
    count_tokens,
    load_chunks,
)
from app.services.ingestion import FileTooLargeError, ingest_pdf_bytes
from app.services.pdf_extractor import InvalidPDFError
from app.services.storage import DocumentStorage
from tests.conftest import make_normal_pdf


def _make_doc(pages: list[tuple[int, str, bool]]) -> DocumentRecord:
    return DocumentRecord(
        document_id=uuid4(),
        filename="sample.pdf",
        sha256="a" * 64,
        uploaded_at=datetime.now(timezone.utc),
        page_count=len(pages),
        pages=[
            PageContent(
                page_number=num,
                text=txt,
                char_count=len(txt),
                needs_ocr=needs_ocr,
            )
            for num, txt, needs_ocr in pages
        ],
    )


def test_chunk_size_limit_and_overlap_present() -> None:
    sentences = [
        f"Sentence number {i} explains how retrieval augmented generation chunks text cleanly."
        for i in range(1, 35)
    ]
    doc = _make_doc([(1, " ".join(sentences), False)])
    result = chunk_document(doc, chunk_size=60, chunk_overlap=15)

    assert len(result.chunks) >= 3
    for i, chunk in enumerate(result.chunks):
        assert chunk.chunk_index == i
        assert chunk.token_count == count_tokens(chunk.text)
        assert 1 <= chunk.token_count <= 60

    # Consecutive chunks should share overlapping text and advance forward
    for prev, curr in zip(result.chunks, result.chunks[1:]):
        assert prev.text != curr.text
        prev_words = set(prev.text.split())
        curr_words = set(curr.text.split())
        assert len(prev_words & curr_words) > 0


def test_multipage_span_and_needs_ocr_warnings() -> None:
    p1 = " ".join([f"Page one sentence {i}." for i in range(1, 15)])
    p2 = ""  # Empty page should be skipped
    p3 = "Short OCR hint."  # Low-text page marked needs_ocr=True, still included
    p4 = " ".join([f"Page four sentence {i}." for i in range(1, 15)])

    doc = _make_doc([
        (1, p1, False),
        (2, p2, True),
        (3, p3, True),
        (4, p4, False),
    ])
    result = chunk_document(doc, chunk_size=50, chunk_overlap=10)

    assert result.needs_ocr_pages == [2, 3]
    all_text = "\n".join(c.text for c in result.chunks)
    assert "Short OCR hint." in all_text
    assert any(c.page_start < c.page_end for c in result.chunks)
    assert result.chunks[0].page_start == 1
    assert result.chunks[-1].page_end == 4


def test_oversized_paragraph_split_on_sentences_and_words() -> None:
    long_para = " ".join([f"Paragraph sentence {i} has several words." for i in range(1, 40)])
    doc = _make_doc([(1, long_para, False)])
    result = chunk_document(doc, chunk_size=40, chunk_overlap=10)

    assert len(result.chunks) > 1
    assert all(c.token_count <= 40 for c in result.chunks)


def test_unicode_safe_token_slice_fallback_tamil_and_emoji() -> None:
    # Unbroken token with Tamil characters and emoji exceeding chunk_size=15
    tamil_and_emoji = ("தமிழ்🚀" * 12) + ("📄வணக்கம்" * 8)
    doc = _make_doc([(1, tamil_and_emoji, False)])
    result = chunk_document(doc, chunk_size=15, chunk_overlap=3)

    assert len(result.chunks) > 1
    for chunk in result.chunks:
        assert chunk.token_count <= 15
        assert "\ufffd" not in chunk.text
        chunk.text.encode("utf-8")  # Valid UTF-8 with no split surrogates/codepoints

    reconstructed_check = "".join(c.text for c in result.chunks)
    assert "தமிழ்" in reconstructed_check
    assert "🚀" in reconstructed_check
    assert "📄" in reconstructed_check


def test_empty_document_raises_error() -> None:
    doc = _make_doc([(1, "", True), (2, "   \n\n  ", True)])
    with pytest.raises(EmptyDocumentError):
        chunk_document(doc)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-10, 0),
        (50, -1),
        (50, 50),
        (50, 75),
    ],
)
def test_invalid_chunk_settings_rejected(chunk_size: int, chunk_overlap: int) -> None:
    doc = _make_doc([(1, "Valid text for testing invalid chunk settings.", False)])
    with pytest.raises(InvalidChunkSettingsError):
        chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_rechunking_replaces_file_and_failure_preserves_previous(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    doc = _make_doc([(1, " ".join([f"Sentence {i}." for i in range(1, 30)]), False)])

    first = chunk_and_save_document(doc, data_dir, chunk_size=40, chunk_overlap=10)
    chunks_file = data_dir / "chunks" / f"{doc.document_id}.json"
    assert chunks_file.exists()
    first_count = len(first.chunks)

    # Failed re-chunking must keep previous chunks file unchanged
    before_bytes = chunks_file.read_bytes()
    with pytest.raises(InvalidChunkSettingsError):
        chunk_and_save_document(doc, data_dir, chunk_size=20, chunk_overlap=25)
    assert chunks_file.read_bytes() == before_bytes

    # Valid re-chunking replaces the file
    second = chunk_and_save_document(doc, data_dir, chunk_size=100, chunk_overlap=10)
    assert len(second.chunks) < first_count
    loaded = load_chunks(doc.document_id, data_dir)
    assert loaded is not None
    assert loaded.settings.chunk_size == 100


def test_deleting_document_also_deletes_chunks(client: TestClient, test_settings: Settings) -> None:
    pdf_bytes = make_normal_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    doc_id = resp.json()["document_id"]

    storage = DocumentStorage(test_settings.data_dir)
    full_doc = storage.get_document(uuid4() if False else resp.json()["document_id"])
    # Convert string UUID
    from uuid import UUID

    doc_uuid = UUID(doc_id)
    full_doc = storage.get_document(doc_uuid)
    assert full_doc is not None

    chunk_and_save_document(full_doc, test_settings.data_dir, chunk_size=50, chunk_overlap=10)
    chunks_file = test_settings.data_dir / "chunks" / f"{doc_id}.json"
    assert chunks_file.exists()

    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200
    assert not chunks_file.exists()


def test_shared_ingestion_service_validation_and_dedup(tmp_path: Path) -> None:
    storage = DocumentStorage(tmp_path / "data")
    pdf_bytes = make_normal_pdf()

    with pytest.raises(InvalidPDFError):
        ingest_pdf_bytes("notes.txt", pdf_bytes, storage, max_upload_size_bytes=1024 * 1024)

    with pytest.raises(FileTooLargeError):
        ingest_pdf_bytes("big.pdf", pdf_bytes, storage, max_upload_size_bytes=10)

    rec1, dup1 = ingest_pdf_bytes("a.pdf", pdf_bytes, storage, max_upload_size_bytes=1024 * 1024)
    rec2, dup2 = ingest_pdf_bytes("b.pdf", pdf_bytes, storage, max_upload_size_bytes=1024 * 1024)
    assert dup1 is False
    assert dup2 is True
    assert rec1.document_id == rec2.document_id
