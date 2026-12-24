import io
from pathlib import Path
from unittest.mock import MagicMock

import fitz
from PIL import Image, ImageDraw
import pytest
from pytest import MonkeyPatch

from app.models.document import ExtractionMethod
from app.services.chunker import chunk_and_save_document, load_chunks
from app.services.ingestion import ingest_pdf_with_ocr
from app.services.ocr import (
    MissingLanguagePackError,
    OCRUsageTracker,
    ocr_pdf_pages,
)
from app.services.pipeline import rechunk_and_invalidate_vectors, run_ocr_on_existing_document
from app.services.storage import DocumentStorage, OwnershipError
from app.services.vector_store import ChromaVectorStore
from tests.test_vector_store import FakeEmbedder


def make_image_pdf_page_bytes(text_hint: str = "SCANNED") -> bytes:
    """Create a 1-page image-only PDF rendered from a Pillow image."""
    img = Image.new("RGB", (800, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 120), text_hint, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(fitz.Rect(50, 50, 550, 250), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def make_mixed_pdf_bytes() -> bytes:
    """Create a 2-page PDF: Page 1 has normal text, Page 2 is image-only."""
    img = Image.new("RGB", (800, 300), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 120), "Scanned page two text", fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 72),
        "Normal extractable text on page one that clearly exceeds the minimum character threshold.",
        fontsize=11,
    )
    p2 = doc.new_page()
    p2.insert_image(fitz.Rect(50, 50, 550, 250), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_mixed_pages_ocr_only_needs_ocr_and_flags_low_confidence(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.services.ocr.pytesseract.get_languages", lambda config="": ["eng", "tam", "osd"])
    monkeypatch.setattr("app.services.ocr.pytesseract.image_to_osd", lambda *a, **kw: {"rotate": 0})
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_data",
        lambda *a, **kw: {"text": ["Scanned", "receipt", "total"], "conf": ["42", "45", "48"]},
    )
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_string",
        lambda *a, **kw: "Scanned receipt total is forty two dollars and fifty cents.",
    )

    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    progress_calls: list[tuple[int, int, int]] = []

    record, dup, warning = ingest_pdf_with_ocr(
        filename="mixed.pdf",
        pdf_bytes=make_mixed_pdf_bytes(),
        storage=storage,
        max_upload_size_bytes=10 * 1024 * 1024,
        ocr_min_char_threshold=50,
        owner_id="user_a",
        run_ocr=True,
        ocr_languages="eng+tam",
        ocr_low_confidence_threshold=60.0,
        progress_cb=lambda s, t, p: progress_calls.append((s, t, p)),
    )

    assert dup is False
    assert warning is None
    assert progress_calls == [(1, 1, 2)]  # Only page 2 was OCR'd

    p1, p2 = record.pages
    assert p1.extraction_method == ExtractionMethod.TEXT
    assert p1.ocr_confidence is None
    assert "Normal extractable text" in p1.text

    assert p2.extraction_method == ExtractionMethod.OCR
    assert p2.needs_ocr is False
    assert p2.ocr_confidence == pytest.approx(45.0)
    assert p2.low_ocr_confidence is True
    assert "Scanned receipt total" in p2.text


def test_missing_language_pack_raises(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.ocr.pytesseract.get_languages", lambda config="": ["eng", "osd"])

    from app.services.pdf_extractor import extract_pdf_pages

    pdf_bytes = make_image_pdf_page_bytes()
    pages = extract_pdf_pages(pdf_bytes, ocr_min_char_threshold=50)

    with pytest.raises(MissingLanguagePackError) as exc_info:
        ocr_pdf_pages(
            pdf_bytes=pdf_bytes,
            pages=pages,
            data_dir=tmp_path / "data",
            languages="eng+tam",
        )
    assert "tam" in str(exc_info.value)


def test_per_page_ocr_failure_does_not_fail_document_and_keeps_original_text(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.services.ocr.pytesseract.get_languages", lambda config="": ["eng", "osd"])
    monkeypatch.setattr("app.services.ocr.pytesseract.image_to_osd", lambda *a, **kw: {"rotate": 90})

    # 2-page image-only PDF: page 1 fails/times out, page 2 succeeds
    doc = fitz.open()
    for label in ("Page one", "Page two"):
        img = Image.new("RGB", (600, 200), color="white")
        ImageDraw.Draw(img).text((20, 80), label, fill="black")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        p = doc.new_page()
        p.insert_image(fitz.Rect(50, 50, 450, 200), stream=buf.getvalue())
    pdf_bytes = doc.tobytes()
    doc.close()

    from app.services.pdf_extractor import extract_pdf_pages

    pages = extract_pdf_pages(pdf_bytes, ocr_min_char_threshold=50)
    # Give page 1 a short existing text to verify it is never lost on OCR failure
    pages[0] = pages[0].model_copy(update={"text": "Existing hint.", "char_count": 14, "needs_ocr": True})

    call_count = {"n": 0}

    def fake_image_to_data(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("Tesseract process timeout")
        return {"text": ["Recovered", "page", "two"], "conf": ["90", "92", "91"]}

    monkeypatch.setattr("app.services.ocr.pytesseract.image_to_data", fake_image_to_data)
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_string",
        lambda *a, **kw: "Recovered page two text that is well above the fifty character threshold.",
    )

    res = ocr_pdf_pages(
        pdf_bytes=pdf_bytes,
        pages=pages,
        data_dir=tmp_path / "data",
        languages="eng",
    )

    assert res.ocr_attempted == 2
    assert res.ocr_succeeded == 1
    assert res.pages[0].text == "Existing hint."
    assert res.pages[0].needs_ocr is True
    assert res.pages[0].ocr_error is not None
    assert res.pages[1].extraction_method == ExtractionMethod.OCR
    assert res.pages[1].needs_ocr is False
    assert res.pages[1].ocr_confidence == pytest.approx(91.0)


def test_rerun_ocr_invalidates_chunks_vectors_and_marks_needs_rechunk(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    # Upload with run_ocr=False first, give page 1 a tiny hint so chunking can run
    pdf_bytes = make_mixed_pdf_bytes()
    record, _, _ = ingest_pdf_with_ocr(
        filename="scan.pdf",
        pdf_bytes=pdf_bytes,
        storage=storage,
        max_upload_size_bytes=10 * 1024 * 1024,
        owner_id="user_a",
        run_ocr=False,
    )
    chunks = chunk_and_save_document(record, data_dir, chunk_size=50, chunk_overlap=10)
    store.index_document(record.filename, chunks, embedder)
    assert store.count() > 0

    # Now run OCR on existing document
    monkeypatch.setattr("app.services.ocr.pytesseract.get_languages", lambda config="": ["eng", "osd"])
    monkeypatch.setattr("app.services.ocr.pytesseract.image_to_osd", lambda *a, **kw: {"rotate": 0})
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_data",
        lambda *a, **kw: {"text": ["OCR", "text"], "conf": ["88", "90"]},
    )
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_string",
        lambda *a, **kw: "Newly extracted OCR text from page two that triggers invalidation.",
    )

    updated_doc, ocr_res = run_ocr_on_existing_document(
        document_id=record.document_id,
        storage=storage,
        data_dir=data_dir,
        owner_id="user_a",
        vector_store=store,
        languages="eng",
    )

    assert ocr_res.text_changed is True
    assert updated_doc.needs_rechunk is True
    assert load_chunks(record.document_id, data_dir) is None
    assert store.count() == 0

    # Re-chunking clears needs_rechunk
    rechunk_and_invalidate_vectors(updated_doc, data_dir, vector_store=store, storage=storage)
    reloaded = storage.get_document(record.document_id, owner_id="user_a")
    assert reloaded is not None
    assert reloaded.needs_rechunk is False


def test_per_user_ocr_limit_persists_across_delete_and_keeps_upload(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.services.ocr.pytesseract.get_languages", lambda config="": ["eng", "osd"])
    monkeypatch.setattr("app.services.ocr.pytesseract.image_to_osd", lambda *a, **kw: {"rotate": 0})
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_data",
        lambda *a, **kw: {"text": ["Word"], "conf": ["85"]},
    )
    monkeypatch.setattr(
        "app.services.ocr.pytesseract.image_to_string",
        lambda *a, **kw: "Extracted enough OCR text for a single page to exceed fifty characters.",
    )

    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    tracker = OCRUsageTracker(data_dir)

    # First 1-page upload consumes 1 of 1 allowed OCR pages
    rec1, _, warn1 = ingest_pdf_with_ocr(
        filename="one.pdf",
        pdf_bytes=make_image_pdf_page_bytes("ONE"),
        storage=storage,
        max_upload_size_bytes=10 * 1024 * 1024,
        owner_id="alice",
        run_ocr=True,
        ocr_languages="eng",
        ocr_user_page_limit=1,
    )
    assert warn1 is None
    assert rec1.pages[0].needs_ocr is False
    assert tracker.get_used_pages("alice") == 1

    # Deleting the document must NOT reset Alice's OCR usage
    assert storage.delete_document(rec1.document_id, owner_id="alice") is True
    assert tracker.get_used_pages("alice") == 1

    # Second upload exceeds limit -> upload is STILL kept, page stays needs_ocr=True
    rec2, _, warn2 = ingest_pdf_with_ocr(
        filename="two.pdf",
        pdf_bytes=make_image_pdf_page_bytes("TWO"),
        storage=storage,
        max_upload_size_bytes=10 * 1024 * 1024,
        owner_id="alice",
        run_ocr=True,
        ocr_languages="eng",
        ocr_user_page_limit=1,
    )
    assert warn2 is not None and "limit" in warn2.lower()
    assert rec2.pages[0].needs_ocr is True


def test_document_ownership_enforced(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)

    rec, _, _ = ingest_pdf_with_ocr(
        filename="owned.pdf",
        pdf_bytes=make_mixed_pdf_bytes(),
        storage=storage,
        max_upload_size_bytes=10 * 1024 * 1024,
        owner_id="owner_1",
        run_ocr=False,
    )

    with pytest.raises(OwnershipError):
        storage.get_document(rec.document_id, owner_id="other_user")

    with pytest.raises(OwnershipError):
        storage.delete_document(rec.document_id, owner_id="other_user")

    with pytest.raises(OwnershipError):
        run_ocr_on_existing_document(
            document_id=rec.document_id,
            storage=storage,
            data_dir=data_dir,
            owner_id="other_user",
        )
