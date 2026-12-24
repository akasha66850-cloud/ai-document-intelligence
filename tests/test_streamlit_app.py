from pathlib import Path

from pytest import MonkeyPatch
from streamlit.testing.v1 import AppTest

from app.config import settings
from app.services.ingestion import ingest_pdf_bytes
from app.services.storage import DocumentStorage
from tests.conftest import make_normal_pdf


def test_streamlit_app_loads_and_delete_persists_across_rerun(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    test_data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", test_data_dir)

    storage = DocumentStorage(test_data_dir)
    record, _ = ingest_pdf_bytes(
        filename="report.pdf",
        pdf_bytes=make_normal_pdf(),
        storage=storage,
        max_upload_size_bytes=settings.max_upload_size_bytes,
        ocr_min_char_threshold=settings.ocr_min_char_threshold,
    )

    at = AppTest.from_file("streamlit_app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert any("report.pdf" in t.value for t in at.text)

    # Click the Delete button for the uploaded document
    del_btn = next(b for b in at.button if b.key == f"delete_{record.document_id}")
    del_btn.click().run()
    assert not at.exception
    assert storage.list_documents() == []
    assert not any("report.pdf" in t.value for t in at.text)

    # Simulate another rerun and ensure the deleted document does not reappear
    at.run()
    assert not at.exception
    assert storage.list_documents() == []
    assert not any("report.pdf" in t.value for t in at.text)
