from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient

from app.config import Settings
from tests.conftest import (
    make_encrypted_pdf,
    make_image_only_pdf,
    make_multipage_pdf,
    make_normal_pdf,
    make_two_column_pdf,
)


def test_upload_normal_pdf_cleaning_and_storage(client: TestClient, test_settings: Settings) -> None:
    pdf_bytes = make_normal_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("../../malicious_name.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    data = resp.json()
    doc_id = data["document_id"]
    UUID(doc_id)

    assert data["filename"] == "malicious_name.pdf"
    assert data["page_count"] == 1
    assert data["status"] == "extracted"
    assert data["duplicate"] is False

    page = data["pages"][0]
    assert page["page_number"] == 1
    assert page["needs_ocr"] is False
    # Lowercase continuation rejoined: docu-\nmentation -> documentation
    assert "documentation" in page["text"]
    # Uppercase continuation NOT rejoined: pre-\nProcessing remains hyphenated across line
    assert "pre-\nProcessing" in page["text"]
    # Paragraph break preserved between blocks
    assert "\n\n" in page["text"]

    # Stored under generated UUID, never client filename
    assert (test_settings.data_dir / "uploads" / f"{doc_id}.pdf").exists()
    assert (test_settings.data_dir / "extracted" / f"{doc_id}.json").exists()
    assert not (test_settings.data_dir / "uploads" / "malicious_name.pdf").exists()


def test_upload_multipage_pdf(client: TestClient) -> None:
    pdf_bytes = make_multipage_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("multi.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["page_count"] == 3
    for i, page in enumerate(data["pages"], start=1):
        assert page["page_number"] == i
        assert f"Page {i} content" in page["text"]
        assert page["needs_ocr"] is False


def test_two_column_pdf_reading_order(client: TestClient) -> None:
    pdf_bytes = make_two_column_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("two_col.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    text = resp.json()["pages"][0]["text"]

    idx_left_top = text.index("LEFT_COL_TOP")
    idx_left_bottom = text.index("LEFT_COL_BOTTOM")
    idx_right_top = text.index("RIGHT_COL_TOP")
    idx_right_bottom = text.index("RIGHT_COL_BOTTOM")

    assert idx_left_top < idx_left_bottom < idx_right_top < idx_right_bottom


def test_image_only_page_marks_needs_ocr(client: TestClient) -> None:
    pdf_bytes = make_image_only_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("scanned.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    page = resp.json()["pages"][0]
    assert page["char_count"] == 0
    assert page["needs_ocr"] is True


def test_corrupted_pdf_returns_422(client: TestClient) -> None:
    corrupted = b"%PDF-1.4\n%%corrupted-garbage-not-a-valid-xref"
    resp = client.post(
        "/documents",
        files={"file": ("broken.pdf", corrupted, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "detail" in resp.json()


def test_encrypted_pdf_returns_422(client: TestClient) -> None:
    encrypted = make_encrypted_pdf()
    resp = client.post(
        "/documents",
        files={"file": ("locked.pdf", encrypted, "application/pdf")},
    )
    assert resp.status_code == 422
    assert "password-protected" in resp.json()["detail"].lower()


def test_non_pdf_extension_and_magic_bytes_rejected(client: TestClient) -> None:
    resp_ext = client.post(
        "/documents",
        files={"file": ("notes.txt", b"%PDF-1.4 fake", "text/plain")},
    )
    assert resp_ext.status_code == 400

    resp_magic = client.post(
        "/documents",
        files={"file": ("spoofed.pdf", b"NOT A PDF FILE", "application/pdf")},
    )
    assert resp_magic.status_code == 400
    assert "magic bytes" in resp_magic.json()["detail"].lower()


def test_empty_file_rejected(client: TestClient) -> None:
    resp = client.post(
        "/documents",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"].lower()


def test_oversized_file_rejected(client: TestClient, test_settings: Settings) -> None:
    oversized = b"%PDF-1.4\n" + (b"A" * (test_settings.max_upload_size_bytes + 1024))
    resp = client.post(
        "/documents",
        files={"file": ("huge.pdf", oversized, "application/pdf")},
    )
    assert resp.status_code == 413
    assert "exceeds maximum" in resp.json()["detail"].lower()


def test_duplicate_upload_returns_existing_record(client: TestClient) -> None:
    pdf_bytes = make_normal_pdf()
    first = client.post(
        "/documents",
        files={"file": ("first.pdf", pdf_bytes, "application/pdf")},
    )
    second = client.post(
        "/documents",
        files={"file": ("renamed.pdf", pdf_bytes, "application/pdf")},
    )
    assert first.status_code == 201
    assert second.status_code == 200
    assert first.json()["document_id"] == second.json()["document_id"]
    assert first.json()["sha256"] == second.json()["sha256"]
    assert second.json()["duplicate"] is True


def test_concurrent_duplicate_uploads_do_not_corrupt_index(client: TestClient) -> None:
    pdf_bytes = make_multipage_pdf()

    def do_upload() -> dict:
        r = client.post(
            "/documents",
            files={"file": ("concurrent.pdf", pdf_bytes, "application/pdf")},
        )
        assert r.status_code in (200, 201)
        return r.json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: do_upload(), range(4)))

    ids = {r["document_id"] for r in results}
    assert len(ids) == 1
    assert len(client.get("/documents").json()) == 1


def test_list_get_delete_and_uuid_validation(client: TestClient) -> None:
    pdf_bytes = make_normal_pdf()
    created = client.post(
        "/documents",
        files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
    ).json()
    doc_id = created["document_id"]

    listing = client.get("/documents")
    assert listing.status_code == 200
    assert len(listing.json()) == 1
    assert listing.json()[0]["document_id"] == doc_id

    fetched = client.get(f"/documents/{doc_id}")
    assert fetched.status_code == 200
    assert fetched.json()["document_id"] == doc_id

    # Invalid UUID is rejected with 422 before touching filesystem
    assert client.get("/documents/not-a-uuid").status_code == 422
    assert client.delete("/documents/not-a-uuid").status_code == 422

    # Missing UUID returns 404
    missing_id = str(uuid4())
    assert client.get(f"/documents/{missing_id}").status_code == 404
    assert client.delete(f"/documents/{missing_id}").status_code == 404

    deleted = client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/documents/{doc_id}").status_code == 404
    assert client.get("/documents").json() == []
