from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

from app.api.documents import get_settings
from app.config import Settings
from app.main import app


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        max_upload_size_mb=1,
        data_dir=tmp_path / "data",
        ocr_min_char_threshold=50,
    )


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def make_normal_pdf() -> bytes:
    """Create a 1-page PDF with hyphenation and two distinct paragraph blocks."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "First paragraph about docu-\nmentation and pre-\nProcessing steps in RAG pipelines.",
        fontsize=11,
    )
    page.insert_text(
        (50, 160),
        "Second paragraph separated vertically so it remains a distinct paragraph block.",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


def make_multipage_pdf() -> bytes:
    """Create a 3-page PDF with distinct text on each page."""
    doc = fitz.open()
    for i in range(1, 4):
        page = doc.new_page()
        page.insert_text(
            (50, 72),
            f"Page {i} content: Retrieval-Augmented Generation module test text for page {i}.",
            fontsize=12,
        )
    data = doc.tobytes()
    doc.close()
    return data


def make_two_column_pdf() -> bytes:
    """Create a 1-page two-column PDF where left column must be read before right column."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)

    # Left column: top and bottom blocks (x=50..250)
    page.insert_text((50, 100), "LEFT_COL_TOP: Alpha sentence in left column.", fontsize=11)
    page.insert_text((50, 220), "LEFT_COL_BOTTOM: Beta sentence in left column.", fontsize=11)

    # Right column: top and bottom blocks at same y-coordinates (x=340..560)
    page.insert_text((340, 100), "RIGHT_COL_TOP: Gamma sentence in right column.", fontsize=11)
    page.insert_text((340, 220), "RIGHT_COL_BOTTOM: Delta sentence in right column.", fontsize=11)

    data = doc.tobytes()
    doc.close()
    return data


def make_image_only_pdf() -> bytes:
    """Create a 1-page PDF containing only a raster image and no text layer."""
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 100), False)
    pix.clear_with(200)
    img_bytes = pix.tobytes("png")

    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(50, 50, 250, 150), stream=img_bytes)
    data = doc.tobytes()
    doc.close()
    return data


def make_encrypted_pdf(password: str = "secret123") -> bytes:
    """Create a password-protected PDF."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 72), "Confidential text inside encrypted PDF.", fontsize=12)
    data = doc.tobytes(
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw=password,
    )
    doc.close()
    return data
