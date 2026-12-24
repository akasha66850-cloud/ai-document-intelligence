import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from PIL import Image, ImageDraw, ImageFont
import pytest
from pytest import MonkeyPatch

from app.models.document import ExtractionMethod
from app.services.image_ocr import (
    MAX_VISION_BASE64_BYTES,
    ImageDecompressionBombError,
    ImageOCRResult,
    InvalidImageError,
    encode_image_for_vision_under_4mb,
    extract_image_groq_vision,
    extract_image_tesseract,
    load_and_prepare_image,
    quick_ask_about_text,
    save_image_ocr_to_rag,
)
from app.services.ocr import OCRPageLimitError, OCRUsageTracker
from app.services.storage import DocumentStorage


def _make_png_bytes(width: int = 800, height: int = 300, text: str = "Hello Lens") -> bytes:
    img = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.text((40, 100), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_extreme_pixel_count_rejected_before_decode() -> None:
    # 10000 x 5000 = 50 MP > 40 MP limit
    huge_img = Image.new("1", (10000, 5000), color=1)
    buf = io.BytesIO()
    huge_img.save(buf, format="PNG")
    with pytest.raises(ImageDecompressionBombError):
        load_and_prepare_image(
            image_bytes=buf.getvalue(),
            filename="huge.png",
            max_upload_bytes=20 * 1024 * 1024,
        )


def test_unsupported_image_extension_rejected() -> None:
    with pytest.raises(InvalidImageError):
        load_and_prepare_image(b"abc", "doc.bmp", max_upload_bytes=1024 * 1024)


def test_exif_rotation_and_dimension_capping() -> None:
    img = Image.new("RGB", (600, 300), color="white")
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation 6 = 90 deg CW -> exif_transpose makes it 300x600
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)

    prepared = load_and_prepare_image(
        image_bytes=buf.getvalue(),
        filename="rotated.jpg",
        max_upload_bytes=10 * 1024 * 1024,
        max_image_dim=400,
    )
    assert prepared.height == 400
    assert prepared.width == 200


def test_preprocessing_fallback_selects_by_confident_words_and_counts_one_page(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.services.image_ocr.check_tesseract_and_languages", lambda **kw: ["eng", "tam"])
    monkeypatch.setattr("app.services.ocr._auto_orient_image", lambda img, **kw: img)

    # Call 1 (preprocessed): noisy gibberish with low confidence (1 confident word, long noise)
    # Call 2 (original): clean words with high confidence (3 confident words)
    calls = {"n": 0}

    def fake_run(img, languages, timeout_seconds):
        calls["n"] += 1
        if calls["n"] == 1:
            return ("x" * 200, 22.0, 1, [])
        return ("Clean OCR text", 94.0, 3, [])

    monkeypatch.setattr("app.services.image_ocr._run_tesseract_with_boxes", fake_run)

    data_dir = tmp_path / "data"
    res = extract_image_tesseract(
        image_bytes=_make_png_bytes(),
        filename="photo.png",
        data_dir=data_dir,
        owner_id="alice",
        user_page_limit=1,
    )

    assert res.used_preprocessing is False
    assert res.text == "Clean OCR text"
    assert res.confident_word_count == 3
    assert res.overlay_png_bytes is not None

    # Counts as only 1 page against user limit even though Tesseract ran twice
    assert OCRUsageTracker(data_dir).get_used_pages("alice") == 1
    with pytest.raises(OCRPageLimitError):
        extract_image_tesseract(
            image_bytes=_make_png_bytes(),
            filename="photo2.png",
            data_dir=data_dir,
            owner_id="alice",
            user_page_limit=1,
        )


def test_groq_vision_under_4mb_no_boxes_and_separate_limit(tmp_path: Path) -> None:
    # Large noisy image compresses under 4 MB base64
    big_img = Image.effect_noise((2500, 2500), 100).convert("RGB")
    b64 = encode_image_for_vision_under_4mb(big_img)
    assert len(b64.encode("ascii")) < MAX_VISION_BASE64_BYTES

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="<think>internal reasoning</think>Invoice Total: $42.00 [unclear]"
                )
            )
        ]
    )

    data_dir = tmp_path / "data"
    res = extract_image_groq_vision(
        image_bytes=_make_png_bytes(),
        filename="receipt.webp",
        data_dir=data_dir,
        api_key="gsk_test_key",
        owner_id="bob",
        user_page_limit=2,
        client=fake_client,
    )

    assert res.engine == "groq_vision"
    assert res.overlay_png_bytes is None  # No bounding boxes for Vision output
    assert res.text == "Invoice Total: $42.00 [unclear]"
    assert "internal reasoning" not in res.text
    assert OCRUsageTracker(data_dir).get_used_pages("bob") == 1


def test_quick_ask_saves_nothing_and_save_to_rag_deduplicates_by_image_sha(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)

    class DummyLLM:
        def generate(self, system_prompt: str, user_prompt: str) -> str:
            return "Total is $42.00."

    ans = quick_ask_about_text("What is the total?", "Receipt Total: $42.00", DummyLLM())
    assert "$42.00" in ans
    assert storage.list_documents(owner_id="alice") == []

    img_bytes = _make_png_bytes()
    ocr_res = ImageOCRResult(
        image_sha256="f" * 64,
        filename="receipt.png",
        text="Receipt Total: $42.00",
        confidence=92.5,
        low_confidence=False,
        confident_word_count=3,
        box_count=3,
        used_preprocessing=True,
        engine="tesseract",
        overlay_png_bytes=img_bytes,
        source_png_bytes=img_bytes,
    )

    rec1, dup1 = save_image_ocr_to_rag(ocr_res, storage, owner_id="alice")
    rec2, dup2 = save_image_ocr_to_rag(ocr_res, storage, owner_id="alice")
    assert dup1 is False
    assert dup2 is True
    assert rec1.document_id == rec2.document_id
    assert rec1.sha256 == "f" * 64
    assert rec1.pages[0].extraction_method == ExtractionMethod.OCR
    assert rec1.pages[0].ocr_confidence == pytest.approx(92.5)
    assert rec1.pages[0].text == "Receipt Total: $42.00"

    # Different user gets their own duplicate check
    rec3, dup3 = save_image_ocr_to_rag(ocr_res, storage, owner_id="bob")
    assert dup3 is False
    assert rec3.owner_id == "bob"
