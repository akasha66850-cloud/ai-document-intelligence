from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import threading
from typing import Callable, Iterator

from filelock import FileLock
import fitz
from PIL import Image
import pytesseract
from pytesseract import Output

from app.models.document import ExtractionMethod, PageContent
from app.services.pdf_extractor import clean_extracted_text
from app.services.storage import _atomic_write_text


class OCRError(Exception):
    """Base exception for OCR operations."""


class TesseractNotFoundError(OCRError):
    """Raised when the Tesseract binary is not installed or not on PATH."""


class MissingLanguagePackError(OCRError):
    """Raised when one or more configured Tesseract language packs are missing."""


class OCRPageLimitError(OCRError):
    """Raised when a user has exceeded their monthly OCR page limit."""


@dataclass(frozen=True)
class OCRRunResult:
    pages: list[PageContent]
    ocr_attempted: int
    ocr_succeeded: int
    text_changed: bool
    limit_reached: bool
    warning: str | None = None


class OCRUsageTracker:
    """Persistent per-user OCR page attempt counter (resets monthly on UTC YYYY-MM)."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.usage_path = self.data_dir / "ocr_usage.json"
        self._lock_path = self.data_dir / "ocr_usage.json.lock"
        self._thread_lock = threading.Lock()

    @staticmethod
    def current_period() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m")

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            with FileLock(str(self._lock_path), timeout=30):
                yield

    def _read_unlocked(self) -> dict[str, dict[str, int]]:
        if not self.usage_path.exists():
            return {}
        raw = self.usage_path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}

    def get_used_pages(self, owner_id: str) -> int:
        period = self.current_period()
        with self._lock():
            data = self._read_unlocked()
            return int(data.get(period, {}).get(owner_id, 0))

    def try_consume_page(self, owner_id: str, limit: int) -> bool:
        """Atomically consume 1 OCR page attempt if under limit; returns False if limit reached."""
        if limit <= 0:
            return False
        period = self.current_period()
        with self._lock():
            data = self._read_unlocked()
            period_map = data.setdefault(period, {})
            used = int(period_map.get(owner_id, 0))
            if used >= limit:
                return False
            period_map[owner_id] = used + 1
            _atomic_write_text(self.usage_path, json.dumps(data, indent=2))
            return True


def _configure_tesseract(tesseract_cmd: str | None) -> None:
    if tesseract_cmd and tesseract_cmd.strip():
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd.strip()
    if not os.environ.get("TESSDATA_PREFIX"):
        local_tess = Path("tessdata")
        if local_tess.is_dir():
            os.environ["TESSDATA_PREFIX"] = str(local_tess.resolve())


def check_tesseract_and_languages(
    languages: str = "eng+tam",
    tesseract_cmd: str | None = None,
) -> list[str]:
    """Verify Tesseract is available and all requested language packs are installed."""
    _configure_tesseract(tesseract_cmd)
    requested = [lang.strip() for lang in languages.split("+") if lang.strip()]
    if not requested:
        raise MissingLanguagePackError("No OCR languages configured.")

    try:
        installed = set(pytesseract.get_languages(config=""))
    except pytesseract.TesseractNotFoundError as exc:
        raise TesseractNotFoundError(
            "Tesseract OCR binary was not found. Install Tesseract and add it to PATH (or set TESSERACT_CMD)."
        ) from exc
    except Exception as exc:
        raise OCRError(f"Failed to query Tesseract languages: {exc}") from exc

    missing = [lang for lang in requested if lang not in installed]
    if missing:
        raise MissingLanguagePackError(
            f"Missing Tesseract language pack(s): {', '.join(missing)}. "
            f"Installed: {', '.join(sorted(installed)) or 'none'}."
        )
    return requested


def _render_page_capped(page: fitz.Page, dpi: int, max_image_dim: int) -> Image.Image:
    """Render a PDF page to a PIL Image at dpi, capping max width/height to max_image_dim."""
    base_scale = dpi / 72.0
    rect = page.rect
    max_side = max(rect.width, rect.height, 1.0)
    if max_side * base_scale > max_image_dim:
        scale = max_image_dim / max_side
    else:
        scale = base_scale
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _auto_orient_image(img: Image.Image, timeout_seconds: int) -> Image.Image:
    """Detect orientation via Tesseract OSD and rotate if needed; ignore OSD failures."""
    try:
        osd = pytesseract.image_to_osd(img, output_type=Output.DICT, timeout=min(10, timeout_seconds))
        angle = int(osd.get("rotate", 0))
        if angle in (90, 180, 270):
            return img.rotate(-angle, expand=True)
    except Exception:
        pass
    return img


def _ocr_single_image(
    img: Image.Image,
    languages: str,
    timeout_seconds: int,
) -> tuple[str, float | None]:
    """Run Tesseract OCR on a PIL Image and return (cleaned_text, mean_confidence)."""
    data = pytesseract.image_to_data(
        img,
        lang=languages,
        output_type=Output.DICT,
        timeout=timeout_seconds,
    )
    texts = data.get("text") or []
    confs = data.get("conf") or []

    words: list[str] = []
    valid_confs: list[float] = []
    for raw_word, raw_conf in zip(texts, confs):
        word = str(raw_word).strip()
        try:
            conf_val = float(raw_conf)
        except (TypeError, ValueError):
            conf_val = -1.0
        if word:
            words.append(word)
        if conf_val >= 0.0 and word:
            valid_confs.append(conf_val)

    # Also get layout-preserving string from image_to_string for cleaner paragraph breaks
    raw_text = pytesseract.image_to_string(img, lang=languages, timeout=timeout_seconds)
    cleaned = clean_extracted_text(raw_text)
    if not cleaned and words:
        cleaned = clean_extracted_text(" ".join(words))

    mean_conf = (sum(valid_confs) / len(valid_confs)) if valid_confs else None
    if mean_conf is not None:
        mean_conf = max(0.0, min(100.0, round(mean_conf, 2)))
    return cleaned, mean_conf


def ocr_pdf_pages(
    pdf_bytes: bytes,
    pages: list[PageContent],
    data_dir: Path,
    owner_id: str = "default",
    languages: str = "eng+tam",
    dpi: int = 300,
    max_image_dim: int = 4096,
    page_timeout_seconds: int = 30,
    low_confidence_threshold: float = 60.0,
    ocr_min_char_threshold: int = 50,
    user_page_limit: int = 50,
    tesseract_cmd: str | None = None,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> OCRRunResult:
    """Run OCR on pages marked needs_ocr=True, preserving normal text pages and handling errors per page."""
    target_indices = [i for i, p in enumerate(pages) if p.needs_ocr]
    if not target_indices:
        return OCRRunResult(
            pages=list(pages),
            ocr_attempted=0,
            ocr_succeeded=0,
            text_changed=False,
            limit_reached=False,
        )

    check_tesseract_and_languages(languages=languages, tesseract_cmd=tesseract_cmd)
    tracker = OCRUsageTracker(data_dir)

    updated_pages = [p.model_copy() for p in pages]
    attempted = 0
    succeeded = 0
    text_changed = False
    limit_reached = False
    warning: str | None = None

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_targets = len(target_indices)
        for step, page_idx in enumerate(target_indices, start=1):
            orig = updated_pages[page_idx]
            if not tracker.try_consume_page(owner_id, user_page_limit):
                limit_reached = True
                warning = (
                    f"Monthly OCR page limit ({user_page_limit} pages/month per user) reached. "
                    "Remaining scanned pages were left marked needs_ocr."
                )
                break

            attempted += 1
            if progress_cb is not None:
                progress_cb(step, total_targets, orig.page_number)

            try:
                fitz_page = doc.load_page(page_idx)
                img = _render_page_capped(fitz_page, dpi=dpi, max_image_dim=max_image_dim)
                img = _auto_orient_image(img, timeout_seconds=page_timeout_seconds)
                ocr_text, mean_conf = _ocr_single_image(
                    img,
                    languages=languages,
                    timeout_seconds=page_timeout_seconds,
                )

                # Keep original text if OCR returns less or equal text
                if len(ocr_text) > len(orig.text):
                    new_text = ocr_text
                    new_chars = len(ocr_text)
                    text_changed = True
                    method = ExtractionMethod.OCR
                    still_needs_ocr = new_chars < ocr_min_char_threshold
                else:
                    new_text = orig.text
                    new_chars = orig.char_count
                    method = ExtractionMethod.OCR if orig.char_count == 0 else orig.extraction_method
                    still_needs_ocr = new_chars < ocr_min_char_threshold

                low_conf = (mean_conf is not None) and (mean_conf < low_confidence_threshold)
                updated_pages[page_idx] = PageContent(
                    page_number=orig.page_number,
                    text=new_text,
                    char_count=new_chars,
                    needs_ocr=still_needs_ocr,
                    extraction_method=method,
                    ocr_confidence=mean_conf,
                    low_ocr_confidence=low_conf,
                    ocr_error=None,
                )
                succeeded += 1
            except Exception as exc:
                # Never lose existing text if OCR fails or times out; keep needs_ocr=True for retry
                updated_pages[page_idx] = PageContent(
                    page_number=orig.page_number,
                    text=orig.text,
                    char_count=orig.char_count,
                    needs_ocr=True,
                    extraction_method=orig.extraction_method,
                    ocr_confidence=orig.ocr_confidence,
                    low_ocr_confidence=orig.low_ocr_confidence,
                    ocr_error=f"OCR failed: {exc}",
                )
    finally:
        doc.close()

    return OCRRunResult(
        pages=updated_pages,
        ocr_attempted=attempted,
        ocr_succeeded=succeeded,
        text_changed=text_changed,
        limit_reached=limit_reached,
        warning=warning,
    )
