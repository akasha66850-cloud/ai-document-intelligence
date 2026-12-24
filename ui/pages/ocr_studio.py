import streamlit as st

from app.config import settings
from app.services.image_ocr import (
    ImageOCRError,
    extract_image_groq_vision,
    extract_image_tesseract,
    quick_ask_about_text,
    save_image_ocr_to_rag,
)
from app.services.ingestion import read_sync_stream_with_limit
from app.services.llm import LLMError
from app.services.ocr import OCRError
from app.services.pipeline import run_ocr_on_existing_document
from app.services.storage import OwnershipError, compute_sha256
from app.services.vector_store import VectorStoreError
from ui.components.document_picker import render_document_picker
from ui.components.empty_state import render_empty_state
from ui.components.error_box import render_error_box
from ui.components.page_header import render_page_header
from ui.state import (
    ensure_authenticated_user,
    get_current_owner_id,
    get_llm,
    get_storage,
    get_vector_store,
    has_groq_api_key,
)


def _render_image_or_camera_tab(mode: str, owner_id: str) -> None:
    storage = get_storage()
    if mode == "image":
        raw_file = st.file_uploader(
            "Upload an image (PNG, JPG, JPEG, WEBP — max 20 MB)",
            type=["png", "jpg", "jpeg", "webp"],
            key="lens_image_uploader",
        )
    else:
        raw_file = st.camera_input("Capture image from camera", key="lens_camera_input")

    img_bytes: bytes | None = None
    img_name = "camera_capture.jpg"
    if raw_file is not None:
        raw_file.seek(0)
        img_bytes = read_sync_stream_with_limit(raw_file, settings.max_upload_size_bytes)
        img_name = getattr(raw_file, "name", None) or "camera_capture.jpg"
        new_sha = compute_sha256(img_bytes)
        if st.session_state.image_ocr_sha != new_sha:
            st.session_state.image_ocr_result = None
            st.session_state.image_ocr_sha = new_sha
            st.session_state.image_quick_answer = None
    elif st.session_state.image_ocr_sha is not None:
        st.session_state.image_ocr_result = None
        st.session_state.image_ocr_sha = None
        st.session_state.image_quick_answer = None

    use_groq = st.checkbox(
        "Use Groq Vision for difficult photos (off by default)",
        value=False,
        key=f"lens_use_groq_{mode}",
    )
    if use_groq:
        st.warning(
            f"Privacy notice: This sends the image off this machine to Groq ({settings.groq_vision_model}). "
            "Bounding-box overlays are only available in local Tesseract mode."
        )
        if not has_groq_api_key():
            render_error_box(
                "GROQ_API_KEY is missing.",
                "Add GROQ_API_KEY to .env or uncheck Groq Vision to use local Tesseract.",
            )

    if st.button(
        "Extract text (OCR)",
        key=f"lens_extract_btn_{mode}",
        type="primary",
        disabled=img_bytes is None or (use_groq and not has_groq_api_key()),
    ):
        if img_bytes is not None:
            with st.spinner("Running OCR..."):
                try:
                    if use_groq:
                        api_key = (
                            settings.groq_api_key.get_secret_value()
                            if settings.groq_api_key is not None
                            else None
                        )
                        res = extract_image_groq_vision(
                            image_bytes=img_bytes,
                            filename=img_name,
                            data_dir=settings.data_dir,
                            api_key=api_key,
                            vision_model=settings.groq_vision_model,
                            owner_id=owner_id,
                            max_upload_bytes=settings.max_upload_size_bytes,
                            max_image_dim=settings.ocr_max_image_dim,
                            timeout_seconds=settings.llm_timeout_seconds,
                            user_page_limit=settings.ocr_user_page_limit,
                        )
                    else:
                        res = extract_image_tesseract(
                            image_bytes=img_bytes,
                            filename=img_name,
                            data_dir=settings.data_dir,
                            owner_id=owner_id,
                            languages=settings.ocr_languages,
                            max_upload_bytes=settings.max_upload_size_bytes,
                            max_image_dim=settings.ocr_max_image_dim,
                            timeout_seconds=settings.ocr_page_timeout_seconds,
                            low_confidence_threshold=settings.ocr_low_confidence_threshold,
                            user_page_limit=settings.ocr_user_page_limit,
                            tesseract_cmd=settings.tesseract_cmd,
                        )
                    st.session_state.image_ocr_result = res
                    st.session_state.image_quick_answer = None
                except (ImageOCRError, OCRError, LLMError) as exc:
                    render_error_box(str(exc), "Check your Tesseract/language pack setup or OCR limits.")
                except Exception as exc:
                    render_error_box(f"Image OCR failed ({type(exc).__name__}).", "Try another image.")

    lens_res = st.session_state.image_ocr_result
    if lens_res is not None:
        col_img, col_txt = st.columns(2)
        with col_img:
            with st.container(border=True):
                if lens_res.overlay_png_bytes is not None:
                    st.image(
                        lens_res.overlay_png_bytes,
                        caption=f"Text boxes: {lens_res.box_count} | preprocessing={'on' if lens_res.used_preprocessing else 'fallback'}",
                    )
                else:
                    st.image(
                        lens_res.source_png_bytes,
                        caption="Groq Vision source image (no bounding boxes)",
                    )
        with col_txt:
            with st.container(border=True):
                conf_str = (
                    f"{lens_res.confidence:.1f}%"
                    if lens_res.confidence is not None
                    else "N/A (Groq Vision)"
                )
                st.text(
                    f"Method: {lens_res.engine} | Confident words: {lens_res.confident_word_count} | Confidence: {conf_str}"
                )
                if lens_res.low_confidence:
                    st.warning("Low OCR confidence. Consider retrying with Groq Vision.")
                st.text_area(
                    "Extracted text",
                    value=lens_res.text or "(No text detected)",
                    height=180,
                    disabled=True,
                    key=f"lens_text_{mode}",
                )
                if lens_res.text:
                    st.code(lens_res.text, language=None)

                if st.button("Save to RAG", key=f"lens_save_{mode}", use_container_width=True):
                    try:
                        saved_rec, is_dup = save_image_ocr_to_rag(
                            ocr_result=lens_res,
                            storage=storage,
                            owner_id=owner_id,
                            ocr_min_char_threshold=settings.ocr_min_char_threshold,
                        )
                        st.cache_data.clear()
                        st.session_state.selected_doc_id = saved_rec.document_id
                        if is_dup:
                            st.warning(f"Duplicate image already in RAG (ID: {saved_rec.document_id}).")
                        else:
                            st.success(f"Saved to RAG (ID: {saved_rec.document_id}). Chunk & index it in Processing Pipeline.")
                    except Exception as exc:
                        render_error_box(f"Save to RAG failed ({type(exc).__name__}).", "Please try again.")

                st.divider()
                st.markdown("<div class='di-section-title'>Quick Ask (nothing saved or indexed)</div>", unsafe_allow_html=True)
                if not has_groq_api_key():
                    st.info("Set GROQ_API_KEY in .env to enable Quick Ask.")
                else:
                    quick_q = st.text_input("Question about this image", key=f"lens_qa_in_{mode}")
                    if st.button("Quick Ask", key=f"lens_qa_btn_{mode}"):
                        if not quick_q or not quick_q.strip():
                            st.warning("Please enter a question.")
                        else:
                            with st.spinner("Generating answer..."):
                                try:
                                    st.session_state.image_quick_answer = quick_ask_about_text(
                                        question=quick_q,
                                        extracted_text=lens_res.text,
                                        llm=get_llm(),
                                    )
                                except (LLMError, ValueError) as exc:
                                    render_error_box(str(exc), "Try again or verify GROQ_API_KEY.")
                    if st.session_state.image_quick_answer:
                        st.text_area(
                            "Quick answer",
                            value=st.session_state.image_quick_answer,
                            height=110,
                            disabled=True,
                            key=f"lens_qa_out_{mode}",
                        )


def _render_scanned_docs_tab(owner_id: str) -> None:
    storage = get_storage()
    vector_store = get_vector_store()
    docs = storage.list_documents(owner_id=owner_id)
    if not docs:
        render_empty_state(
            title="No documents available",
            message="Upload a PDF in My Documents first.",
            action_label="Go to My Documents",
            action_key="ocr_empty_docs_btn",
            target_page="ui/pages/my_documents.py",
        )
        return

    chosen = render_document_picker(docs, key="ocr_doc_picker", label="Select document")
    if chosen is None:
        return
    full_doc = storage.get_document(chosen.document_id, owner_id=owner_id)
    if full_doc is None:
        return

    needs_ocr_pages = [p.page_number for p in full_doc.pages if p.needs_ocr]
    st.text(
        f"Pages needing OCR: {', '.join(str(n) for n in needs_ocr_pages) if needs_ocr_pages else 'None'}"
    )
    if st.button(
        "Run OCR",
        key="ocr_studio_run_pdf_btn",
        type="primary",
        disabled=not needs_ocr_pages,
    ):
        bar = st.progress(0.0, text="Starting OCR...")
        try:
            def _on_prog(step: int, total: int, pnum: int) -> None:
                bar.progress(step / max(total, 1), text=f"OCR page {step}/{total} (Page {pnum})...")

            _, ocr_res = run_ocr_on_existing_document(
                document_id=full_doc.document_id,
                storage=storage,
                data_dir=settings.data_dir,
                owner_id=owner_id,
                vector_store=vector_store,
                progress_cb=_on_prog,
            )
            bar.empty()
            st.cache_data.clear()
            if ocr_res.warning:
                st.warning(ocr_res.warning)
            elif ocr_res.text_changed:
                st.success("OCR updated document text. Re-chunk and re-index in Processing Pipeline.")
            else:
                st.info("OCR finished; no additional text extracted.")
            st.rerun()
        except (OCRError, OwnershipError, VectorStoreError, FileNotFoundError) as exc:
            bar.empty()
            render_error_box(str(exc), "Verify Tesseract packs and remaining monthly page quota.")

    for page in full_doc.pages:
        with st.container(border=True):
            conf = f" | confidence={page.ocr_confidence:.1f}%" if page.ocr_confidence is not None else ""
            low = " [LOW CONFIDENCE]" if page.low_ocr_confidence else ""
            err = f" | error={page.ocr_error}" if page.ocr_error else ""
            st.text(
                f"Page {page.page_number} | method={page.extraction_method.value} | needs_ocr={page.needs_ocr}{conf}{low}{err}"
            )
            st.text_area(
                label=f"OCR Page {page.page_number}",
                value=page.text or "(No text extracted)",
                height=130,
                disabled=True,
                label_visibility="collapsed",
                key=f"ocr_tab_p_{full_doc.document_id}_{page.page_number}",
            )


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    render_page_header(
        title="OCR Studio",
        description="Extract text from photos, camera captures, or scanned PDF pages with Tesseract or optional Groq Vision.",
    )
    tab_img, tab_cam, tab_pdf = st.tabs(["Image", "Camera", "Scanned documents"])
    with tab_img:
        _render_image_or_camera_tab("image", owner_id)
    with tab_cam:
        _render_image_or_camera_tab("camera", owner_id)
    with tab_pdf:
        _render_scanned_docs_tab(owner_id)

render()
