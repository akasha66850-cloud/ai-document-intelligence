from uuid import UUID

import streamlit as st

from app.config import settings
from app.services.chunker import load_chunks
from app.services.ingestion import ingest_pdf_with_ocr, read_sync_stream_with_limit
from app.services.pdf_extractor import PDFExtractionError
from app.services.storage import OwnershipError
from ui.components.empty_state import render_empty_state
from ui.components.error_box import render_error_box
from ui.components.page_header import render_page_header
from ui.components.status_strip import render_status_strip
from ui.state import (
    ensure_authenticated_user,
    clear_document_state,
    get_current_owner_id,
    get_storage,
    get_vector_store,
)


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    storage = get_storage()
    vector_store = get_vector_store()

    render_page_header(
        title="My Documents",
        description="Upload PDFs, inspect extracted page text, and manage stored documents.",
    )

    if st.session_state.upload_notice:
        kind, msg = st.session_state.upload_notice
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        st.session_state.upload_notice = None

    with st.container(border=True):
        st.markdown("<div class='di-section-title'>Upload PDF</div>", unsafe_allow_html=True)
        st.caption(
            f"Maximum file size: {settings.max_upload_size_mb} MB. Scanned pages run Tesseract OCR ({settings.ocr_languages}) automatically."
        )
        uploaded_file = st.file_uploader(
            "Select a PDF file",
            type=["pdf"],
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )
        if st.button(
            "Upload",
            key="upload_btn",
            type="primary",
            disabled=uploaded_file is None,
        ):
            if uploaded_file is not None:
                try:
                    uploaded_file.seek(0)
                    pdf_bytes = read_sync_stream_with_limit(
                        uploaded_file, settings.max_upload_size_bytes
                    )
                    ocr_progress = st.empty()

                    def _on_upload_ocr(step: int, total: int, page_num: int) -> None:
                        ocr_progress.progress(
                            step / max(total, 1),
                            text=f"Running OCR on scanned page {step}/{total} (Page {page_num})...",
                        )

                    record, is_duplicate, ocr_warning = ingest_pdf_with_ocr(
                        filename=uploaded_file.name,
                        pdf_bytes=pdf_bytes,
                        storage=storage,
                        max_upload_size_bytes=settings.max_upload_size_bytes,
                        ocr_min_char_threshold=settings.ocr_min_char_threshold,
                        owner_id=owner_id,
                        run_ocr=True,
                        progress_cb=_on_upload_ocr,
                    )
                    ocr_progress.empty()
                    st.cache_data.clear()
                    st.session_state.uploader_key += 1
                    st.session_state.selected_doc_id = record.document_id
                    if is_duplicate:
                        st.session_state.upload_notice = (
                            "warning",
                            f"Duplicate PDF detected (matching SHA-256). Existing document ID: {record.document_id}",
                        )
                    elif ocr_warning:
                        st.session_state.upload_notice = (
                            "warning",
                            f"Uploaded {record.page_count} page(s) (ID: {record.document_id}). OCR notice: {ocr_warning}",
                        )
                    else:
                        st.session_state.upload_notice = (
                            "success",
                            f"Uploaded and extracted {record.page_count} page(s). Document ID: {record.document_id}",
                        )
                    st.rerun()
                except PDFExtractionError as exc:
                    render_error_box(
                        str(exc),
                        "Check that the file is a valid, unencrypted PDF within the 20 MB limit.",
                    )
                except Exception as exc:
                    render_error_box(
                        f"Upload failed ({type(exc).__name__}).",
                        "Please verify the file and try again.",
                    )

    docs = storage.list_documents(owner_id=owner_id)
    if not docs:
        render_empty_state(
            title="No documents uploaded yet",
            message="Use the Upload PDF card above to add your first document.",
        )
        return

    col_list, col_detail = st.columns([2, 3])

    with col_list:
        st.markdown("<div class='di-section-title'>Document library</div>", unsafe_allow_html=True)
        search_q = st.text_input(
            "Search by filename",
            value=st.session_state.doc_search_query,
            key="doc_search_input",
        )
        st.session_state.doc_search_query = search_q

        status_filter = st.selectbox(
            "Filter by status",
            options=["All", "Ready", "Needs OCR", "Needs chunking", "Not indexed"],
            key="doc_status_filter_select",
        )

        filtered_docs = []
        for doc in docs:
            if search_q.strip() and search_q.strip().lower() not in doc.filename.lower():
                continue
            full = storage.get_document(doc.document_id, owner_id=owner_id)
            chunks_rec = load_chunks(doc.document_id, settings.data_dir)
            exp_ids = [c.chunk_id for c in chunks_rec.chunks] if chunks_rec else []
            is_indexed = vector_store.is_document_indexed(doc.document_id, exp_ids) if exp_ids else False
            has_ocr = any(p.needs_ocr for p in full.pages) if full else False
            is_chunked = chunks_rec is not None and len(chunks_rec.chunks) > 0

            if status_filter == "Needs OCR" and not has_ocr:
                continue
            if status_filter == "Needs chunking" and (is_chunked and not doc.needs_rechunk):
                continue
            if status_filter == "Not indexed" and is_indexed:
                continue
            if status_filter == "Ready" and (has_ocr or doc.needs_rechunk or not is_indexed):
                continue
            filtered_docs.append((doc, has_ocr, is_chunked, is_indexed))

        if not filtered_docs:
            st.info("No documents match the current search or status filter.")
        else:
            with st.container(height=480, border=False):
                for doc, has_ocr, is_chunked, is_indexed in filtered_docs:
                    with st.container(border=True):
                        st.text(f"{doc.filename}")
                        st.text(f"{doc.page_count} page(s) | {str(doc.document_id)[:8]}...")
                        render_status_strip(
                            "Needs OCR" if has_ocr else "Done",
                            "Needs re-chunk" if doc.needs_rechunk else ("Done" if is_chunked else "Pending"),
                            "Indexed" if is_indexed else "Pending",
                        )
                        if st.button("View details", key=f"select_doc_{doc.document_id}", use_container_width=True):
                            st.session_state.selected_doc_id = doc.document_id
                            st.session_state.confirm_delete_id = None
                            st.rerun()

    with col_detail:
        st.markdown("<div class='di-section-title'>Document inspector</div>", unsafe_allow_html=True)
        selected_id = st.session_state.get("selected_doc_id")
        doc_ids = {d.document_id for d in docs}
        if selected_id not in doc_ids:
            selected_id = docs[0].document_id
            st.session_state.selected_doc_id = selected_id

        try:
            full_doc = storage.get_document(UUID(str(selected_id)), owner_id=owner_id)
        except OwnershipError as exc:
            render_error_box(str(exc), "Select a document owned by your account.")
            return

        if full_doc is None:
            st.info("Select a document from the library to preview its text.")
            return

        with st.container(border=True):
            st.text(f"Filename: {full_doc.filename}")
            st.text(f"Document ID: {full_doc.document_id}")
            st.text(f"Pages: {full_doc.page_count} | SHA-256: {full_doc.sha256[:16]}...")
            if full_doc.needs_rechunk:
                st.warning("OCR updated text on this document. Re-chunk and re-index it in Processing Pipeline.")

            act1, act2, act3 = st.columns(3)
            with act1:
                if st.button("Open in Pipeline", key="doc_open_pipeline", use_container_width=True):
                    st.switch_page("ui/pages/pipeline.py")
            with act2:
                if st.button("Open in OCR Studio", key="doc_open_ocr", use_container_width=True):
                    st.switch_page("ui/pages/ocr_studio.py")
            with act3:
                if st.button("Delete", key=f"delete_{full_doc.document_id}", use_container_width=True):
                    st.session_state.confirm_delete_id = str(full_doc.document_id)

            if st.session_state.get("confirm_delete_id") == str(full_doc.document_id):
                st.warning("Deleting removes the PDF, extracted JSON, chunks, and vector embeddings.")
                c_yes, c_no = st.columns(2)
                with c_yes:
                    if st.button("Confirm delete", key=f"confirm_del_{full_doc.document_id}", use_container_width=True):
                        storage.delete_document(full_doc.document_id, owner_id=owner_id)
                        clear_document_state(full_doc.document_id)
                        st.rerun()
                with c_no:
                    if st.button("Cancel", key=f"cancel_del_{full_doc.document_id}", use_container_width=True):
                        st.session_state.confirm_delete_id = None
                        st.rerun()

            page_nums = [p.page_number for p in full_doc.pages]
            chosen_page_num = st.selectbox(
                "Page selector",
                options=page_nums,
                format_func=lambda n: f"Page {n}",
                key=f"doc_page_sel_{full_doc.document_id}",
            )
            page = next(p for p in full_doc.pages if p.page_number == chosen_page_num)
            ocr_flag = "needs_ocr=True" if page.needs_ocr else "needs_ocr=False"
            conf_part = f" | confidence={page.ocr_confidence:.1f}%" if page.ocr_confidence is not None else ""
            low_part = " [LOW CONFIDENCE]" if page.low_ocr_confidence else ""
            err_part = f" | error={page.ocr_error}" if page.ocr_error else ""
            st.text(
                f"Page {page.page_number} | {page.char_count} chars | {ocr_flag} | method={page.extraction_method.value}{conf_part}{low_part}{err_part}"
            )
            st.text_area(
                label="Page text",
                value=page.text or "(No extractable text on this page)",
                height=260,
                disabled=True,
                label_visibility="collapsed",
                key=f"preview_{full_doc.document_id}_p{page.page_number}",
            )

render()
