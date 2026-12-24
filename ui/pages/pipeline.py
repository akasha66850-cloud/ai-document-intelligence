import math
import time

import streamlit as st

from app.config import settings
from app.services.chunker import ChunkingError, load_chunks
from app.services.embedder import EmbeddingError, ModelLoadError, OutOfMemoryError
from app.services.ocr import OCRError
from app.services.pipeline import rechunk_and_invalidate_vectors, run_ocr_on_existing_document
from app.services.storage import OwnershipError
from app.services.vector_store import ModelMismatchError, VectorStoreError
from ui.components.document_picker import render_document_picker
from ui.components.empty_state import render_empty_state
from ui.components.error_box import render_error_box
from ui.components.page_header import render_page_header
from ui.state import (
    ensure_authenticated_user,
    get_current_owner_id,
    get_embedder,
    get_storage,
    get_vector_store,
)

CHUNKS_PER_PAGE = 5


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    storage = get_storage()
    vector_store = get_vector_store()

    render_page_header(
        title="Processing Pipeline",
        description="Step-by-step extraction, OCR, token chunking, and vector indexing per document.",
    )

    docs = storage.list_documents(owner_id=owner_id)
    if not docs:
        render_empty_state(
            title="No documents to process",
            message="Upload a PDF or save an image from OCR Studio first.",
            action_label="Go to My Documents",
            action_key="pipe_empty_docs_btn",
            target_page="ui/pages/my_documents.py",
        )
        return

    chosen = render_document_picker(docs, key="pipeline_doc_picker", label="Select document")
    if chosen is None:
        return
    full_doc = storage.get_document(chosen.document_id, owner_id=owner_id)
    if full_doc is None:
        return

    chunks_rec = load_chunks(full_doc.document_id, settings.data_dir)
    expected_ids = [c.chunk_id for c in chunks_rec.chunks] if chunks_rec else []
    is_chunked = chunks_rec is not None and len(chunks_rec.chunks) > 0
    is_indexed = vector_store.is_document_indexed(full_doc.document_id, expected_ids) if is_chunked else False
    needs_ocr_pages = [p.page_number for p in full_doc.pages if p.needs_ocr]

    if full_doc.needs_rechunk:
        st.warning("Text changed after OCR. Re-chunk this document and then re-index its vectors.")

    model_mismatch: ModelMismatchError | None = None
    try:
        vector_store.check_model_compatibility(settings.embedding_model_name)
    except ModelMismatchError as exc:
        model_mismatch = exc

    if model_mismatch is not None:
        st.error(str(model_mismatch))
        confirm_reset = st.checkbox(
            "Confirm deleting all existing vectors to rebuild with the current model.",
            key="pipe_confirm_reset_index",
        )
        if st.button("Reset Vector Index", key="pipe_reset_idx_btn", disabled=not confirm_reset):
            vector_store.reset_index()
            st.cache_data.clear()
            st.rerun()

    with st.expander("Chunk settings", expanded=False):
        c_sz, c_ov = st.columns(2)
        with c_sz:
            chunk_size = int(
                st.number_input(
                    "Chunk size (tokens)",
                    min_value=1,
                    max_value=8000,
                    value=500,
                    step=50,
                    key="chunk_size_input",
                )
            )
        with c_ov:
            chunk_overlap = int(
                st.number_input(
                    "Chunk overlap (tokens)",
                    min_value=0,
                    max_value=7999,
                    value=75,
                    step=15,
                    key="chunk_overlap_input",
                )
            )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        with st.container(border=True):
            st.markdown("<div class='di-section-title'>1. Extract</div>", unsafe_allow_html=True)
            st.text(f"Done ({full_doc.page_count} page(s))")
            if st.button("Preview text", key="pipe_preview_btn", use_container_width=True):
                st.session_state.selected_doc_id = full_doc.document_id
                st.switch_page("ui/pages/my_documents.py")

    with c2:
        with st.container(border=True):
            st.markdown("<div class='di-section-title'>2. OCR</div>", unsafe_allow_html=True)
            if needs_ocr_pages:
                st.text(f"Pending ({len(needs_ocr_pages)} page(s))")
            else:
                st.text("Done (0 pending)")
            if st.button(
                "Run OCR",
                key="pipe_ocr_btn",
                disabled=not needs_ocr_pages,
                use_container_width=True,
            ):
                bar = st.progress(0.0, text="Running OCR...")
                try:
                    def _on_ocr_prog(step: int, total: int, pnum: int) -> None:
                        bar.progress(step / max(total, 1), text=f"OCR {step}/{total} (Page {pnum})")

                    _, res = run_ocr_on_existing_document(
                        document_id=full_doc.document_id,
                        storage=storage,
                        data_dir=settings.data_dir,
                        owner_id=owner_id,
                        vector_store=vector_store,
                        progress_cb=_on_ocr_prog,
                    )
                    bar.empty()
                    st.cache_data.clear()
                    if res.warning:
                        st.warning(res.warning)
                    st.rerun()
                except (OCRError, OwnershipError, VectorStoreError) as exc:
                    bar.empty()
                    render_error_box(str(exc), "Verify Tesseract packs and remaining page quota.")

    with c3:
        with st.container(border=True):
            st.markdown("<div class='di-section-title'>3. Chunk</div>", unsafe_allow_html=True)
            has_any_text = any(p.text.strip() for p in full_doc.pages)
            if not has_any_text:
                st.text("Blocked: run OCR first (no text)")
            elif full_doc.needs_rechunk:
                st.text(f"Needs re-chunk ({len(chunks_rec.chunks) if chunks_rec else 0})")
            elif is_chunked:
                st.text(f"Done ({len(chunks_rec.chunks)} chunk(s))")
            else:
                st.text("Pending (0 chunks)")

            chunk_label = "Re-chunk" if is_chunked else "Run Chunking"
            if st.button(
                chunk_label,
                key="run_chunking_btn",
                disabled=not has_any_text,
                use_container_width=True,
            ):
                try:
                    rechunk_and_invalidate_vectors(
                        full_doc,
                        data_dir=settings.data_dir,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                        vector_store=vector_store,
                        storage=storage,
                    )
                    st.cache_data.clear()
                    st.session_state.chunk_browser_page = 1
                    st.rerun()
                except (ChunkingError, VectorStoreError) as exc:
                    render_error_box(str(exc), "Adjust chunk size/overlap so overlap < size.")

    with c4:
        with st.container(border=True):
            st.markdown("<div class='di-section-title'>4. Index</div>", unsafe_allow_html=True)
            if not is_chunked:
                st.text("Blocked: run Chunk first")
            elif full_doc.needs_rechunk:
                st.text("Blocked: re-chunk required")
            elif is_indexed:
                st.text(f"Indexed ({len(chunks_rec.chunks)} vec)")
            else:
                st.text("Not indexed")

            idx_disabled = (not is_chunked) or full_doc.needs_rechunk or (model_mismatch is not None)
            if st.button(
                "Re-index" if is_indexed else "Index Document",
                key="index_doc_btn",
                type="primary",
                disabled=idx_disabled,
                use_container_width=True,
            ):
                bar = st.progress(0.0, text="Loading embedding model...")
                try:
                    t0 = time.perf_counter()
                    embedder = get_embedder(settings.embedding_model_name, settings.embedding_batch_size)

                    def _on_idx_prog(frac: float, msg: str) -> None:
                        bar.progress(max(0.0, min(1.0, frac)), text=msg)

                    count = vector_store.index_document(
                        filename=full_doc.filename,
                        chunks_record=chunks_rec,
                        embedder=embedder,
                        batch_size=settings.embedding_batch_size,
                        progress_cb=_on_idx_prog,
                    )
                    elapsed = time.perf_counter() - t0
                    bar.progress(1.0, text="Indexing complete")
                    st.cache_data.clear()
                    st.success(f"Indexed {count} chunk(s) on {embedder.device.upper()} in {elapsed:.2f}s.")
                    st.rerun()
                except (ModelMismatchError, ModelLoadError, OutOfMemoryError, EmbeddingError, VectorStoreError) as exc:
                    bar.empty()
                    render_error_box(str(exc), "Verify model availability or reset mismatched index.")

    if is_chunked and chunks_rec is not None:
        st.divider()
        toks = [c.token_count for c in chunks_rec.chunks]
        avg_tok = sum(toks) / len(toks)
        max_tok = max(toks)
        st.markdown("<div class='di-section-title'>Chunk browser</div>", unsafe_allow_html=True)
        st.text(
            f"Chunks: {len(chunks_rec.chunks)} | Avg tokens: {avg_tok:.1f} | Max tokens: {max_tok} | "
            f"Settings: size={chunks_rec.settings.chunk_size}, overlap={chunks_rec.settings.chunk_overlap}"
        )

        total_pages = max(1, math.ceil(len(chunks_rec.chunks) / CHUNKS_PER_PAGE))
        cur_p = min(max(1, st.session_state.get("chunk_browser_page", 1)), total_pages)
        st.session_state.chunk_browser_page = cur_p

        nav_prev, nav_lbl, nav_next = st.columns([1, 2, 1])
        with nav_prev:
            if st.button("Previous", key="chunk_prev_btn", disabled=cur_p <= 1, use_container_width=True):
                st.session_state.chunk_browser_page = cur_p - 1
                st.rerun()
        with nav_lbl:
            st.text(f"Page {cur_p} of {total_pages}")
        with nav_next:
            if st.button("Next", key="chunk_next_btn", disabled=cur_p >= total_pages, use_container_width=True):
                st.session_state.chunk_browser_page = cur_p + 1
                st.rerun()

        start = (cur_p - 1) * CHUNKS_PER_PAGE
        for chunk in chunks_rec.chunks[start : start + CHUNKS_PER_PAGE]:
            page_label = (
                f"Page {chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"Pages {chunk.page_start}-{chunk.page_end}"
            )
            with st.container(border=True):
                st.text(f"Chunk #{chunk.chunk_index} | {chunk.token_count} tokens | {page_label}")
                st.text_area(
                    label=f"Chunk {chunk.chunk_index}",
                    value=chunk.text,
                    height=120,
                    disabled=True,
                    label_visibility="collapsed",
                    key=f"pipe_chunk_{chunks_rec.document_id}_{chunk.chunk_index}_{chunk.chunk_id}",
                )

render()
