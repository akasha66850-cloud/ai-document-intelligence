import time
from uuid import UUID

import streamlit as st

from app.config import settings
from app.services.chunker import ChunkingError, load_chunks
from app.services.conversation import ChatExchange
from app.services.embedder import (
    EmbeddingError,
    ModelLoadError,
    OutOfMemoryError,
    SentenceTransformerEmbedder,
)
from app.services.ingestion import ingest_pdf_with_ocr, read_sync_stream_with_limit
from app.services.ocr import OCRError
from app.services.image_ocr import (
    ImageOCRError,
    extract_image_groq_vision,
    extract_image_tesseract,
    quick_ask_about_text,
    save_image_ocr_to_rag,
)
from app.services.storage import compute_sha256
from app.services.llm import GroqLLMClient, LLMError
from app.services.pdf_extractor import PDFExtractionError
from app.services.pipeline import rechunk_and_invalidate_vectors, run_ocr_on_existing_document
from app.services.rag import answer_question, get_indexed_document_ids
from app.services.storage import DocumentStorage, OwnershipError
from app.services.vector_store import (
    ChromaVectorStore,
    ModelMismatchError,
    VectorStoreError,
)


def get_current_owner_id() -> str:
    """Return signed-in user ID if auth is configured; otherwise 'default'."""
    return "default"


def get_storage() -> DocumentStorage:
    return DocumentStorage(settings.data_dir)


def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(settings.data_dir)


def get_llm() -> GroqLLMClient:
    api_key = (
        settings.groq_api_key.get_secret_value()
        if settings.groq_api_key is not None
        else None
    )
    return GroqLLMClient(
        api_key=api_key,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        timeout_seconds=settings.llm_timeout_seconds,
    )


@st.cache_resource
def get_embedder(model_name: str, batch_size: int) -> SentenceTransformerEmbedder:
    """Cache the embedding model across Streamlit reruns."""
    return SentenceTransformerEmbedder(model_name=model_name, batch_size=batch_size)


def main() -> None:
    st.set_page_config(
        page_title="RAG Pipeline — Full System",
        layout="wide",
    )

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "upload_notice" not in st.session_state:
        st.session_state.upload_notice = None
    if "rag_chat_history" not in st.session_state:
        st.session_state.rag_chat_history = []
    if "last_ask_filter" not in st.session_state:
        st.session_state.last_ask_filter = "ALL"
    if "image_ocr_result" not in st.session_state:
        st.session_state.image_ocr_result = None
    if "image_ocr_sha" not in st.session_state:
        st.session_state.image_ocr_sha = None
    if "image_quick_answer" not in st.session_state:
        st.session_state.image_quick_answer = None

    storage = get_storage()
    vector_store = get_vector_store()

    st.title("RAG Pipeline — Documents, Chunking, Index & Ask")
    st.caption(
        "Modules 1–4: PDF Extraction, Recursive Chunking, ChromaDB Vector Storage, and Groq Answer Generation"
    )

    # ------------------------------------------------------------------
    # Section 1: Documents (Upload, List, Delete, Page-by-Page Preview)
    # ------------------------------------------------------------------
    st.header("1. Documents")

    if st.session_state.upload_notice:
        kind, msg = st.session_state.upload_notice
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        st.session_state.upload_notice = None

    uploaded_file = st.file_uploader(
        "Select a PDF file (max 20 MB)",
        type=["pdf"],
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )

    if st.button("Upload", key="upload_btn", disabled=uploaded_file is None):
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
                    owner_id=get_current_owner_id(),
                    run_ocr=True,
                    progress_cb=_on_upload_ocr,
                )
                ocr_progress.empty()
                st.session_state.uploader_key += 1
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
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected upload error: {exc}")

    owner_id = get_current_owner_id()
    docs = storage.list_documents(owner_id=owner_id)
    if not docs:
        st.info("No documents uploaded yet.")
    else:
        st.subheader("Stored Documents")
        for doc in docs:
            col_name, col_meta, col_del = st.columns([4, 4, 1])
            with col_name:
                st.text(doc.filename)
            with col_meta:
                st.text(f"{doc.page_count} page(s) | {doc.document_id}")
            with col_del:
                if st.button("Delete", key=f"delete_{doc.document_id}"):
                    storage.delete_document(doc.document_id, owner_id=owner_id)
                    st.rerun()

        doc_options = {str(d.document_id): d for d in docs}
        preview_id = st.selectbox(
            "Preview extracted pages",
            options=list(doc_options.keys()),
            format_func=lambda did: f"{doc_options[did].filename} ({did})",
            key="preview_doc_select",
        )
        if preview_id:
            full_doc = storage.get_document(UUID(preview_id), owner_id=get_current_owner_id())
            if full_doc:
                rechunk_note = " | NEEDS RE-CHUNKING & RE-INDEXING" if full_doc.needs_rechunk else ""
                st.text(
                    f"Filename: {full_doc.filename} | Pages: {full_doc.page_count} | SHA-256: {full_doc.sha256}{rechunk_note}"
                )
                if full_doc.needs_rechunk:
                    st.warning("OCR updated text on this document. Re-chunk and re-index it before searching or asking questions.")

                has_needs_ocr = any(p.needs_ocr for p in full_doc.pages)
                if st.button("Run OCR", key="run_ocr_btn", disabled=not has_needs_ocr):
                    ocr_bar = st.progress(0.0, text="Starting OCR...")
                    try:
                        def _on_existing_ocr(step: int, total: int, page_num: int) -> None:
                            ocr_bar.progress(
                                step / max(total, 1),
                                text=f"OCR page {step}/{total} (Page {page_num})...",
                            )

                        updated_doc, ocr_res = run_ocr_on_existing_document(
                            document_id=full_doc.document_id,
                            storage=storage,
                            data_dir=settings.data_dir,
                            owner_id=full_doc.owner_id,
                            vector_store=vector_store,
                            progress_cb=_on_existing_ocr,
                        )
                        ocr_bar.empty()
                        if ocr_res.warning:
                            st.warning(ocr_res.warning)
                        elif ocr_res.text_changed:
                            st.success(
                                f"OCR completed ({ocr_res.ocr_succeeded}/{ocr_res.ocr_attempted} page(s)). "
                                "Old chunks and vectors were removed; please re-chunk and re-index."
                            )
                        else:
                            st.info(
                                f"OCR attempted on {ocr_res.ocr_attempted} page(s); no additional text extracted."
                            )
                        st.rerun()
                    except (OCRError, OwnershipError, VectorStoreError, FileNotFoundError) as exc:
                        ocr_bar.empty()
                        st.error(f"OCR failed: {exc}")
                    except Exception as exc:
                        ocr_bar.empty()
                        st.error(f"Unexpected OCR error: {exc}")

                for page in full_doc.pages:
                    ocr_flag = "needs_ocr=True" if page.needs_ocr else "needs_ocr=False"
                    method_label = f"method={page.extraction_method.value}"
                    conf_label = (
                        f" | confidence={page.ocr_confidence:.1f}%"
                        if page.ocr_confidence is not None
                        else ""
                    )
                    low_conf_label = " [LOW CONFIDENCE]" if page.low_ocr_confidence else ""
                    err_label = f" | error={page.ocr_error}" if page.ocr_error else ""
                    st.text(
                        f"Page {page.page_number} ({page.char_count} chars, {ocr_flag}, {method_label}{conf_label}{low_conf_label}{err_label})"
                    )
                    st.text_area(
                        label=f"Page {page.page_number} text",
                        value=page.text or "(No extractable text on this page)",
                        height=160,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"preview_{full_doc.document_id}_p{page.page_number}",
                    )


    st.divider()

    # ------------------------------------------------------------------
    # Section 1B: Image OCR (Google Lens Mode)
    # ------------------------------------------------------------------
    st.header("1B. Image OCR (Google Lens Mode)")

    img_source = st.radio(
        "Image source",
        options=["Upload Image", "Camera Capture"],
        horizontal=True,
        key="lens_source_mode",
    )

    raw_image_file = None
    if img_source == "Upload Image":
        raw_image_file = st.file_uploader(
            "Select an image (PNG, JPG, JPEG, WEBP — max 20 MB)",
            type=["png", "jpg", "jpeg", "webp"],
            key="lens_image_uploader",
        )
    else:
        raw_image_file = st.camera_input("Capture image from camera", key="lens_camera_input")

    current_img_bytes: bytes | None = None
    current_img_name: str = "camera_capture.jpg"
    if raw_image_file is not None:
        raw_image_file.seek(0)
        current_img_bytes = read_sync_stream_with_limit(
            raw_image_file, settings.max_upload_size_bytes
        )
        current_img_name = getattr(raw_image_file, "name", None) or "camera_capture.jpg"
        new_sha = compute_sha256(current_img_bytes)
        if st.session_state.image_ocr_sha != new_sha:
            st.session_state.image_ocr_result = None
            st.session_state.image_ocr_sha = new_sha
            st.session_state.image_quick_answer = None
    else:
        if st.session_state.image_ocr_sha is not None:
            st.session_state.image_ocr_result = None
            st.session_state.image_ocr_sha = None
            st.session_state.image_quick_answer = None

    use_groq_vision = st.checkbox(
        "Use Groq Vision for difficult photos (off by default)",
        value=False,
        key="lens_use_groq_vision",
    )
    if use_groq_vision:
        st.warning(
            f"Privacy notice: Enabling Groq Vision sends the image to Groq ({settings.groq_vision_model}). "
            "Bounding-box overlays are only shown in local Tesseract mode."
        )

    if st.button(
        "Extract Text (OCR)",
        key="lens_extract_btn",
        disabled=current_img_bytes is None,
    ):
        if current_img_bytes is not None:
            try:
                if use_groq_vision:
                    api_key = (
                        settings.groq_api_key.get_secret_value()
                        if settings.groq_api_key is not None
                        else None
                    )
                    res = extract_image_groq_vision(
                        image_bytes=current_img_bytes,
                        filename=current_img_name,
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
                        image_bytes=current_img_bytes,
                        filename=current_img_name,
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
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected image OCR error: {exc}")

    lens_res = st.session_state.image_ocr_result
    if lens_res is not None:
        col_img, col_txt = st.columns(2)
        with col_img:
            if lens_res.overlay_png_bytes is not None:
                st.image(
                    lens_res.overlay_png_bytes,
                    caption=f"Detected text boxes ({lens_res.box_count} boxes | preprocessing={'on' if lens_res.used_preprocessing else 'fallback'})",
                )
            else:
                st.image(
                    lens_res.source_png_bytes,
                    caption="Source image (Groq Vision mode — no bounding boxes)",
                )
        with col_txt:
            conf_str = (
                f"{lens_res.confidence:.1f}%"
                if lens_res.confidence is not None
                else "N/A (Groq Vision)"
            )
            st.text(
                f"Engine: {lens_res.engine} | Words: {lens_res.confident_word_count} | Confidence: {conf_str}"
            )
            if lens_res.low_confidence:
                st.warning("Low OCR confidence detected. You can retry with Groq Vision if the photo is blurry.")
            st.text_area(
                "Extracted Text",
                value=lens_res.text or "(No text detected)",
                height=200,
                disabled=True,
                key="lens_extracted_text_area",
            )
            if lens_res.text:
                st.code(lens_res.text, language=None)

        col_qa, col_save = st.columns([3, 1])
        with col_qa:
            quick_q = st.text_input(
                "Quick Ask (ephemeral — nothing saved or indexed)",
                key="lens_quick_ask_input",
            )
            if st.button("Quick Ask", key="lens_quick_ask_btn"):
                if not quick_q or not quick_q.strip():
                    st.warning("Please enter a question.")
                else:
                    try:
                        llm = get_llm()
                        st.session_state.image_quick_answer = quick_ask_about_text(
                            question=quick_q,
                            extracted_text=lens_res.text,
                            llm=llm,
                        )
                    except (LLMError, ValueError) as exc:
                        st.error(str(exc))
            if st.session_state.image_quick_answer:
                st.text("Quick Answer:")
                st.text_area(
                    "Quick Answer",
                    value=st.session_state.image_quick_answer,
                    height=110,
                    disabled=True,
                    label_visibility="collapsed",
                    key="lens_quick_answer_area",
                )

        with col_save:
            if st.button("Save to RAG", key="lens_save_to_rag_btn"):
                try:
                    saved_rec, is_dup = save_image_ocr_to_rag(
                        ocr_result=lens_res,
                        storage=storage,
                        owner_id=owner_id,
                        ocr_min_char_threshold=settings.ocr_min_char_threshold,
                    )
                    if is_dup:
                        st.warning(f"Duplicate image already in RAG (ID: {saved_rec.document_id}).")
                    else:
                        st.success(f"Saved to RAG (ID: {saved_rec.document_id}). You can now chunk & index it below.")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Failed to save image to RAG: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # Section 2: Chunking
    # ------------------------------------------------------------------
    st.header("2. Chunking")

    if not docs:
        st.info("Upload a document above to run chunking.")
        return

    chunk_doc_options = {str(d.document_id): d for d in docs}
    selected_chunk_id = st.selectbox(
        "Select document to chunk",
        options=list(chunk_doc_options.keys()),
        format_func=lambda did: f"{chunk_doc_options[did].filename} ({did})",
        key="chunk_doc_select",
    )

    col_size, col_overlap = st.columns(2)
    with col_size:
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
    with col_overlap:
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

    if st.button("Run Chunking", key="run_chunking_btn"):
        target_doc = storage.get_document(UUID(selected_chunk_id))
        if target_doc is None:
            st.error("Selected document could not be found.")
        else:
            try:
                rechunk_and_invalidate_vectors(
                    target_doc,
                    data_dir=settings.data_dir,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    vector_store=vector_store,
                )
                st.success("Chunking completed and saved. Any previous vectors for this document were cleared.")
            except ChunkingError as exc:
                st.error(f"Chunking failed: {exc}")
            except VectorStoreError as exc:
                st.error(f"Chunking succeeded, but clearing old vectors failed: {exc}")
            except Exception as exc:
                st.error(f"Unexpected chunking error: {exc}")

    chunks_record = load_chunks(UUID(selected_chunk_id), settings.data_dir)
    if chunks_record is not None:
        if chunks_record.needs_ocr_pages:
            st.warning(
                "Pages marked needs_ocr (low/no extractable text): "
                + ", ".join(str(p) for p in chunks_record.needs_ocr_pages)
            )

        token_counts = [c.token_count for c in chunks_record.chunks]
        avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0.0
        max_tokens = max(token_counts) if token_counts else 0

        m1, m2, m3 = st.columns(3)
        m1.metric("Chunk Count", len(chunks_record.chunks))
        m2.metric("Average Tokens", f"{avg_tokens:.1f}")
        m3.metric("Max Tokens", max_tokens)

        st.text(
            f"Saved settings: chunk_size={chunks_record.settings.chunk_size}, "
            f"chunk_overlap={chunks_record.settings.chunk_overlap}"
        )

        for chunk in chunks_record.chunks:
            page_label = (
                f"Page {chunk.page_start}"
                if chunk.page_start == chunk.page_end
                else f"Pages {chunk.page_start}-{chunk.page_end}"
            )
            st.text(
                f"Chunk #{chunk.chunk_index} | {chunk.token_count} tokens | {page_label}"
            )
            st.text_area(
                label=f"Chunk {chunk.chunk_index} text",
                value=chunk.text,
                height=140,
                disabled=True,
                label_visibility="collapsed",
                key=f"chunk_view_{chunks_record.document_id}_{chunk.chunk_index}_{chunk.chunk_id}",
            )

    st.divider()

    # ------------------------------------------------------------------
    # Section 3: Indexing (Embeddings + ChromaDB)
    # ------------------------------------------------------------------
    st.header("3. Indexing")

    model_mismatch: ModelMismatchError | None = None
    try:
        vector_store.check_model_compatibility(settings.embedding_model_name)
    except ModelMismatchError as exc:
        model_mismatch = exc

    if model_mismatch is not None:
        st.error(str(model_mismatch))
        st.info(
            "To switch embedding models, reset the vector index below and re-index your chunked documents."
        )
        confirm_reset = st.checkbox(
            "I confirm I want to delete all existing vectors and rebuild the index.",
            key="confirm_reset_index",
        )
        if st.button(
            "Reset Vector Index",
            key="reset_index_btn",
            disabled=not confirm_reset,
        ):
            vector_store.reset_index()
            st.success("Vector index cleared. You can now re-index your documents.")
            st.rerun()

    chunked_docs = [
        d for d in docs if load_chunks(d.document_id, settings.data_dir) is not None
    ]
    if not chunked_docs:
        st.info("Chunk at least one document in Section 2 to enable indexing.")
    else:
        idx_options = {str(d.document_id): d for d in chunked_docs}
        selected_idx_id = st.selectbox(
            "Select chunked document to index",
            options=list(idx_options.keys()),
            format_func=lambda did: f"{idx_options[did].filename} ({did})",
            key="index_doc_select",
        )
        selected_doc = idx_options[selected_idx_id]
        selected_chunks = load_chunks(selected_doc.document_id, settings.data_dir)
        expected_ids = [c.chunk_id for c in selected_chunks.chunks] if selected_chunks else []
        is_indexed = vector_store.is_document_indexed(
            selected_doc.document_id, expected_ids
        )
        status_label = "Indexed" if is_indexed else "Not indexed"
        st.text(
            f"Status: {status_label} | Embedding Model: {settings.embedding_model_name} | Total Index Vectors: {vector_store.count()}"
        )

        if st.button(
            "Index Document" if not is_indexed else "Re-index Document",
            key="index_doc_btn",
            disabled=model_mismatch is not None or selected_chunks is None,
        ):
            progress_bar = st.progress(0.0, text="Loading embedding model...")
            status_text = st.empty()
            try:
                t0 = time.perf_counter()
                embedder = get_embedder(
                    settings.embedding_model_name,
                    settings.embedding_batch_size,
                )

                def _on_progress(fraction: float, msg: str) -> None:
                    clamped = max(0.0, min(1.0, fraction))
                    progress_bar.progress(clamped, text=msg)
                    status_text.text(msg)

                count = vector_store.index_document(
                    filename=selected_doc.filename,
                    chunks_record=selected_chunks,
                    embedder=embedder,
                    batch_size=settings.embedding_batch_size,
                    progress_cb=_on_progress,
                )
                elapsed = time.perf_counter() - t0
                progress_bar.progress(1.0, text="Indexing complete")
                st.success(
                    f"Indexed {count} chunk(s) on {embedder.device.upper()} in {elapsed:.2f}s."
                )
            except (ModelMismatchError, ModelLoadError, OutOfMemoryError, EmbeddingError, VectorStoreError) as exc:
                st.error(f"Indexing failed: {exc}")
            except Exception as exc:
                st.error(f"Unexpected indexing error: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # Section 4: Test Search
    # ------------------------------------------------------------------
    st.header("4. Test Search")

    if vector_store.count() == 0:
        st.info("Vector index is currently empty. Index a document above to run search queries.")
    else:
        query_text = st.text_input("Search query", key="search_query_input")
        col_k, col_filter = st.columns([1, 3])
        with col_k:
            top_k = int(
                st.number_input("Top-K", min_value=1, max_value=50, value=5, step=1, key="search_top_k")
            )
        with col_filter:
            filter_options = {"ALL": "All documents"}
            for d in docs:
                filter_options[str(d.document_id)] = f"{d.filename} ({d.document_id})"
            selected_filter = st.selectbox(
                "Filter by document (optional)",
                options=list(filter_options.keys()),
                format_func=lambda k: filter_options[k],
                key="search_doc_filter",
            )

        if st.button("Search", key="run_search_btn"):
            if not query_text or not query_text.strip():
                st.warning("Please enter a non-empty search query.")
            else:
                try:
                    embedder = get_embedder(
                        settings.embedding_model_name,
                        settings.embedding_batch_size,
                    )
                    doc_filter = None if selected_filter == "ALL" else UUID(selected_filter)
                    results = vector_store.search(
                        query=query_text,
                        embedder=embedder,
                        top_k=top_k,
                        document_id=doc_filter,
                    )
                    if not results:
                        st.info("No matching chunks found.")
                    else:
                        for rank, hit in enumerate(results, start=1):
                            page_label = (
                                f"Page {hit.page_start}"
                                if hit.page_start == hit.page_end
                                else f"Pages {hit.page_start}-{hit.page_end}"
                            )
                            st.text(
                                f"#{rank} | Score: {hit.score:.4f} | File: {hit.filename} | {page_label} | Chunk #{hit.chunk_index}"
                            )
                            st.text_area(
                                label=f"Result {rank} text",
                                value=hit.text,
                                height=130,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"search_hit_{rank}_{hit.chunk_id}",
                            )
                except (ModelMismatchError, ModelLoadError, OutOfMemoryError, EmbeddingError, VectorStoreError, ValueError) as exc:
                    st.error(f"Search failed: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected search error: {exc}")

    st.divider()

    # ------------------------------------------------------------------
    # Section 5: Ask (Conversational RAG)
    # ------------------------------------------------------------------
    st.header("5. Ask")

    indexed_doc_ids = get_indexed_document_ids(storage, vector_store, settings.data_dir)
    indexed_docs = [d for d in docs if d.document_id in indexed_doc_ids]

    if not indexed_docs:
        st.info("No indexed documents available yet. Index at least one document in Section 3 to ask questions.")
    else:
        ask_filter_options = {"ALL": "All indexed documents"}
        for d in indexed_docs:
            ask_filter_options[str(d.document_id)] = f"{d.filename} ({d.document_id})"

        col_ask_filter, col_new_chat = st.columns([4, 1])
        with col_ask_filter:
            selected_ask_filter = st.selectbox(
                "Document scope (indexed documents only)",
                options=list(ask_filter_options.keys()),
                format_func=lambda k: ask_filter_options[k],
                key="ask_doc_filter",
            )
        with col_new_chat:
            if st.button("New chat", key="new_chat_btn"):
                st.session_state.rag_chat_history = []
                st.rerun()

        if selected_ask_filter != st.session_state.last_ask_filter:
            st.session_state.rag_chat_history = []
            st.session_state.last_ask_filter = selected_ask_filter
            st.rerun()

        # Render saved chat history without re-calling the LLM on reruns
        for idx, turn in enumerate(st.session_state.rag_chat_history):
            with st.chat_message("user"):
                st.text(turn["question"])
            with st.chat_message("assistant"):
                if turn.get("was_rewritten") and turn.get("searched_question"):
                    st.text(f"Searched for: {turn['searched_question']}")
                elif turn.get("rewrite_failed"):
                    st.info("Could not rewrite follow-up; searched using your original question.")
                st.text(turn["answer"])
                if turn.get("citation_warning"):
                    st.warning("No valid source citations were found in this answer.")
                sources_to_show = turn.get("citations") or turn.get("sources") or []
                if sources_to_show:
                    with st.expander(f"Sources ({len(sources_to_show)})"):
                        for src_item in sources_to_show:
                            page_label = (
                                f"Page {src_item['page_start']}"
                                if src_item["page_start"] == src_item["page_end"]
                                else f"Pages {src_item['page_start']}-{src_item['page_end']}"
                            )
                            st.text(
                                f"[{src_item['index']}] {src_item['filename']} | {page_label} | Score: {src_item['score']:.4f}"
                            )
                            st.text_area(
                                label=f"Source {src_item['index']}",
                                value=src_item["text"],
                                height=110,
                                disabled=True,
                                label_visibility="collapsed",
                                key=f"chat_{idx}_src_{src_item['index']}_{src_item['chunk_id']}",
                            )

        question = st.chat_input(
            "Ask a question or follow-up about your indexed documents",
            key="ask_chat_input",
        )
        if question is not None:
            if not question.strip():
                st.warning("Please enter a non-empty question.")
            else:
                try:
                    llm = get_llm()
                    embedder = get_embedder(
                        settings.embedding_model_name,
                        settings.embedding_batch_size,
                    )
                    ask_doc_id = None if selected_ask_filter == "ALL" else UUID(selected_ask_filter)
                    history_exchanges = [
                        ChatExchange(question=t["question"], answer=t["answer"])
                        for t in st.session_state.rag_chat_history
                    ]
                    rag_result = answer_question(
                        question=question,
                        storage=storage,
                        vector_store=vector_store,
                        embedder=embedder,
                        llm=llm,
                        data_dir=settings.data_dir,
                        top_k=settings.rag_top_k,
                        max_context_tokens=settings.rag_max_context_tokens,
                        document_id=ask_doc_id,
                        chat_history=history_exchanges,
                        max_history_exchanges=settings.conversation_max_exchanges,
                        max_history_tokens=settings.conversation_max_history_tokens,
                    )
                    st.session_state.rag_chat_history.append(
                        {
                            "question": rag_result.question,
                            "searched_question": rag_result.searched_question,
                            "was_rewritten": rag_result.was_rewritten,
                            "rewrite_failed": rag_result.rewrite_failed,
                            "answer": rag_result.answer,
                            "not_found": rag_result.not_found,
                            "citation_warning": rag_result.citation_warning,
                            "citations": [
                                {
                                    "index": c.index,
                                    "chunk_id": str(c.chunk_id),
                                    "filename": c.filename,
                                    "page_start": c.page_start,
                                    "page_end": c.page_end,
                                    "score": c.score,
                                    "text": c.text,
                                }
                                for c in rag_result.citations
                            ],
                            "sources": [
                                {
                                    "index": s.index,
                                    "chunk_id": str(s.chunk_id),
                                    "filename": s.filename,
                                    "page_start": s.page_start,
                                    "page_end": s.page_end,
                                    "score": s.score,
                                    "text": s.text,
                                }
                                for s in rag_result.sources
                            ],
                        }
                    )
                    st.rerun()
                except (LLMError, ModelMismatchError, ModelLoadError, OutOfMemoryError, EmbeddingError, VectorStoreError, ValueError) as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected error while generating answer: {exc}")


if __name__ == "__main__":
    main()
