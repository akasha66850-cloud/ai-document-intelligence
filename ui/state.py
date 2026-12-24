from uuid import UUID

import streamlit as st

from app.config import settings
from app.services.chunker import load_chunks
from app.services.embedder import SentenceTransformerEmbedder
from app.services.llm import GroqLLMClient
from app.services.storage import DocumentStorage
from app.services.vector_store import ChromaVectorStore


def get_signed_in_user() -> str | None:
    """Return signed-in user ID if an auth layer sets it; otherwise None."""
    user = st.session_state.get("auth_user")
    if isinstance(user, str) and user.strip():
        return user.strip()
    return None


def get_current_owner_id() -> str:
    """Use signed-in user when login exists; otherwise use 'default'."""
    return get_signed_in_user() or "default"


def init_state() -> None:
    """Initialize all UI session_state keys in one place."""
    defaults: dict[str, object] = {
        "active_owner_id": get_current_owner_id(),
        "selected_doc_id": None,
        "uploader_key": 0,
        "upload_notice": None,
        "doc_search_query": "",
        "doc_status_filter": "All",
        "confirm_delete_id": None,
        "rag_chat_history": [],
        "last_ask_filter": "ALL",
        "selected_chat_turn_idx": None,
        "chat_draft_question": "",
        "image_ocr_result": None,
        "image_ocr_sha": None,
        "image_quick_answer": None,
        "chunk_browser_page": 1,
        "search_results": None,
        "search_last_query": "",
        "search_ran": False,
        "search_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def ensure_authenticated_user() -> str:
    """Run before any page renders; resets user-scoped state when user changes or logs out."""
    init_state()
    current_owner = get_current_owner_id()
    if st.session_state.get("active_owner_id") != current_owner:
        reset_all_user_state()
        st.session_state["active_owner_id"] = current_owner
    return current_owner


def reset_all_user_state() -> None:
    """Clear all user-scoped state on logout or user switch."""
    keys_to_clear = [
        "selected_doc_id",
        "upload_notice",
        "confirm_delete_id",
        "rag_chat_history",
        "selected_chat_turn_idx",
        "chat_draft_question",
        "image_ocr_result",
        "image_ocr_sha",
        "image_quick_answer",
        "search_results",
        "search_last_query",
        "search_ran",
        "search_error",
    ]
    for k in keys_to_clear:
        if k in st.session_state:
            del st.session_state[k]
    st.cache_data.clear()
    init_state()


def clear_document_state(document_id: UUID | str) -> None:
    """Clear UI state tied to a deleted document and invalidate cached document summaries."""
    doc_str = str(document_id)
    if str(st.session_state.get("selected_doc_id")) == doc_str:
        st.session_state.selected_doc_id = None
    if str(st.session_state.get("confirm_delete_id")) == doc_str:
        st.session_state.confirm_delete_id = None
    if str(st.session_state.get("last_ask_filter")) == doc_str:
        st.session_state.last_ask_filter = "ALL"
        st.session_state.rag_chat_history = []
        st.session_state.selected_chat_turn_idx = None
    st.session_state.search_results = None
    st.session_state.search_ran = False
    st.cache_data.clear()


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


def has_groq_api_key() -> bool:
    return (
        settings.groq_api_key is not None
        and bool(settings.groq_api_key.get_secret_value().strip())
    )


@st.cache_resource
def get_embedder(model_name: str, batch_size: int) -> SentenceTransformerEmbedder:
    """Cache the embedding model across Streamlit reruns."""
    return SentenceTransformerEmbedder(model_name=model_name, batch_size=batch_size)


@st.cache_data(ttl=15, show_spinner=False)
def get_owner_dashboard_snapshot(owner_id: str, data_dir_str: str) -> dict:
    """Compute real storage/chunk/index metrics keyed by owner_id and data_dir."""
    storage = DocumentStorage(settings.data_dir)
    vector_store = ChromaVectorStore(settings.data_dir)
    docs = storage.list_documents(owner_id=owner_id)

    total_pages = 0
    total_chunks = 0
    indexed_docs = 0
    items: list[dict] = []

    for doc in docs:
        full_doc = storage.get_document(doc.document_id, owner_id=owner_id)
        chunks_rec = load_chunks(doc.document_id, settings.data_dir)
        chunk_count = len(chunks_rec.chunks) if chunks_rec else 0
        expected_ids = [c.chunk_id for c in chunks_rec.chunks] if chunks_rec else []
        is_indexed = (
            vector_store.is_document_indexed(doc.document_id, expected_ids)
            if expected_ids
            else False
        )
        needs_ocr_pages = (
            [p.page_number for p in full_doc.pages if p.needs_ocr] if full_doc else []
        )
        low_conf_pages = (
            [p.page_number for p in full_doc.pages if p.low_ocr_confidence]
            if full_doc
            else []
        )

        total_pages += doc.page_count
        total_chunks += chunk_count
        if is_indexed:
            indexed_docs += 1

        items.append(
            {
                "document_id": doc.document_id,
                "filename": doc.filename,
                "uploaded_at": doc.uploaded_at,
                "page_count": doc.page_count,
                "chunk_count": chunk_count,
                "is_chunked": chunks_rec is not None and chunk_count > 0,
                "is_indexed": is_indexed,
                "needs_rechunk": doc.needs_rechunk,
                "needs_ocr_pages": needs_ocr_pages,
                "low_conf_pages": low_conf_pages,
            }
        )

    return {
        "doc_count": len(docs),
        "page_count": total_pages,
        "chunk_count": total_chunks,
        "indexed_count": indexed_docs,
        "items": items,
    }
