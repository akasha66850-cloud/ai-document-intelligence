from uuid import UUID

import streamlit as st

from app.config import settings
from app.services.embedder import EmbeddingError, ModelLoadError, OutOfMemoryError
from app.services.rag import get_indexed_document_ids
from app.services.vector_store import ModelMismatchError, VectorStoreError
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


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    storage = get_storage()
    vector_store = get_vector_store()

    render_page_header(
        title="Semantic Search",
        description="Search indexed document passages by semantic cosine similarity.",
    )

    docs = storage.list_documents(owner_id=owner_id)
    indexed_ids = get_indexed_document_ids(storage, vector_store, settings.data_dir)
    indexed_docs = [d for d in docs if d.document_id in indexed_ids]

    if not indexed_docs or vector_store.count() == 0:
        render_empty_state(
            title="Nothing indexed yet",
            message="Chunk and index at least one document in Processing Pipeline to run semantic search.",
            action_label="Go to Processing Pipeline",
            action_key="search_empty_pipe_btn",
            target_page="ui/pages/pipeline.py",
        )
        return

    query_text = st.text_input(
        "Search query",
        value=st.session_state.get("search_last_query", ""),
        key="search_query_input",
    )

    c_doc, c_k, c_mode = st.columns([3, 1, 2])
    with c_doc:
        filter_opts = {"ALL": "All indexed documents"}
        for d in indexed_docs:
            filter_opts[str(d.document_id)] = f"{d.filename} ({d.page_count} p.)"
        selected_filter = st.selectbox(
            "Document filter",
            options=list(filter_opts.keys()),
            format_func=lambda k: filter_opts[k],
            key="search_doc_filter",
        )
    with c_k:
        top_k = int(
            st.number_input("Top-K", min_value=1, max_value=50, value=5, step=1, key="search_top_k")
        )
    with c_mode:
        st.selectbox(
            "Retrieval mode",
            options=["Cosine similarity"],
            key="search_retrieval_mode",
        )

    if st.button("Search", key="run_search_btn", type="primary"):
        if not query_text or not query_text.strip():
            st.warning("Please enter a non-empty search query.")
        else:
            st.session_state.search_last_query = query_text
            st.session_state.search_error = None
            try:
                with st.spinner("Loading model and searching vector index..."):
                    embedder = get_embedder(
                        settings.embedding_model_name,
                        settings.embedding_batch_size,
                    )
                    doc_filter = None if selected_filter == "ALL" else UUID(selected_filter)
                    hits = vector_store.search(
                        query=query_text,
                        embedder=embedder,
                        top_k=top_k,
                        document_id=doc_filter,
                    )
                    st.session_state.search_results = [
                        h for h in hits if h.document_id in indexed_ids
                    ]
                    st.session_state.search_ran = True
            except (ModelMismatchError, ModelLoadError, OutOfMemoryError, EmbeddingError, VectorStoreError, ValueError) as exc:
                st.session_state.search_error = str(exc)
                st.session_state.search_results = None
                st.session_state.search_ran = True

    if st.session_state.get("search_error"):
        render_error_box(
            st.session_state.search_error,
            "Verify your embedding model or reset a mismatched index in Processing Pipeline.",
        )
    elif not st.session_state.get("search_ran"):
        st.info("Enter a query above and click Search to inspect matching passages.")
    else:
        results = st.session_state.get("search_results") or []
        if not results:
            st.info("No matching chunks found for this query.")
        else:
            for rank, hit in enumerate(results, start=1):
                page_label = (
                    f"Page {hit.page_start}"
                    if hit.page_start == hit.page_end
                    else f"Pages {hit.page_start}-{hit.page_end}"
                )
                with st.container(border=True):
                    st.text(
                        f"#{rank} | {hit.filename} | {page_label} | Chunk #{hit.chunk_index} | Cosine similarity: {hit.score:.4f}"
                    )
                    st.text_area(
                        label=f"Result {rank}",
                        value=hit.text,
                        height=130,
                        disabled=True,
                        label_visibility="collapsed",
                        key=f"search_hit_{rank}_{hit.chunk_id}",
                    )

render()
