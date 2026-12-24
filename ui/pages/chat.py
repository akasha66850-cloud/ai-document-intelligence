from uuid import UUID

import streamlit as st

from app.config import settings
from app.services.conversation import ChatExchange
from app.services.embedder import EmbeddingError, ModelLoadError, OutOfMemoryError
from app.services.llm import LLMError
from app.services.rag import answer_question, get_indexed_document_ids
from app.services.vector_store import ModelMismatchError, VectorStoreError
from ui.components.empty_state import render_empty_state
from ui.components.error_box import render_error_box
from ui.components.page_header import render_page_header
from ui.components.source_list import render_source_list
from ui.state import (
    ensure_authenticated_user,
    get_current_owner_id,
    get_embedder,
    get_llm,
    get_storage,
    get_vector_store,
    has_groq_api_key,
)


def _run_question(
    question: str,
    selected_ask_filter: str,
    storage,
    vector_store,
) -> None:
    llm = get_llm()
    embedder = get_embedder(settings.embedding_model_name, settings.embedding_batch_size)
    doc_id = None if selected_ask_filter == "ALL" else UUID(selected_ask_filter)
    history = [
        ChatExchange(question=t["question"], answer=t["answer"])
        for t in st.session_state.rag_chat_history
    ]
    res = answer_question(
        question=question,
        storage=storage,
        vector_store=vector_store,
        embedder=embedder,
        llm=llm,
        data_dir=settings.data_dir,
        top_k=settings.rag_top_k,
        max_context_tokens=settings.rag_max_context_tokens,
        document_id=doc_id,
        chat_history=history,
        max_history_exchanges=settings.conversation_max_exchanges,
        max_history_tokens=settings.conversation_max_history_tokens,
    )
    st.session_state.rag_chat_history.append(
        {
            "question": res.question,
            "searched_question": res.searched_question,
            "was_rewritten": res.was_rewritten,
            "rewrite_failed": res.rewrite_failed,
            "answer": res.answer,
            "not_found": res.not_found,
            "citation_warning": res.citation_warning,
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
                for c in res.citations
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
                for s in res.sources
            ],
        }
    )
    st.session_state.selected_chat_turn_idx = len(st.session_state.rag_chat_history) - 1
    st.session_state.chat_draft_question = ""


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    storage = get_storage()
    vector_store = get_vector_store()

    def _new_chat() -> None:
        st.session_state.rag_chat_history = []
        st.session_state.selected_chat_turn_idx = None
        st.session_state.chat_draft_question = ""

    render_page_header(
        title="Chat with Documents",
        description="Ask questions and conversational follow-ups grounded in indexed document passages.",
        action_label="New chat",
        action_key="new_chat_btn",
        on_action=_new_chat,
    )

    docs = storage.list_documents(owner_id=owner_id)
    indexed_ids = get_indexed_document_ids(storage, vector_store, settings.data_dir)
    indexed_docs = [d for d in docs if d.document_id in indexed_ids]

    if not indexed_docs:
        render_empty_state(
            title="No indexed documents yet",
            message="Index at least one chunked document in Processing Pipeline before asking questions.",
            action_label="Go to Processing Pipeline",
            action_key="chat_empty_pipeline_btn",
            target_page="ui/pages/pipeline.py",
        )
        return

    if not has_groq_api_key():
        render_error_box(
            "GROQ_API_KEY is missing.",
            "Add GROQ_API_KEY to .env to enable Chat with Documents. Upload, chunking, and search still work.",
        )

    col_chat, col_side = st.columns([3, 1])

    with col_side:
        st.markdown("<div class='di-section-title'>Scope & sources</div>", unsafe_allow_html=True)
        filter_opts = {"ALL": "All indexed documents"}
        for d in indexed_docs:
            filter_opts[str(d.document_id)] = f"{d.filename} ({d.page_count} p.)"

        selected_filter = st.selectbox(
            "Document filter",
            options=list(filter_opts.keys()),
            format_func=lambda k: filter_opts[k],
            key="ask_doc_filter",
        )
        if selected_filter != st.session_state.last_ask_filter:
            st.session_state.rag_chat_history = []
            st.session_state.selected_chat_turn_idx = None
            st.session_state.last_ask_filter = selected_filter
            st.rerun()

        turns = st.session_state.rag_chat_history
        if turns:
            sel_idx = st.session_state.get("selected_chat_turn_idx")
            if sel_idx is None or sel_idx >= len(turns):
                sel_idx = len(turns) - 1
            chosen_turn = st.selectbox(
                "Inspect sources for answer",
                options=list(range(len(turns))),
                index=sel_idx,
                format_func=lambda i: f"Turn {i + 1}: {turns[i]['question'][:32]}",
                key="chat_source_turn_select",
            )
            st.session_state.selected_chat_turn_idx = chosen_turn
            turn_obj = turns[chosen_turn]
            sources = turn_obj.get("citations") or turn_obj.get("sources") or []
            render_source_list(sources, key_prefix=f"side_turn_{chosen_turn}")
        else:
            st.text("Citations for the selected answer will appear here.")

    with col_chat:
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
                    st.warning("No valid source citations were detected in this answer.")

        submitted_q = st.chat_input(
            "Ask a question or follow-up about your indexed documents",
            key="ask_chat_input",
            disabled=not has_groq_api_key(),
        )
        if submitted_q is not None:
            if not submitted_q.strip():
                st.warning("Please enter a non-empty question.")
            else:
                st.session_state.chat_draft_question = submitted_q
                try:
                    with st.spinner("Searching documents and generating answer..."):
                        _run_question(submitted_q, selected_filter, storage, vector_store)
                    st.rerun()
                except (
                    LLMError,
                    ModelMismatchError,
                    ModelLoadError,
                    OutOfMemoryError,
                    EmbeddingError,
                    VectorStoreError,
                    ValueError,
                ) as exc:
                    if render_error_box(
                        str(exc),
                        "Your question was preserved. Fix the issue or click Retry.",
                        retry_label="Retry",
                        retry_key="chat_retry_btn",
                    ):
                        with st.spinner("Retrying..."):
                            _run_question(
                                st.session_state.chat_draft_question,
                                selected_filter,
                                storage,
                                vector_store,
                            )
                        st.rerun()

        elif st.session_state.get("chat_draft_question"):
            st.text_input(
                "Pending question",
                value=st.session_state.chat_draft_question,
                disabled=True,
                key="chat_pending_draft_view",
            )
            if st.button("Retry", key="chat_pending_retry_btn"):
                try:
                    with st.spinner("Retrying..."):
                        _run_question(
                            st.session_state.chat_draft_question,
                            selected_filter,
                            storage,
                            vector_store,
                        )
                    st.rerun()
                except Exception as exc:
                    render_error_box(str(exc), "Please check your Groq key or index status.")

render()
