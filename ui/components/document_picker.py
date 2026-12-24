from uuid import UUID

import streamlit as st

from app.models.document import DocumentSummary


def render_document_picker(
    docs: list[DocumentSummary],
    key: str,
    label: str = "Select document",
) -> DocumentSummary | None:
    """Select a document while keeping selected_doc_id synchronized across pages."""
    if not docs:
        return None
    doc_map = {str(d.document_id): d for d in docs}
    options = list(doc_map.keys())

    current_selected = st.session_state.get("selected_doc_id")
    default_idx = options.index(str(current_selected)) if str(current_selected) in options else 0

    chosen_id = st.selectbox(
        label,
        options=options,
        index=default_idx,
        format_func=lambda did: f"{doc_map[did].filename} ({doc_map[did].page_count} p.)",
        key=key,
    )
    st.session_state.selected_doc_id = UUID(chosen_id) if chosen_id else None
    return doc_map.get(chosen_id)
