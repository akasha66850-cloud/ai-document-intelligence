import streamlit as st

from app.config import settings
from ui.components.empty_state import render_empty_state
from ui.components.error_box import render_error_box
from ui.components.metric_card import render_metric_card
from ui.components.page_header import render_page_header
from ui.components.status_strip import render_status_strip
from ui.state import ensure_authenticated_user, get_current_owner_id, get_owner_dashboard_snapshot


def render() -> None:
    ensure_authenticated_user()
    owner_id = get_current_owner_id()
    render_page_header(
        title="Overview",
        description="Workspace summary across extraction, OCR, chunking, and vector indexing.",
        action_label="Upload document",
        action_key="overview_upload_btn",
        target_page="ui/pages/my_documents.py",
    )

    try:
        with st.spinner("Loading workspace metrics..."):
            snap = get_owner_dashboard_snapshot(owner_id, str(settings.data_dir))
    except Exception as exc:
        if render_error_box(
            f"Could not load workspace summary ({type(exc).__name__}).",
            "Click Retry to reload storage metrics.",
            retry_label="Retry",
            retry_key="overview_retry_btn",
        ):
            st.cache_data.clear()
            st.rerun()
        return

    if snap["doc_count"] == 0:
        render_empty_state(
            title="No documents yet",
            message="Upload a PDF or scan an image to begin extracting, chunking, and indexing.",
            action_label="Upload document",
            action_key="overview_empty_upload_btn",
            target_page="ui/pages/my_documents.py",
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Documents", snap["doc_count"], "Stored for this workspace")
    with c2:
        render_metric_card("Pages", snap["page_count"], "Extracted PDF & image pages")
    with c3:
        render_metric_card("Chunks", snap["chunk_count"], "Token-aware segments")
    with c4:
        render_metric_card("Indexed", snap["indexed_count"], "Documents ready for RAG")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

    col_recent, col_attention = st.columns([2, 1])

    with col_recent:
        st.markdown("<div class='di-section-title'>Recent documents</div>", unsafe_allow_html=True)
        for item in snap["items"][:8]:
            with st.container(border=True):
                r_left, r_right = st.columns([4, 1], vertical_alignment="center")
                with r_left:
                    st.text(f"{item['filename']} ({item['page_count']} page(s), {item['chunk_count']} chunk(s))")
                with r_right:
                    if st.button("Open", key=f"ov_open_{item['document_id']}", use_container_width=True):
                        st.session_state.selected_doc_id = item["document_id"]
                        st.switch_page("ui/pages/my_documents.py")

                extract_state = "Needs OCR" if item["needs_ocr_pages"] else "Done"
                chunk_state = (
                    "Needs re-chunk"
                    if item["needs_rechunk"]
                    else ("Done" if item["is_chunked"] else "Pending")
                )
                index_state = "Indexed" if item["is_indexed"] else "Pending"
                render_status_strip(extract_state, chunk_state, index_state)

    with col_attention:
        st.markdown("<div class='di-section-title'>Needs attention</div>", unsafe_allow_html=True)
        attention_rows: list[tuple[str, str, str, object]] = []
        for item in snap["items"]:
            doc_id = item["document_id"]
            fname = item["filename"]
            if item["needs_ocr_pages"]:
                pages_str = ", ".join(str(p) for p in item["needs_ocr_pages"][:4])
                attention_rows.append(
                    (f"{fname}: scanned page(s) {pages_str} need OCR", "Open OCR", "ui/pages/ocr_studio.py", doc_id)
                )
            elif item["low_conf_pages"]:
                pages_str = ", ".join(str(p) for p in item["low_conf_pages"][:4])
                attention_rows.append(
                    (f"{fname}: low OCR confidence on page(s) {pages_str}", "Review OCR", "ui/pages/ocr_studio.py", doc_id)
                )
            elif item["needs_rechunk"] or not item["is_chunked"]:
                label = "needs re-chunking" if item["needs_rechunk"] else "not chunked yet"
                attention_rows.append(
                    (f"{fname}: {label}", "Open Pipeline", "ui/pages/pipeline.py", doc_id)
                )
            elif not item["is_indexed"]:
                attention_rows.append(
                    (f"{fname}: not indexed in vector store", "Index now", "ui/pages/pipeline.py", doc_id)
                )

        if not attention_rows:
            with st.container(border=True):
                st.text("All documents are extracted, chunked, and indexed.")
        else:
            for idx, (msg, btn_label, target, doc_id) in enumerate(attention_rows[:8]):
                with st.container(border=True):
                    st.text(msg)
                    if st.button(btn_label, key=f"ov_att_{idx}_{doc_id}"):
                        st.session_state.selected_doc_id = doc_id
                        st.switch_page(target)

render()
