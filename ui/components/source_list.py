import streamlit as st


def render_source_list(sources: list[dict], key_prefix: str) -> None:
    """Render cited or retrieved passages safely using native widgets."""
    if not sources:
        st.text("No source passages recorded for this answer.")
        return
    for src in sources:
        page_start = src["page_start"]
        page_end = src["page_end"]
        page_label = (
            f"Page {page_start}"
            if page_start == page_end
            else f"Pages {page_start}-{page_end}"
        )
        with st.container(border=True):
            st.text(
                f"[{src['index']}] {src['filename']} | {page_label} | Cosine similarity: {src['score']:.4f}"
            )
            st.text_area(
                label=f"Source {src['index']}",
                value=src["text"],
                height=110,
                disabled=True,
                label_visibility="collapsed",
                key=f"{key_prefix}_src_{src['index']}_{src['chunk_id']}",
            )
