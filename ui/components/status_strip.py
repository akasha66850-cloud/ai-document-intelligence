import html

import streamlit as st


def _seg_class(state: str) -> str:
    if state in ("Done", "Indexed"):
        return "di-seg di-seg-done"
    if state in ("Needs OCR", "Needs re-chunk", "Low confidence"):
        return "di-seg di-seg-warn"
    return "di-seg di-seg-pending"


def render_status_strip(
    extract_state: str,
    chunk_state: str,
    index_state: str,
) -> None:
    """Render the signature three-segment document status strip (Extract, Chunk, Index)."""
    segs = [
        ("Extract", extract_state),
        ("Chunk", chunk_state),
        ("Index", index_state),
    ]
    parts = [
        f"<div class='{_seg_class(state)}'>{html.escape(name)}: {html.escape(state)}</div>"
        for name, state in segs
    ]
    st.markdown(f"<div class='di-strip'>{''.join(parts)}</div>", unsafe_allow_html=True)
