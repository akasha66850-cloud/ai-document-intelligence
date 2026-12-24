import html
from typing import Callable

import streamlit as st


def render_page_header(
    title: str,
    description: str,
    action_label: str | None = None,
    action_key: str | None = None,
    target_page: str | None = None,
    on_action: Callable[[], None] | None = None,
) -> bool:
    """Render a consistent [4, 1] page header with title/description left and primary action right."""
    col_left, col_right = st.columns([4, 1], vertical_alignment="center")
    with col_left:
        st.markdown(
            f"<div class='di-page-title'>{html.escape(title)}</div>"
            f"<div class='di-page-subtitle'>{html.escape(description)}</div>",
            unsafe_allow_html=True,
        )
    clicked = False
    with col_right:
        if action_label:
            if st.button(
                action_label,
                key=action_key or f"hdr_{title.lower().replace(' ', '_')}",
                type="primary",
                use_container_width=True,
            ):
                clicked = True
                if on_action is not None:
                    on_action()
                elif target_page is not None:
                    st.switch_page(target_page)
    return clicked
