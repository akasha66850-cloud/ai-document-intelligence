import streamlit as st


def render_empty_state(
    title: str,
    message: str,
    action_label: str | None = None,
    action_key: str | None = None,
    target_page: str | None = None,
) -> bool:
    """Render a clean empty-state card with an optional navigation button."""
    clicked = False
    with st.container(border=True):
        st.subheader(title)
        st.text(message)
        if action_label:
            if st.button(action_label, key=action_key, type="primary"):
                clicked = True
                if target_page is not None:
                    st.switch_page(target_page)
    return clicked
