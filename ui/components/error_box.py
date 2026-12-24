import streamlit as st


def render_error_box(
    what_happened: str,
    what_to_do: str,
    retry_label: str | None = None,
    retry_key: str | None = None,
) -> bool:
    """Render an actionable error message without exposing tracebacks or secrets."""
    st.error(f"{what_happened} {what_to_do}".strip())
    if retry_label:
        return st.button(retry_label, key=retry_key)
    return False
