import html

import streamlit as st


def render_metric_card(label: str, value: str | int, subtext: str = "") -> None:
    """Render a bordered KPI metric card with safe HTML escaping."""
    with st.container(border=True):
        sub_html = (
            f"<div class='di-metric-sub'>{html.escape(subtext)}</div>"
            if subtext
            else ""
        )
        st.markdown(
            f"<div class='di-metric-label'>{html.escape(label)}</div>"
            f"<div class='di-metric-value'>{html.escape(str(value))}</div>"
            f"{sub_html}",
            unsafe_allow_html=True,
        )
