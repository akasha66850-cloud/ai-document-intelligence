import streamlit as st

from ui.state import ensure_authenticated_user, get_signed_in_user
from ui.theme import apply_theme


def main() -> None:
    st.set_page_config(
        page_title="DocIntel — AI Document Intelligence",
        layout="wide",
    )
    apply_theme()

    # Run ownership / login gate before any page renders
    ensure_authenticated_user()

    with st.sidebar:
        st.markdown("### DocIntel")
        st.caption("AI Document Intelligence")
        signed_in = get_signed_in_user()
        if signed_in:
            st.text(f"Signed in: {signed_in}")

    pages = [
        st.Page("ui/pages/overview.py", title="Overview", url_path="overview", default=True),
        st.Page("ui/pages/my_documents.py", title="My Documents", url_path="documents"),
        st.Page("ui/pages/ocr_studio.py", title="OCR Studio", url_path="ocr-studio"),
        st.Page("ui/pages/chat.py", title="Chat with Documents", url_path="chat"),
        st.Page("ui/pages/pipeline.py", title="Processing Pipeline", url_path="pipeline"),
        st.Page("ui/pages/search.py", title="Semantic Search", url_path="search"),
    ]
    nav = st.navigation(pages)
    nav.run()


if __name__ == "__main__":
    main()
