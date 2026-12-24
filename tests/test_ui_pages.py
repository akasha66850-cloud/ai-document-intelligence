from pathlib import Path

from pydantic import SecretStr
from pytest import MonkeyPatch
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.config import settings
from app.services.ingestion import ingest_pdf_bytes
from app.services.storage import DocumentStorage
from tests.conftest import make_multipage_pdf, make_normal_pdf
from tests.test_vector_store import FakeEmbedder


def test_all_six_pages_render_empty_states(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    st.cache_data.clear()

    for page_path, expected_sub in [
        ("streamlit_app.py", "No documents yet"),
        ("ui/pages/my_documents.py", "No documents uploaded yet"),
        ("ui/pages/ocr_studio.py", None),
        ("ui/pages/chat.py", "No indexed documents yet"),
        ("ui/pages/pipeline.py", "No documents to process"),
        ("ui/pages/search.py", "Nothing indexed yet"),
    ]:
        at = AppTest.from_file(page_path, default_timeout=15)
        at.run()
        assert not at.exception, f"Exception on {page_path}: {at.exception}"
        if expected_sub:
            assert any(expected_sub in sub.value for sub in at.subheader)


def test_pipeline_chunk_index_and_semantic_search_ui(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    test_data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", test_data_dir)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_test"))
    st.cache_data.clear()
    st.cache_resource.clear()

    storage = DocumentStorage(test_data_dir)
    embedder = FakeEmbedder()
    monkeypatch.setattr("app.services.embedder.SentenceTransformerEmbedder", lambda *a, **kw: embedder)

    ingest_pdf_bytes("rag_overview.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)

    at_pipe = AppTest.from_file("ui/pages/pipeline.py", default_timeout=15)
    at_pipe.run()
    assert not at_pipe.exception
    at_pipe.button(key="run_chunking_btn").click().run()
    assert not at_pipe.exception
    at_pipe.button(key="index_doc_btn").click().run()
    assert not at_pipe.exception

    at_search = AppTest.from_file("ui/pages/search.py", default_timeout=15)
    at_search.run()
    assert not at_search.exception
    at_search.text_input(key="search_query_input").set_value("RAG pipelines").run()
    at_search.button(key="run_search_btn").click().run()
    assert not at_search.exception
    assert any("rag_overview.pdf" in t.value for t in at_search.text)
    assert any("Cosine similarity:" in t.value for t in at_search.text)


def test_ownership_switch_resets_state_before_render(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    test_data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", test_data_dir)
    st.cache_data.clear()

    storage = DocumentStorage(test_data_dir)
    ingest_pdf_bytes("alice_doc.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024, owner_id="alice")
    ingest_pdf_bytes("bob_doc.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024, owner_id="bob")

    at = AppTest.from_file("streamlit_app.py", default_timeout=15)
    at.session_state["auth_user"] = "alice"
    at.run()
    assert not at.exception
    assert any("alice_doc.pdf" in t.value for t in at.text)
    assert not any("bob_doc.pdf" in t.value for t in at.text)

    at.session_state["auth_user"] = "bob"
    at.run()
    assert not at.exception
    assert any("bob_doc.pdf" in t.value for t in at.text)
    assert not any("alice_doc.pdf" in t.value for t in at.text)
