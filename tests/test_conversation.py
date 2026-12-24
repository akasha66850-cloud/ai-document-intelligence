from pathlib import Path

import fitz
from pytest import MonkeyPatch
from streamlit.testing.v1 import AppTest

from pydantic import SecretStr
from app.config import settings
from app.services.chunker import chunk_and_save_document, count_tokens
from app.services.conversation import (
    ChatExchange,
    build_history_context,
    rewrite_question,
    strip_citations,
)
from app.services.ingestion import ingest_pdf_bytes
from app.services.llm import LLMRateLimitError
from app.services.rag import answer_question
from app.services.storage import DocumentStorage
from app.services.vector_store import ChromaVectorStore
from tests.conftest import make_multipage_pdf, make_normal_pdf
from tests.test_vector_store import FakeEmbedder


class ScriptedLLM:
    """Fake LLM that returns scripted responses and records every prompt."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self._responses:
            raise AssertionError("No scripted response left.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_first_question_skips_rewrite(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("guide.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=50, chunk_overlap=10)
    store.index_document(doc.filename, chunks, embedder)

    llm = ScriptedLLM(["RAG pipelines process documents [1]."])
    res = answer_question(
        question="What do RAG pipelines do?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
        chat_history=[],
    )

    assert len(llm.calls) == 1  # No rewrite call on first turn
    assert res.was_rewritten is False
    assert res.rewrite_failed is False
    assert res.searched_question == "What do RAG pipelines do?"


def test_followup_rewrites_retrieves_freshly_and_separates_citations(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("multi.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=30, chunk_overlap=5)
    store.index_document(doc.filename, chunks, embedder)

    history = [
        ChatExchange(
            question="What is on page 1?",
            answer="Page 1 covers Retrieval-Augmented Generation [1].",
        )
    ]
    llm = ScriptedLLM([
        "What does Retrieval-Augmented Generation cover on page 2?",
        "Page 2 also covers Retrieval-Augmented Generation [1].",
    ])

    res = answer_question(
        question="What about page 2?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
        chat_history=history,
    )

    assert len(llm.calls) == 2
    rewrite_sys, rewrite_user = llm.calls[0]
    answer_sys, answer_user = llm.calls[1]

    # Old citation markers stripped from history before rewriting
    assert "[1]" not in rewrite_user
    assert "only rewrite" in rewrite_sys.lower() or "never answer" in rewrite_sys.lower()

    # Standalone question used in answer prompt
    assert "Question: What does Retrieval-Augmented Generation cover on page 2?" in answer_user
    assert res.was_rewritten is True
    assert res.searched_question == "What does Retrieval-Augmented Generation cover on page 2?"
    assert [c.index for c in res.citations] == [1]


def test_topic_change_keeps_question_unchanged() -> None:
    history = [
        ChatExchange(question="What is Q4 revenue?", answer="Revenue was $4.2B [1]."),
    ]
    llm = ScriptedLLM(["What is the baggage allowance for international flights?"])
    rw = rewrite_question(
        "What is the baggage allowance for international flights?",
        history,
        llm,
    )
    assert rw.standalone_question == "What is the baggage allowance for international flights?"
    assert rw.was_rewritten is False
    assert rw.rewrite_failed is False


def test_history_limit_and_long_answer_truncation() -> None:
    long_answer = " ".join(["Detailed explanation word"] * 120) + " [1]."
    history = [
        ChatExchange(question=f"Q{i}", answer=f"A{i} [1].") for i in range(1, 5)
    ] + [
        ChatExchange(question="Latest question?", answer=long_answer),
    ]

    formatted = build_history_context(history, max_exchanges=4, max_history_tokens=80)
    assert count_tokens(formatted) <= 80
    assert "Latest question?" in formatted
    assert "..." in formatted
    assert "[1]" not in formatted
    assert "Q1" not in formatted  # Exceeded max_exchanges=4


def test_rewrite_failure_and_answer_like_output_fallback() -> None:
    history = [ChatExchange(question="Who is the CEO?", answer="Jane Doe [1].")]

    # Rate limit during rewrite -> falls back gracefully
    failing_llm = ScriptedLLM([LLMRateLimitError("Rate limited")])
    rw_fail = rewrite_question("When did she join?", history, failing_llm)
    assert rw_fail.standalone_question == "When did she join?"
    assert rw_fail.was_rewritten is False
    assert rw_fail.rewrite_failed is True

    # Multi-sentence / answer-like rewrite -> rejected, falls back to original
    answer_like_llm = ScriptedLLM([
        "Jane Doe joined in 2021. She previously led operations at Skyway."
    ])
    rw_bad = rewrite_question("When did she join?", history, answer_like_llm)
    assert rw_bad.standalone_question == "When did she join?"
    assert rw_bad.was_rewritten is False
    assert rw_bad.rewrite_failed is True


def test_tamil_followup_preserves_language(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc = fitz.open()
    p = doc.new_page()
    p.insert_text((50, 72), "Skyway Airlines revenue and passenger growth report.", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()

    record, _ = ingest_pdf_bytes("tamil_doc.pdf", pdf_bytes, storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(record, data_dir, chunk_size=50, chunk_overlap=10)
    store.index_document(record.filename, chunks, embedder)

    history = [
        ChatExchange(
            question="ஸ்கைவே ஏர்லைன்ஸ் வருவாய் என்ன?",
            answer="வருவாய் 4.2 பில்லியன் டாலர் [1].",
        )
    ]
    llm = ScriptedLLM([
        "ஸ்கைவே ஏர்லைன்ஸின் பயணிகள் வளர்ச்சி என்ன?",
        "பயணிகள் வளர்ச்சி அறிக்கையில் குறிப்பிடப்பட்டுள்ளது [1].",
    ])
    res = answer_question(
        question="அதன் வளர்ச்சி என்ன?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
        chat_history=history,
    )
    assert res.was_rewritten is True
    assert res.searched_question == "ஸ்கைவே ஏர்லைன்ஸின் பயணிகள் வளர்ச்சி என்ன?"
    assert "பயணிகள் வளர்ச்சி" in res.answer


def test_streamlit_new_chat_filter_change_and_no_rerun_llm(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    test_data_dir = tmp_path / "data"
    monkeypatch.setattr(settings, "data_dir", test_data_dir)
    monkeypatch.setattr(settings, "groq_api_key", SecretStr("gsk_test"))

    storage = DocumentStorage(test_data_dir)
    store = ChromaVectorStore(test_data_dir)
    embedder = FakeEmbedder()

    d1, _ = ingest_pdf_bytes("alpha.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    d2, _ = ingest_pdf_bytes("beta.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    c1 = chunk_and_save_document(d1, test_data_dir, chunk_size=40, chunk_overlap=10)
    c2 = chunk_and_save_document(d2, test_data_dir, chunk_size=40, chunk_overlap=10)
    store.index_document(d1.filename, c1, embedder)
    store.index_document(d2.filename, c2, embedder)

    llm = ScriptedLLM([
        "First answer from alpha [1].",
        "Standalone follow-up about alpha?",
        "Second answer from alpha [1].",
    ])
    import streamlit as st
    st.cache_resource.clear()
    monkeypatch.setattr("app.services.embedder.SentenceTransformerEmbedder", lambda *a, **kw: embedder)
    monkeypatch.setattr("app.services.llm.GroqLLMClient", lambda *a, **kw: llm)

    at = AppTest.from_file("streamlit_app.py", default_timeout=15)
    at.run()
    assert not at.exception

    at.switch_page("ui/pages/chat.py").run()
    assert not at.exception

    # First question
    at.chat_input[0].set_value("What is in alpha?").run()
    assert not at.exception
    assert len(llm.calls) == 1
    assert any("First answer from alpha [1]." in t.value for t in at.text)

    # Rerun (simulating opening Sources) must NOT call the LLM again
    at.run()
    assert len(llm.calls) == 1

    # Follow-up question triggers rewrite + answer
    at.chat_input[0].set_value("Tell me more").run()
    assert not at.exception
    assert len(llm.calls) == 3
    assert any("Searched for: Standalone follow-up about alpha?" in t.value for t in at.text)

    # Changing document filter clears chat history
    at.selectbox(key="ask_doc_filter").set_value(str(d2.document_id)).run()
    assert not at.exception
    assert not any("First answer from alpha [1]." in t.value for t in at.text)

    # Add a turn and test "New chat" button
    llm._responses.append("Beta answer [1].")
    at.chat_input[0].set_value("What is in beta?").run()
    assert any("Beta answer [1]." in t.value for t in at.text)

    at.button(key="new_chat_btn").click().run()
    assert not at.exception
    assert not any("Beta answer [1]." in t.value for t in at.text)
