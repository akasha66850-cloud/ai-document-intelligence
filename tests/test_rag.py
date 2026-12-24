from pathlib import Path
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app.services.chunker import chunk_and_save_document
from app.services.ingestion import ingest_pdf_bytes
from app.services.llm import (
    GroqLLMClient,
    LLMAPIError,
    LLMEmptyResponseError,
    LLMMissingKeyError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.services.rag import NOT_FOUND_MESSAGE, answer_question
from app.services.storage import DocumentStorage
from app.services.vector_store import ChromaVectorStore
from tests.conftest import make_multipage_pdf, make_normal_pdf
from tests.test_vector_store import FakeEmbedder


class FakeLLM:
    """Deterministic fake LLM recording prompts for offline RAG tests."""

    def __init__(self, reply: str = "Answer grounded in context [1].") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.reply


def test_rag_citations_and_invalid_citation_numbers_ignored(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("guide.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=30, chunk_overlap=5)
    store.index_document(doc.filename, chunks, embedder)

    llm = FakeLLM(reply="RAG uses page-level extraction [1] and ignores bogus [0] and [99] citations 【2】.")
    res = answer_question(
        question="How does RAG work?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
        top_k=5,
        max_context_tokens=3000,
    )

    assert len(llm.calls) == 1
    assert res.not_found is False
    assert res.citation_warning is False
    assert [c.index for c in res.citations] == [1, 2]
    assert all(c.filename == "guide.pdf" for c in res.citations)
    assert all(c.page_start >= 1 for c in res.citations)


def test_rag_missing_citation_flagged_except_not_found(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("guide.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=50, chunk_overlap=10)
    store.index_document(doc.filename, chunks, embedder)

    uncited_llm = FakeLLM(reply="RAG pipelines process documents.")
    res_uncited = answer_question(
        question="What do RAG pipelines do?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=uncited_llm,
        data_dir=data_dir,
    )
    assert res_uncited.citation_warning is True
    assert res_uncited.not_found is False

    not_found_llm = FakeLLM(reply=NOT_FOUND_MESSAGE)
    res_nf = answer_question(
        question="What is the capital of Mars?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=not_found_llm,
        data_dir=data_dir,
    )
    assert res_nf.not_found is True
    assert res_nf.citation_warning is False


def test_rag_empty_index_and_not_indexed_skip_llm(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()
    llm = FakeLLM()

    # Empty index -> LLM must not be called
    res_empty = answer_question(
        question="Anything?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
    )
    assert res_empty.not_found is True
    assert res_empty.answer == NOT_FOUND_MESSAGE
    assert len(llm.calls) == 0

    # Partially indexed document ("Not indexed") -> excluded, LLM must not be called
    doc, _ = ingest_pdf_bytes("partial.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=25, chunk_overlap=5)
    store.index_document(doc.filename, chunks, embedder)
    store._collection.delete(ids=[str(chunks.chunks[0].chunk_id)])

    res_partial = answer_question(
        question="Tell me about partial.pdf",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
    )
    assert res_partial.not_found is True
    assert len(llm.calls) == 0


def test_rag_document_filter_and_whole_chunk_context_limit(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc1, _ = ingest_pdf_bytes("first.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    doc2, _ = ingest_pdf_bytes("second.pdf", make_multipage_pdf(), storage, 10 * 1024 * 1024)

    c1 = chunk_and_save_document(doc1, data_dir, chunk_size=40, chunk_overlap=10)
    c2 = chunk_and_save_document(doc2, data_dir, chunk_size=30, chunk_overlap=5)
    store.index_document(doc1.filename, c1, embedder)
    store.index_document(doc2.filename, c2, embedder)

    llm = FakeLLM(reply="Filtered answer [1].")
    res = answer_question(
        question="What is in second.pdf?",
        storage=storage,
        vector_store=store,
        embedder=embedder,
        llm=llm,
        data_dir=data_dir,
        top_k=5,
        max_context_tokens=50,  # Tight budget: fits only 1 whole chunk, never slices chunks
        document_id=doc2.document_id,
    )

    assert len(res.sources) == 1
    assert res.sources[0].document_id == doc2.document_id
    assert res.sources[0].filename == "second.pdf"
    assert res.sources[0].text in {ch.text for ch in c2.chunks}


def test_rag_empty_llm_reply_raises(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    storage = DocumentStorage(data_dir)
    store = ChromaVectorStore(data_dir)
    embedder = FakeEmbedder()

    doc, _ = ingest_pdf_bytes("doc.pdf", make_normal_pdf(), storage, 10 * 1024 * 1024)
    chunks = chunk_and_save_document(doc, data_dir, chunk_size=50, chunk_overlap=10)
    store.index_document(doc.filename, chunks, embedder)

    with pytest.raises(LLMEmptyResponseError):
        answer_question(
            question="Explain?",
            storage=storage,
            vector_store=store,
            embedder=embedder,
            llm=FakeLLM(reply="   "),
            data_dir=data_dir,
        )


def test_groq_llm_client_error_handling() -> None:
    with pytest.raises(LLMMissingKeyError):
        GroqLLMClient(api_key=None)
    with pytest.raises(LLMMissingKeyError):
        GroqLLMClient(api_key="   ")

    client = GroqLLMClient(api_key="gsk_test_secret_key_never_logged", timeout_seconds=5)
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    # Timeout
    client._client.chat.completions.create = MagicMock(
        side_effect=groq.APITimeoutError(request=req)
    )
    with pytest.raises(LLMTimeoutError):
        client.generate("sys", "user")

    # Rate limit with Retry-After header
    resp_429 = httpx.Response(429, headers={"retry-after": "12"}, request=req)
    client._client.chat.completions.create = MagicMock(
        side_effect=groq.RateLimitError("rate limited", response=resp_429, body=None)
    )
    with pytest.raises(LLMRateLimitError) as rl_exc:
        client.generate("sys", "user")
    assert "12s" in str(rl_exc.value)

    # Generic API error must not leak API key
    resp_500 = httpx.Response(500, request=req)
    client._client.chat.completions.create = MagicMock(
        side_effect=groq.InternalServerError("server error", response=resp_500, body=None)
    )
    with pytest.raises(LLMAPIError) as api_exc:
        client.generate("sys", "user")
    assert "gsk_test_secret_key_never_logged" not in str(api_exc.value)
