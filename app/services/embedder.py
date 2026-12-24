from typing import Protocol, runtime_checkable

import torch


class EmbeddingError(Exception):
    """Base exception for embedding model loading and inference errors."""


class ModelLoadError(EmbeddingError):
    """Raised when the embedding model cannot be downloaded or initialized."""


class OutOfMemoryError(EmbeddingError):
    """Raised when embedding inference runs out of CPU or GPU memory."""


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by local and test embedding providers."""

    model_name: str
    device: str

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        ...

    def embed_query(self, query: str) -> list[float]:
        ...


def detect_device() -> str:
    """Return 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch, "cuda") and hasattr(torch.cuda, "OutOfMemoryError"):
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    return "out of memory" in str(exc).lower()


class SentenceTransformerEmbedder:
    """Local sentence-transformers embedder with lazy single-load and batch normalization."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        batch_size: int = 32,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device or detect_device()
        self._model = None

    def _get_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
            return self._model
        except Exception as exc:
            if _is_oom_error(exc):
                raise OutOfMemoryError(
                    f"Out of memory while loading embedding model '{self.model_name}' on {self.device}."
                ) from exc
            raise ModelLoadError(
                f"Failed to load or download embedding model '{self.model_name}': {exc}"
            ) from exc

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int | None = None,
    ) -> list[list[float]]:
        """Encode a list of texts into L2-normalized vectors in batches."""
        if not texts:
            return []
        model = self._get_model()
        effective_batch = batch_size or self.batch_size
        try:
            vectors = model.encode(
                texts,
                batch_size=effective_batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return vectors.tolist()
        except Exception as exc:
            if _is_oom_error(exc):
                raise OutOfMemoryError(
                    f"Out of memory while embedding {len(texts)} text(s) on {self.device}. "
                    "Try reducing the batch size."
                ) from exc
            raise EmbeddingError(f"Embedding inference failed: {exc}") from exc

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string into an L2-normalized vector."""
        if not query or not query.strip():
            raise ValueError("Query text must not be empty.")
        return self.embed_texts([query], batch_size=1)[0]
