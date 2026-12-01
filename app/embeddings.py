"""Embedding clients. Any OpenAI-compatible API (default: SiliconFlow bge-m3)
via LangChain for real runs; a deterministic
hashing embedder for tests/CI so no API key or network is needed."""
import hashlib
import re
from typing import Protocol

import numpy as np

from app.config import Settings, get_settings


class Embedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class APIEmbedder:
    def __init__(self, s: Settings):
        from langchain_openai import OpenAIEmbeddings

        self.dim = s.embedding_dim
        third_party = bool(s.embedding_base_url)
        self._client = OpenAIEmbeddings(
            model=s.embedding_model,
            base_url=s.embedding_base_url or None,
            api_key=s.embedding_api_key or None,
            chunk_size=s.embedding_batch_size,
            # Non-OpenAI providers don't accept pre-tokenised input or `dimensions`.
            check_embedding_ctx_length=not third_party,
            dimensions=None if third_party else s.embedding_dim,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text)


_TOKEN = re.compile(r"[a-z][a-z0-9+#.]*")
_STOP = {"and", "the", "with", "for", "you", "our", "are", "will", "a", "an", "of",
         "to", "in", "on", "or", "is", "be", "as", "we", "your", "at", "by", "this"}


class FakeEmbedder:
    """Bag-of-words feature hashing, L2-normalised. Lexical, but stable and
    good enough to make retrieval tests meaningful."""

    def __init__(self, dim: int):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN.findall(text.lower()):
            tok = tok.rstrip(".")
            if tok in _STOP or len(tok) < 2:
                continue
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedding_provider == "fake":
        return FakeEmbedder(s.embedding_dim)
    return APIEmbedder(s)
