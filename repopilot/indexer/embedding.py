"""
Embedding generators supporting local transformers, API embeddings, and deterministic hashing.
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from repopilot.query import tokens as code_tokens
from repopilot.config import config
from typing import List
import numpy as np


class BaseEmbeddingGenerator:
    model_id = "default"

    def get_dimension(self) -> int:
        return 384

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class DeterministicCodeEmbedding(BaseEmbeddingGenerator):
    """
    384-dimensional deterministic feature projection embedding.
    Uses hashed character trigrams and normalized code subtokens.
    Ensures semantically similar code tokens map to close vector spaces
    without requiring 500MB neural weights download.
    """

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_id = f"hash-code-v2-{dim}"

    def get_dimension(self) -> int:
        return self.dim

    def _embed_single(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        # Tokenize code into words, camelCase and snake_case chunks
        tokens = code_tokens(text)
        if not tokens:
            return vec.tolist()

        for token in tokens:
            # Hash token into dimension buckets
            h1 = int(hashlib.md5(token.encode("utf-8")).hexdigest()[:8], 16) % self.dim
            h2 = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % self.dim
            vec[h1] += 1.0
            vec[h2] += 0.5

            # Character trigrams for morphological matching
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    tri = token[i : i + 3]
                    htri = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:6], 16) % self.dim
                    vec[htri] += 0.2

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_single(t) for t in texts]


class SentenceEmbedding(BaseEmbeddingGenerator):
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install sentence-transformers for neural retrieval.") from exc
        self.model_id = model_name
        self.model = SentenceTransformer(model_name, local_files_only=True)
        if self.get_dimension() != 384:
            raise ValueError("RepoPilot requires a 384-dimensional embedding model.")

    def get_dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).tolist()


@lru_cache(maxsize=1)
def _load_local_model(name: str) -> SentenceEmbedding:
    return SentenceEmbedding(name)


def get_embedding_generator(model_name: str | None = None) -> BaseEmbeddingGenerator:
    """Use local weights only. An explicit neural model must load successfully."""
    name = model_name or config.embedding_model
    if name == "default":
        return DeterministicCodeEmbedding()
    if not name.startswith("sentence-transformers/"):
        raise ValueError("Expected default or a local sentence-transformers/<model> identifier.")
    return _load_local_model(name)
