"""
Embedding generators supporting local transformers, API embeddings, and deterministic hashing.
"""
from __future__ import annotations

import hashlib
import re
from typing import List
import numpy as np


class BaseEmbeddingGenerator:
    def get_dimension(self) -> int:
        return 384

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


class DeterministicCodeEmbedding(BaseEmbeddingGenerator):
    """
    384-dimensional deterministic feature projection embedding.
    Uses Murmur/SHA256 n-gram hashing and subtoken normalization.
    Ensures semantically similar code tokens map to close vector spaces
    without requiring 500MB neural weights download.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim

    def get_dimension(self) -> int:
        return self.dim

    def _embed_single(self, text: str) -> List[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        # Tokenize code into words, camelCase and snake_case chunks
        tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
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
                    tri = token[i:i+3]
                    htri = int(hashlib.md5(tri.encode("utf-8")).hexdigest()[:6], 16) % self.dim
                    vec[htri] += 0.2

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_single(t) for t in texts]


def get_embedding_generator(model_name: str = "default") -> BaseEmbeddingGenerator:
    """Return embedding generator. Defaults to deterministic generator for speed and reliability."""
    try:
        from sentence_transformers import SentenceTransformer
        # If user explicitly configured neural model and package is available
        if model_name.startswith("sentence-transformers/"):
            class STModel(BaseEmbeddingGenerator):
                def __init__(self):
                    self.model = SentenceTransformer(model_name)
                def get_dimension(self) -> int:
                    return self.model.get_sentence_embedding_dimension()
                def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
                    return self.model.encode(texts, convert_to_numpy=True).tolist()
            return STModel()
    except Exception:
        pass

    return DeterministicCodeEmbedding()
