"""
Hybrid code retriever combining lexical (BM25) and vector semantic search with relationship expansion.
"""
from __future__ import annotations

from typing import List, Optional, Dict, Any
from repopilot.parsing.models import CodeChunk
from repopilot.storage.base import BaseCodeStore
from repopilot.indexer.embedding import BaseEmbeddingGenerator, get_embedding_generator
from repopilot.retriever.relationship import RelationshipExpander


class HybridRetriever:
    def __init__(
        self,
        store: BaseCodeStore,
        embedding_gen: BaseEmbeddingGenerator = None,
    ):
        self.store = store
        self.embedding_gen = embedding_gen or get_embedding_generator()
        self.rel_expander = RelationshipExpander(store)

    def retrieve(
        self,
        query: str,
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
        expand_relationships: bool = True,
    ) -> Dict[str, Any]:
        """
        Executes hybrid search (Lexical + Vector) and optionally expands relationships.
        Returns top candidates capped at `limit` (default 10 per PRD Section 6).
        """
        # 1. Lexical retrieval
        lexical_results = self.store.search_lexical(
            query=query,
            path_filter=path_filter,
            language_filter=language_filter,
            limit=limit,
        )

        # 2. Vector retrieval
        query_embeddings = self.embedding_gen.generate_embeddings([query])
        query_vec = query_embeddings[0] if query_embeddings else []
        vector_results = self.store.search_vector(
            query_embedding=query_vec,
            path_filter=path_filter,
            language_filter=language_filter,
            limit=limit,
        )

        # 3. Reciprocal Rank Fusion (RRF) / Deduplication
        combined_chunks: Dict[str, CodeChunk] = {}
        rrf_scores: Dict[str, float] = {}

        for rank, chunk in enumerate(lexical_results):
            cid = chunk.chunk_id
            combined_chunks[cid] = chunk
            # 60 is standard RRF constant
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60 + rank + 1))

        for rank, chunk in enumerate(vector_results):
            cid = chunk.chunk_id
            combined_chunks[cid] = chunk
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (60 + rank + 1))

        # Sort by fused score
        sorted_cids = sorted(rrf_scores.keys(), key=lambda k: rrf_scores[k], reverse=True)
        top_chunks = [combined_chunks[cid] for cid in sorted_cids[:limit]]

        # 4. Optional Relationship Expansion on top symbols
        relationships = {}
        if expand_relationships:
            seen_symbols = set()
            for c in top_chunks:
                if c.symbol_name and c.symbol_name not in seen_symbols:
                    seen_symbols.add(c.symbol_name)
                    rel = self.rel_expander.expand(c.symbol_name)
                    if rel["callers"] or rel["callees"] or rel["tests"]:
                        relationships[c.symbol_name] = {
                            "callers": [f"{s.file_path}:{s.name}" for s in rel["callers"]],
                            "callees": [f"{s.file_path}:{s.name}" for s in rel["callees"]],
                            "tests": [f"{s.file_path}:{s.name}" for s in rel["tests"]],
                        }

        return {
            "query": query,
            "candidates": top_chunks,
            "relationships": relationships,
            "count": len(top_chunks),
        }
