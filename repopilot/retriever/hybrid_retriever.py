"""
Hybrid code retriever combining lexical (BM25) and vector semantic search with relationship expansion.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from repopilot.parsing.models import CodeChunk, SymbolType
from repopilot.query import SearchQuery, is_test_path, tokens
from repopilot.storage.base import BaseCodeStore
from repopilot.indexer.embedding import BaseEmbeddingGenerator, SentenceEmbedding, get_embedding_generator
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
        plan = SearchQuery.parse(query)
        if not plan.terms or limit <= 0:
            return {"candidates": [], "relationships": {}, "count": 0, "query": query}

        # A symbol may be split into multiple chunks. Pin its declaration, not
        # an arbitrary continuation, and apply the same scope as both searches.
        definitions = {}
        for name in plan.identifiers:
            for symbol in self.store.get_symbol_by_name(name):
                if symbol.symbol_type == SymbolType.MODULE:
                    continue
                if path_filter and path_filter.casefold() not in symbol.file_path.casefold():
                    continue
                if language_filter and language_filter != symbol.language:
                    continue
                chunk = CodeChunk(
                    chunk_id=symbol.id,
                    file_path=symbol.file_path,
                    language=symbol.language,
                    symbol_name=symbol.name,
                    symbol_id=symbol.id,
                    symbol_type=symbol.symbol_type,
                    start_line=symbol.start_line,
                    end_line=min(symbol.end_line, symbol.start_line + 79),
                    content="\n".join(symbol.code_content.splitlines()[:80]),
                )
                definitions[(chunk.file_path, chunk.start_line, chunk.symbol_name)] = chunk

        pool = max(limit, min(4 * limit, 60))
        lexical = self.store.search_lexical(query, path_filter, language_filter, pool)
        neural = isinstance(self.embedding_gen, SentenceEmbedding)
        vectors = self.embedding_gen.generate_embeddings([query if neural else " ".join(plan.terms)])
        semantic = self.store.search_vector(vectors[0], path_filter, language_filter, pool) if vectors else []

        # Weighted reciprocal ranks give lexical matches a stronger vote than
        # the default hashed embedding. Merge equivalent declaration chunks.
        chunks = dict(definitions)
        scores = {key: (0.25 if plan.wants_tests else 10.0) for key in definitions}
        for results, weight in ((lexical, 1.0), (semantic, 1.0 if neural else 0.45)):
            for rank, chunk in enumerate(results):
                if (
                    results is semantic
                    and chunk.metadata.get("embedding_model", "default") != self.embedding_gen.model_id
                ):
                    continue
                key = (chunk.file_path, chunk.start_line, chunk.symbol_name)
                chunks.setdefault(key, chunk)
                scores[key] = scores.get(key, 0) + weight / (1 + rank / 5)

        terms = set(plan.terms)
        names = {n.casefold() for n in plan.identifiers}
        for key, chunk in chunks.items():
            name = chunk.symbol_name or ""
            if name.casefold() in names and not plan.wants_tests:
                scores[key] += 1
            scores[key] += 0.17 * len(terms.intersection(tokens(name)))
            scores[key] += 0.08 * len(terms.intersection(tokens(chunk.content)))
            if chunk.file_path.endswith("/__init__.py") and "__init__" not in names:
                scores[key] *= 0.6
            scores[key] += 0.1 * len(terms.intersection(tokens(chunk.file_path)))
            if is_test_path(chunk.file_path) or chunk.symbol_type == SymbolType.TEST:
                scores[key] *= 1.5 if plan.wants_tests else 0.45
            if plan.wants_tests and names.intersection(tokens(chunk.content)):
                scores[key] += 0.45

        # Avoid spending the entire initial context on parts of one class.
        top_chunks = []
        remaining = list(chunks)
        counts = {}
        while remaining and len(top_chunks) < limit:
            best = max(remaining, key=lambda k: scores[k] / (1 + counts.get(k[0], 0)))
            top_chunks.append(chunks[best])
            counts[best[0]] = counts.get(best[0], 0) + 1
            remaining.remove(best)

        # Preserve strong matches from other regions of a long file without
        # spending another candidate slot on overlapping class/method chunks.
        related_lines = {}
        for path in counts:
            matches = {}
            for chunk in lexical:
                if chunk.file_path != path:
                    continue
                lines = chunk.content.splitlines()
                for i, line in enumerate(lines):
                    code = line.strip()
                    if not code.startswith(("if ", "elif ", "while ", "return ", "def ", "class ")):
                        continue
                    number = chunk.start_line + i
                    if any(c.file_path == path and c.start_line <= number <= c.end_line for c in top_chunks):
                        continue
                    overlap = terms.intersection(tokens(code))
                    if overlap:
                        context = " ".join(lines[max(0, i - 2) : i + 2])
                        matches[number] = (
                            len(overlap) + len(terms.intersection(tokens(context))),
                            code[:140],
                        )
            if matches:
                related_lines[path] = [
                    {"line": n, "preview": matches[n][1]}
                    for n in sorted(matches, key=lambda n: matches[n][0], reverse=True)[:2]
                ]

        # Optional relationship expansion on top symbols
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
            "related_lines": related_lines,
            "count": len(top_chunks),
        }
