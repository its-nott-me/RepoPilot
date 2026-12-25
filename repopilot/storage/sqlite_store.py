"""
Embedded SQLite store with BM25 lexical ranking and NumPy cosine vector search.
Provides zero-friction local storage for RepoPilot index.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from rank_bm25 import BM25Okapi

from repopilot.parsing.models import CodeSymbol, CodeChunk, SymbolType
from repopilot.storage.base import BaseCodeStore
from repopilot.query import SearchQuery, tokens


class SQLiteCodeStore(BaseCodeStore):
    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self.initialize()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def initialize(self) -> None:
        conn = self._get_conn()
        with conn:
            conn.execute("""
            CREATE TABLE IF NOT EXISTS file_hashes (
                file_path TEXT PRIMARY KEY,
                file_hash TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            conn.execute("""
            CREATE TABLE IF NOT EXISTS symbols (
                id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                language TEXT NOT NULL,
                name TEXT NOT NULL,
                symbol_type TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                parent_symbol TEXT,
                code_content TEXT NOT NULL,
                docstring TEXT,
                imports TEXT,
                callees TEXT,
                metadata TEXT
            );
            """)
            conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                file_path TEXT NOT NULL,
                language TEXT NOT NULL,
                symbol_id TEXT,
                symbol_name TEXT,
                symbol_type TEXT,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding_blob BLOB,
                metadata TEXT
            );
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sym_name ON symbols(name);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_sym_file ON symbols(file_path);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_file ON chunks(file_path);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunk_sym ON chunks(symbol_name);")

    def save_symbols(self, symbols: List[CodeSymbol], file_hash: str) -> None:
        if not symbols:
            return
        conn = self._get_conn()
        file_path = symbols[0].file_path
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO file_hashes (file_path, file_hash) VALUES (?, ?)",
                (file_path, file_hash)
            )
            # Remove existing symbols for this file
            conn.execute("DELETE FROM symbols WHERE file_path = ?", (file_path,))
            for sym in symbols:
                conn.execute(
                    """
                    INSERT INTO symbols (
                        id, file_path, language, name, symbol_type, start_line, end_line,
                        parent_symbol, code_content, docstring, imports, callees, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sym.id,
                        sym.file_path,
                        sym.language,
                        sym.name,
                        sym.symbol_type.value,
                        sym.start_line,
                        sym.end_line,
                        sym.parent_symbol,
                        sym.code_content,
                        sym.docstring,
                        json.dumps(sym.imports),
                        json.dumps(sym.callees),
                        json.dumps(sym.metadata),
                    )
                )

    def save_chunks(self, chunks: List[CodeChunk]) -> None:
        if not chunks:
            return
        conn = self._get_conn()
        with conn:
            # A file's chunks are a complete replacement set. Symbol-position
            # chunk IDs change after edits, so upserts alone leave stale rows.
            for file_path in {chunk.file_path for chunk in chunks}:
                conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))
            for chunk in chunks:
                emb_blob = None
                if chunk.embedding is not None:
                    emb_blob = np.array(chunk.embedding, dtype=np.float32).tobytes()
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks (
                        chunk_id, file_path, language, symbol_id, symbol_name, symbol_type,
                        start_line, end_line, content, embedding_blob, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.file_path,
                        chunk.language,
                        chunk.symbol_id,
                        chunk.symbol_name,
                        chunk.symbol_type.value if chunk.symbol_type else None,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.content,
                        emb_blob,
                        json.dumps(chunk.metadata),
                    )
                )

    def get_file_hash(self, file_path: str) -> Optional[str]:
        conn = self._get_conn()
        row = conn.execute("SELECT file_hash FROM file_hashes WHERE file_path = ?", (file_path,)).fetchone()
        return row["file_hash"] if row else None

    def search_lexical(
        self,
        query: str,
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        conn = self._get_conn()
        clauses = []
        params: List[Any] = []
        if path_filter:
            clauses.append("file_path LIKE ?")
            params.append(f"%{path_filter}%")
        if language_filter:
            clauses.append("language = ?")
            params.append(language_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cursor = conn.execute(f"SELECT * FROM chunks {where_sql}", params)
        rows = cursor.fetchall()
        if not rows:
            return []

        plan = SearchQuery.parse(query)
        if not plan.terms or limit <= 0:
            return []
        corpus = [tokens(row["content"]) for row in rows]
        scores = BM25Okapi(corpus).get_scores(plan.terms) if any(corpus) else np.zeros(len(rows))
        terms = set(plan.terms)
        identifiers = {i.casefold() for i in plan.identifiers}
        # A package name in a prose question contributes little when it
        # prefixes most paths. Preserve it for exact symbol lookups.
        if len(terms) > 1:
            for name in plan.identifiers:
                prefix = name.casefold() + "/"
                if sum(row["file_path"].casefold().startswith(prefix) for row in rows) > len(rows) / 2:
                    identifiers.discard(name.casefold())
                    terms.difference_update(tokens(name))
        ranked = []
        for row, body, score in zip(rows, corpus, scores):
            name = (row["symbol_name"] or "").casefold()
            symbol_terms = set(tokens(row["symbol_name"] or ""))
            path_terms = set(tokens(row["file_path"]))
            matches = terms.intersection(body)
            # Do not pad short result sets with unrelated zero-score rows.
            if not matches and not terms.intersection(symbol_terms | path_terms):
                continue
            weight = max(0, score) + 2 * len(matches)
            weight += 6 * len(terms & symbol_terms) + 3 * len(terms & path_terms)
            weight += 20 * len(identifiers.intersection(body))
            if "config" in terms and "config" in path_terms:
                weight += 8 + 2 * len(matches)
            if "default" in terms and "default" in matches:
                weight += 5
            ranked.append((name in identifiers, weight, row))

        ranked.sort(key=lambda entry: entry[:2], reverse=True)
        return [self._row_to_chunk(row) for _, _, row in ranked[:limit]]

    def search_vector(
        self,
        query_embedding: List[float],
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        conn = self._get_conn()
        clauses = ["embedding_blob IS NOT NULL"]
        params: List[Any] = []
        if path_filter:
            clauses.append("file_path LIKE ?")
            params.append(f"%{path_filter}%")
        if language_filter:
            clauses.append("language = ?")
            params.append(language_filter)

        where_sql = f"WHERE {' AND '.join(clauses)}"
        cursor = conn.execute(f"SELECT * FROM chunks {where_sql}", params)
        rows = cursor.fetchall()
        if not rows:
            return []

        q_vec = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_vec = q_vec / q_norm

        scores = []
        valid_rows = []
        for r in rows:
            blob = r["embedding_blob"]
            if blob:
                emb = np.frombuffer(blob, dtype=np.float32)
                if emb.shape != q_vec.shape:
                    continue
                e_norm = np.linalg.norm(emb)
                if e_norm > 0:
                    sim = float(np.dot(q_vec, emb / e_norm))
                    scores.append(sim)
                    valid_rows.append(r)

        if not valid_rows:
            return []

        top_indices = np.argsort(scores)[::-1][:limit]
        return [self._row_to_chunk(valid_rows[i]) for i in top_indices]

    def get_symbol_by_name(self, name: str) -> List[CodeSymbol]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM symbols WHERE name = ?", (name,))
        return [self._row_to_symbol(r) for r in cursor.fetchall()]

    def get_symbols_in_file(self, file_path: str) -> List[CodeSymbol]:
        conn = self._get_conn()
        cursor = conn.execute("SELECT * FROM symbols WHERE file_path = ?", (file_path,))
        return [self._row_to_symbol(r) for r in cursor.fetchall()]

    def get_callers(self, target_symbol_name: str) -> List[CodeSymbol]:
        conn = self._get_conn()
        # callees stored as JSON array of strings
        cursor = conn.execute("SELECT * FROM symbols WHERE callees LIKE ?", (f'%"{target_symbol_name}"%',))
        return [self._row_to_symbol(r) for r in cursor.fetchall()]

    def get_related_tests(self, symbol_name: str) -> List[CodeSymbol]:
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM symbols WHERE symbol_type = 'test' AND (code_content LIKE ? OR callees LIKE ?)",
            (f"%{symbol_name}%", f'%"{symbol_name}"%')
        )
        return [self._row_to_symbol(r) for r in cursor.fetchall()]

    def clear(self) -> None:
        conn = self._get_conn()
        with conn:
            conn.execute("DELETE FROM symbols;")
            conn.execute("DELETE FROM chunks;")
            conn.execute("DELETE FROM file_hashes;")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _row_to_symbol(self, r: sqlite3.Row) -> CodeSymbol:
        return CodeSymbol(
            id=r["id"],
            file_path=r["file_path"],
            language=r["language"],
            name=r["name"],
            symbol_type=SymbolType(r["symbol_type"]),
            start_line=r["start_line"],
            end_line=r["end_line"],
            parent_symbol=r["parent_symbol"],
            code_content=r["code_content"],
            docstring=r["docstring"],
            imports=json.loads(r["imports"]) if r["imports"] else [],
            callees=json.loads(r["callees"]) if r["callees"] else [],
            metadata=json.loads(r["metadata"]) if r["metadata"] else {},
        )

    def _row_to_chunk(self, r: sqlite3.Row) -> CodeChunk:
        emb = None
        if r["embedding_blob"]:
            emb = np.frombuffer(r["embedding_blob"], dtype=np.float32).tolist()
        return CodeChunk(
            chunk_id=r["chunk_id"],
            file_path=r["file_path"],
            language=r["language"],
            symbol_id=r["symbol_id"],
            symbol_name=r["symbol_name"],
            symbol_type=SymbolType(r["symbol_type"]) if r["symbol_type"] else None,
            start_line=r["start_line"],
            end_line=r["end_line"],
            content=r["content"],
            embedding=emb,
            metadata=json.loads(r["metadata"]) if r["metadata"] else {},
        )
