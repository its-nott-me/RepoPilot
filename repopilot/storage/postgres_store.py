"""
PostgreSQL + pgvector store implementation.
Allows seamless scaling to enterprise / dockerized PostgreSQL instances.
"""
from __future__ import annotations

import json
from typing import List, Optional, Any
from repopilot.parsing.models import CodeSymbol, CodeChunk, SymbolType
from repopilot.storage.base import BaseCodeStore
from repopilot.query import SearchQuery


class PostgresCodeStore(BaseCodeStore):
    def __init__(self, dsn: str, vector_dim: int = 384):
        self.dsn = dsn
        self.vector_dim = vector_dim
        self._pool = None

    def initialize(self) -> None:
        try:
            import psycopg2
            from psycopg2.extras import RealDictCursor
        except ImportError:
            raise RuntimeError("psycopg2-binary is required for PostgresCodeStore. Install it or use sqlite mode.")

        conn = psycopg2.connect(self.dsn)
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("""
            CREATE TABLE IF NOT EXISTS file_hashes (
                file_path TEXT PRIMARY KEY,
                file_hash TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """)
            cur.execute("""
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
                imports JSONB,
                callees JSONB,
                metadata JSONB
            );
            """)
            cur.execute(f"""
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
                embedding vector({self.vector_dim}),
                metadata JSONB
            );
            """)
            cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_sym_name ON symbols(name);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_sym_file ON symbols(file_path);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_pg_chunk_file ON chunks(file_path);")
        conn.commit()
        conn.close()

    def save_symbols(self, symbols: List[CodeSymbol], file_hash: str) -> None:
        if not symbols:
            return
        import psycopg2
        file_path = symbols[0].file_path
        conn = psycopg2.connect(self.dsn)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO file_hashes (file_path, file_hash) VALUES (%s, %s) ON CONFLICT (file_path) DO UPDATE SET file_hash = EXCLUDED.file_hash;",
                (file_path, file_hash)
            )
            cur.execute("DELETE FROM symbols WHERE file_path = %s", (file_path,))
            for sym in symbols:
                cur.execute(
                    """
                    INSERT INTO symbols (
                        id, file_path, language, name, symbol_type, start_line, end_line,
                        parent_symbol, code_content, docstring, imports, callees, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        sym.id, sym.file_path, sym.language, sym.name, sym.symbol_type.value,
                        sym.start_line, sym.end_line, sym.parent_symbol, sym.code_content,
                        sym.docstring, json.dumps(sym.imports), json.dumps(sym.callees),
                        json.dumps(sym.metadata),
                    )
                )
        conn.commit()
        conn.close()

    def save_chunks(self, chunks: List[CodeChunk]) -> None:
        if not chunks:
            return
        import psycopg2
        conn = psycopg2.connect(self.dsn)
        with conn.cursor() as cur:
            # A file's chunks are a complete replacement set, not append-only.
            for file_path in {chunk.file_path for chunk in chunks}:
                cur.execute("DELETE FROM chunks WHERE file_path = %s", (file_path,))
            for chunk in chunks:
                emb_str = f"[{','.join(map(str, chunk.embedding))}]" if chunk.embedding else None
                cur.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, file_path, language, symbol_id, symbol_name, symbol_type,
                        start_line, end_line, content, embedding, metadata
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s)
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        chunk.chunk_id, chunk.file_path, chunk.language, chunk.symbol_id,
                        chunk.symbol_name, chunk.symbol_type.value if chunk.symbol_type else None,
                        chunk.start_line, chunk.end_line, chunk.content, emb_str,
                        json.dumps(chunk.metadata),
                    )
                )
        conn.commit()
        conn.close()

    def get_file_hash(self, file_path: str) -> Optional[str]:
        import psycopg2
        conn = psycopg2.connect(self.dsn)
        with conn.cursor() as cur:
            cur.execute("SELECT file_hash FROM file_hashes WHERE file_path = %s", (file_path,))
            row = cur.fetchone()
        conn.close()
        return row[0] if row else None

    def search_lexical(
        self,
        query: str,
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        clauses = []
        params = []
        if path_filter:
            clauses.append("file_path LIKE %s")
            params.append(f"%{path_filter}%")
        if language_filter:
            clauses.append("language = %s")
            params.append(language_filter)

        # Score code-aware query terms rather than requiring a verbatim sentence.
        terms = list(SearchQuery.parse(query).terms[:32])
        if not terms or limit <= 0:
            conn.close()
            return []
        params.insert(0, terms)
        clauses.append("hits.score > 0")
        where_sql = " AND ".join(clauses)
        sql = f"""
            SELECT chunks.* FROM chunks
            CROSS JOIN LATERAL (
                SELECT sum(CASE
                    WHEN lower(chunks.symbol_name) = term THEN 12
                    WHEN strpos(lower(chunks.symbol_name), term) > 0 THEN 6
                    WHEN strpos(lower(chunks.file_path), term) > 0 THEN 3
                    WHEN strpos(lower(chunks.content), term) > 0 THEN 1
                    ELSE 0 END) AS score
                FROM unnest(%s::text[]) AS terms(term)
            ) AS hits
            WHERE {where_sql} ORDER BY hits.score DESC, chunk_id LIMIT %s
        """
        params.append(limit)

        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_chunk(r) for r in rows]

    def search_vector(
        self,
        query_embedding: List[float],
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        clauses = ["embedding IS NOT NULL"]
        emb_str = f"[{','.join(map(str, query_embedding))}]"
        params = [emb_str]

        if path_filter:
            clauses.append("file_path LIKE %s")
            params.append(f"%{path_filter}%")
        if language_filter:
            clauses.append("language = %s")
            params.append(language_filter)

        params.append(limit)
        where_sql = f"WHERE {' AND '.join(clauses)}"
        sql = f"""
        SELECT *, (embedding <=> %s::vector) AS distance
        FROM chunks
        {where_sql}
        ORDER BY distance ASC
        LIMIT %s
        """
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_chunk(r) for r in rows]

    def get_symbol_by_name(self, name: str) -> List[CodeSymbol]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM symbols WHERE name = %s", (name,))
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_symbol(r) for r in rows]

    def get_symbols_in_file(self, file_path: str) -> List[CodeSymbol]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM symbols WHERE file_path = %s", (file_path,))
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_symbol(r) for r in rows]

    def get_callers(self, target_symbol_name: str) -> List[CodeSymbol]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("SELECT * FROM symbols WHERE callees ? %s", (target_symbol_name,))
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_symbol(r) for r in rows]

    def get_related_tests(self, symbol_name: str) -> List[CodeSymbol]:
        import psycopg2
        from psycopg2.extras import RealDictCursor
        conn = psycopg2.connect(self.dsn)
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT * FROM symbols WHERE symbol_type = 'test' AND (code_content ILIKE %s OR callees ? %s)",
                (f"%{symbol_name}%", symbol_name)
            )
            rows = cur.fetchall()
        conn.close()
        return [self._row_to_symbol(r) for r in rows]

    def clear(self) -> None:
        import psycopg2
        conn = psycopg2.connect(self.dsn)
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE symbols, chunks, file_hashes;")
        conn.commit()
        conn.close()

    def _row_to_symbol(self, r: Any) -> CodeSymbol:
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
            imports=r["imports"] if isinstance(r["imports"], list) else json.loads(r["imports"] or "[]"),
            callees=r["callees"] if isinstance(r["callees"], list) else json.loads(r["callees"] or "[]"),
            metadata=r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"] or "{}"),
        )

    def _row_to_chunk(self, r: Any) -> CodeChunk:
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
            metadata=r["metadata"] if isinstance(r["metadata"], dict) else json.loads(r["metadata"] or "{}"),
        )
