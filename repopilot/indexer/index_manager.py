"""
Resumable repository indexing orchestrator.
Extracts AST symbols, generates semantic chunks and embeddings, and persists to store.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Any, List
from repopilot.config import config
from repopilot.parsing.tree_sitter_parser import CodeParser
from repopilot.parsing.models import CodeSymbol, CodeChunk, SymbolType
from repopilot.storage.base import BaseCodeStore
from repopilot.storage.sqlite_store import SQLiteCodeStore
from repopilot.storage.postgres_store import PostgresCodeStore
from repopilot.indexer.repo_scanner import RepoScanner
from repopilot.indexer.embedding import get_embedding_generator, BaseEmbeddingGenerator


def get_file_content_hash(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class IndexManager:
    def __init__(
        self,
        repo_path: str,
        store: BaseCodeStore = None,
        embedding_gen: BaseEmbeddingGenerator = None,
    ):
        self.repo_path = Path(repo_path).resolve()
        if store is not None:
            self.store = store
        elif config.storage_mode == "postgres":
            dsn = f"postgresql://{config.postgres_user}:{config.postgres_password}@{config.postgres_host}:{config.postgres_port}/{config.postgres_db}"
            self.store = PostgresCodeStore(dsn)
        else:
            db_path = str(self.repo_path / config.sqlite_db_name)
            self.store = SQLiteCodeStore(db_path)

        self.embedding_gen = embedding_gen or get_embedding_generator()
        self.parser = CodeParser()
        self.scanner = RepoScanner(str(self.repo_path))

    def index_repository(self, force: bool = False) -> Dict[str, Any]:
        """Indexes all supported source files in the repository. Skips unchanged files."""
        if force:
            self.store.clear()

        files_scanned = 0
        files_indexed = 0
        symbols_indexed = 0
        chunks_indexed = 0

        for file_path in self.scanner.scan_files():
            files_scanned += 1
            rel_path = str(file_path.relative_to(self.repo_path)).replace("\\", "/")
            curr_hash = f"{self.embedding_gen.model_id}:{get_file_content_hash(file_path)}"

            if not force:
                saved_hash = self.store.get_file_hash(rel_path)
                if saved_hash == curr_hash:
                    continue  # Unchanged file

            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read()
            except Exception:
                continue

            symbols = self.parser.parse_file(rel_path, content)
            symbols_indexed += len(symbols)

            # Generate chunks from symbols
            chunks = self._create_chunks(rel_path, content, symbols)
            if chunks:
                texts = [f"{c.symbol_name or ''}\n{c.content}" for c in chunks]
                embeddings = self.embedding_gen.generate_embeddings(texts)
                for chunk, emb in zip(chunks, embeddings, strict=True):
                    chunk.metadata["embedding_model"] = self.embedding_gen.model_id
                    chunk.embedding = emb
                self.store.save_chunks(chunks)
                chunks_indexed += len(chunks)

            # Publish the skip marker only after embeddings and chunks were saved.
            self.store.save_symbols(symbols, curr_hash)
            files_indexed += 1

        return {
            "repository": str(self.repo_path),
            "files_scanned": files_scanned,
            "files_indexed": files_indexed,
            "symbols_indexed": symbols_indexed,
            "chunks_indexed": chunks_indexed,
        }

    def _create_chunks(self, file_path: str, content: str, symbols: List[CodeSymbol]) -> List[CodeChunk]:
        chunks: List[CodeChunk] = []
        ext = Path(file_path).suffix.lower()
        language = symbols[0].language if symbols else "text"

        if not symbols or (len(symbols) == 1 and symbols[0].symbol_type == SymbolType.MODULE):
            # Chunk by lines if no discrete symbols found
            lines = content.splitlines()
            step = 60
            for i in range(0, max(len(lines), 1), step):
                chunk_lines = lines[i : i + step]
                chunk_text = "\n".join(chunk_lines)
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{file_path}::{i+1}_{i+len(chunk_lines)}",
                        file_path=file_path,
                        language=language,
                        start_line=i + 1,
                        end_line=i + len(chunk_lines),
                        content=chunk_text,
                    )
                )
            return chunks

        for sym in symbols:
            # Skip module container chunk if it covers the entire file
            if sym.symbol_type == SymbolType.MODULE:
                continue

            # If symbol is very large (> 120 lines), split into smaller chunks
            sym_lines = sym.code_content.splitlines()
            if len(sym_lines) > 120:
                step = 80
                for idx in range(0, len(sym_lines), step):
                    sub_lines = sym_lines[idx : idx + step]
                    sub_start = sym.start_line + idx
                    sub_end = sub_start + len(sub_lines) - 1
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{sym.id}::part_{idx // step}",
                            file_path=file_path,
                            language=language,
                            symbol_id=sym.id,
                            symbol_name=sym.name,
                            symbol_type=sym.symbol_type,
                            start_line=sub_start,
                            end_line=sub_end,
                            content="\n".join(sub_lines),
                            metadata={"docstring": sym.docstring, "callees": sym.callees},
                        )
                    )
            else:
                chunks.append(
                    CodeChunk(
                        chunk_id=sym.id,
                        file_path=file_path,
                        language=language,
                        symbol_id=sym.id,
                        symbol_name=sym.name,
                        symbol_type=sym.symbol_type,
                        start_line=sym.start_line,
                        end_line=sym.end_line,
                        content=sym.code_content,
                        metadata={"docstring": sym.docstring, "callees": sym.callees},
                    )
                )

        return chunks
