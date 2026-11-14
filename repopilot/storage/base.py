"""
Abstract interface for RepoPilot code and symbol storage.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from repopilot.parsing.models import CodeSymbol, CodeChunk


class BaseCodeStore(ABC):
    @abstractmethod
    def initialize(self) -> None:
        """Initialize database schema, tables, and vector extensions."""
        pass

    @abstractmethod
    def save_symbols(self, symbols: List[CodeSymbol], file_hash: str) -> None:
        """Store code symbols and associate them with a file hash."""
        pass

    @abstractmethod
    def save_chunks(self, chunks: List[CodeChunk]) -> None:
        """Store chunked code units with optional vector embeddings."""
        pass

    @abstractmethod
    def get_file_hash(self, file_path: str) -> Optional[str]:
        """Get the cached content hash for a file to support resumability."""
        pass

    @abstractmethod
    def search_lexical(
        self,
        query: str,
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        """Perform exact / BM25 lexical search for identifiers and symbols."""
        pass

    @abstractmethod
    def search_vector(
        self,
        query_embedding: List[float],
        path_filter: Optional[str] = None,
        language_filter: Optional[str] = None,
        limit: int = 10,
    ) -> List[CodeChunk]:
        """Perform cosine vector semantic search."""
        pass

    @abstractmethod
    def get_symbol_by_name(self, name: str) -> List[CodeSymbol]:
        """Retrieve symbol definitions by name."""
        pass

    @abstractmethod
    def get_symbols_in_file(self, file_path: str) -> List[CodeSymbol]:
        """Retrieve all symbols in a specific file."""
        pass

    @abstractmethod
    def get_callers(self, target_symbol_name: str) -> List[CodeSymbol]:
        """Find functions/methods that call the target symbol."""
        pass

    @abstractmethod
    def get_related_tests(self, symbol_name: str) -> List[CodeSymbol]:
        """Find tests that reference the symbol."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all indexed data."""
        pass

    def close(self) -> None:
        """Close database connection."""
        pass
