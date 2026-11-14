"""
Data models for code AST symbols, chunks, and relationships.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SymbolType(str, Enum):
    FUNCTION = "function"
    METHOD = "method"
    CLASS = "class"
    INTERFACE = "interface"
    STRUCT = "struct"
    ENUM = "enum"
    MODULE = "module"
    ROUTE = "route"
    TEST = "test"
    DOC = "documentation"
    VARIABLE = "variable"
    UNKNOWN = "unknown"


class CodeSymbol(BaseModel):
    id: str  # Unique symbol identifier: e.g. path::parent::name
    file_path: str
    language: str
    name: str
    symbol_type: SymbolType
    start_line: int
    end_line: int
    parent_symbol: Optional[str] = None
    code_content: str
    docstring: Optional[str] = None
    imports: List[str] = Field(default_factory=list)
    exported: bool = False
    callees: List[str] = Field(default_factory=list)
    signature: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CodeChunk(BaseModel):
    chunk_id: str
    file_path: str
    language: str
    symbol_id: Optional[str] = None
    symbol_name: Optional[str] = None
    symbol_type: Optional[SymbolType] = None
    start_line: int
    end_line: int
    content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
