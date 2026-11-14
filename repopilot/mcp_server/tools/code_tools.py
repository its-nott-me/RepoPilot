"""
Code inspection MCP tools: search_code, read_file, list_files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, Optional, List
from repopilot.retriever.hybrid_retriever import HybridRetriever
from repopilot.indexer.repo_scanner import RepoScanner
from repopilot.mcp_server.security import validate_safe_path, SecurityError


def search_code(
    retriever: HybridRetriever,
    query: str,
    path: Optional[str] = None,
    language: Optional[str] = None,
    limit: int = 10,
) -> Dict[str, Any]:
    """
    Search code repository using hybrid lexical (BM25) and vector retrieval.
    Returns matching symbols/chunks with exact file paths and line ranges.
    """
    results = retriever.retrieve(
        query=query,
        path_filter=path,
        language_filter=language,
        limit=limit,
    )

    formatted_candidates = []
    for c in results["candidates"]:
        formatted_candidates.append({
            "chunk_id": c.chunk_id,
            "file_path": c.file_path,
            "language": c.language,
            "symbol_name": c.symbol_name,
            "symbol_type": c.symbol_type.value if c.symbol_type else None,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "preview": c.content[:300] + ("..." if len(c.content) > 300 else ""),
        })

    return {
        "query": query,
        "scope": path or ".",
        "count": len(formatted_candidates),
        "candidates": formatted_candidates,
        "relationships": results.get("relationships", {}),

        # These describe retrieval, NOT exhaustive repository search.
        "search_type": "hybrid_retrieval",
        "exhaustive": False,
    }

def search_text(
    repo_root: Path,
    query: str,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Exhaustively search repository source files for a literal text query.

    Intended for existence/absence questions where top-k retrieval
    is insufficient.
    """
    query_lower = query.lower()

    if path:
        try:
            target = validate_safe_path(repo_root, path)
        except SecurityError as e:
            return {"error": str(e), "query": query}

        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = [
                p for p in target.rglob("*")
                if p.is_file()
            ]
        else:
            return {
                "error": f"Path '{path}' does not exist.",
                "query": query,
            }
    else:
        files = [
            p for p in repo_root.rglob("*")
            if p.is_file()
            and ".git" not in p.parts
            and "__pycache__" not in p.parts
        ]

    matches = []

    for file_path in files:
        try:
            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except (OSError, UnicodeError):
            continue

        if query_lower not in text.lower():
            continue

        relative = file_path.relative_to(repo_root).as_posix()

        for line_no, line in enumerate(text.splitlines(), start=1):
            if query_lower in line.lower():
                matches.append({
                    "file_path": relative,
                    "line": line_no,
                    "preview": line.strip()[:300],
                })

    return {
        "query": query,
        "scope": path or ".",
        "matches": matches,
        "match_count": len(matches),
        "files_matched": len({
            m["file_path"] for m in matches
        }),
        "exhaustive": True,
    }

def read_file(
    repo_root: Path,
    path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Inspect exact source text with line numbers (PRD Section 8 & Section 7 RAG Verification Rule).
    """
    try:
        safe_file = validate_safe_path(repo_root, path)
    except SecurityError as e:
        return {"error": str(e), "path": path}

    if not safe_file.exists() or not safe_file.is_file():
        return {"error": f"File '{path}' does not exist.", "path": path}

    try:
        with open(safe_file, "r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
    except Exception as e:
        return {"error": f"Failed to read file: {e}", "path": path}

    total_lines = len(lines)
    s_line = max(1, start_line if start_line is not None else 1)
    e_line = min(total_lines, end_line if end_line is not None else total_lines)

    if s_line > total_lines:
        return {
            "path": path,
            "start_line": s_line,
            "end_line": e_line,
            "total_lines": total_lines,
            "content": "",
            "numbered_content": "",
        }

    selected_lines = lines[s_line - 1 : e_line]
    numbered = [f"{s_line + idx}: {line.rstrip()}" for idx, line in enumerate(selected_lines)]

    return {
        "path": path,
        "start_line": s_line,
        "end_line": e_line,
        "total_lines": total_lines,
        "content": "".join(selected_lines),
        "numbered_content": "\n".join(numbered),
    }


def list_files(
    repo_root: Path,
    path: Optional[str] = None,
    depth: int = 4,
) -> Dict[str, Any]:
    """
    List repository files up to the requested depth, respecting ignores and file size constraints.
    """
    target_dir = repo_root
    if path:
        try:
            target_dir = validate_safe_path(repo_root, path)
        except SecurityError as e:
            return {"error": str(e)}

    scanner = RepoScanner(str(target_dir))
    files = scanner.list_all_tracked_files(depth=depth)
    return {
        "base_path": path or ".",
        "depth": depth,
        "count": len(files),
        "files": files,
    }
