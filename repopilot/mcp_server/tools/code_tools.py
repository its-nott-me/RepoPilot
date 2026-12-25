"""
Code inspection MCP tools: search_code, read_file, list_files.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from repopilot.retriever.hybrid_retriever import HybridRetriever
from repopilot.query import SearchQuery, tokens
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
    plan = SearchQuery.parse(query)
    terms = set(plan.terms)
    for c in results["candidates"]:
        lines = c.content.splitlines()
        offset = 0
        if len(lines) > 5 and c.symbol_name not in plan.identifiers:
            # Reveal matching code even when it falls deep inside a class.
            # Prefer a branch or declaration over imports and generic comments.
            def relevance(i):
                line = lines[i].strip()
                score = len(terms.intersection(tokens(line)))
                if line.startswith(("if ", "elif ", "while ", "def ", "class ", "return ")):
                    score *= 1.5
                elif line.startswith(("import ", "from ")):
                    score *= 0.5
                return score

            offset = max(range(len(lines)), key=relevance)
            offset = max(0, offset - 1)
        preview = "\n".join(lines[offset:])
        formatted_candidates.append({
            "chunk_id": c.chunk_id,
            "file_path": c.file_path,
            "language": c.language,
            "symbol_name": c.symbol_name,
            "symbol_type": c.symbol_type.value if c.symbol_type else None,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "preview_start_line": c.start_line + offset,
            "preview": preview[:300] + ("..." if len(preview) > 300 else ""),
        })

    return {
        "query": query,
        "scope": path or ".",
        "count": len(formatted_candidates),
        "candidates": formatted_candidates,
        "related_lines": results.get("related_lines", {}),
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
    if not query.strip():
        return {"error": "A non-empty search term is required."}
    query_lower = query.lower()

    try:
        target = validate_safe_path(repo_root, path) if path else repo_root
    except SecurityError as exc:
        return {"error": str(exc), "query": query}
    if not target.exists():
        return {"error": f"Path '{path}' does not exist.", "query": query}

    skipped = 0
    scanner = RepoScanner(str(repo_root))
    ignored = scanner.ignored_dirs

    def on_error(error):
        nonlocal skipped
        skipped += 1

    def source_files():
        if target.is_file():
            yield target
            return
        for directory, dirs, files in os.walk(target, onerror=on_error):
            dirs[:] = [d for d in dirs if d not in ignored]
            for name in files:
                candidate = Path(directory) / name
                if name.startswith(".env") or name.startswith(".repopilot_index.db"):
                    continue
                if not candidate.is_symlink() and candidate.is_file():
                    yield candidate

    matches = []
    for file_path in source_files():
        try:
            text = file_path.read_text(
                encoding="utf-8",
                errors="ignore",
            )
        except (OSError, UnicodeError):
            skipped += 1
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
        "files_skipped": skipped,
        "exhaustive": skipped == 0,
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
