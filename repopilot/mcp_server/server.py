"""
Model Context Protocol (MCP) server exposing RepoPilot code investigation tools.
Supports both standard MCP protocol stdio serving and direct in-process tool dispatch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional
from mcp.server.mcpserver import MCPServer

from repopilot.config import config
from repopilot.retriever.hybrid_retriever import HybridRetriever
from repopilot.storage.sqlite_store import SQLiteCodeStore
from repopilot.storage.postgres_store import PostgresCodeStore
from repopilot.mcp_server.tools.code_tools import search_code, search_text, read_file, list_files
from repopilot.mcp_server.tools.git_tools import git_log, git_diff
from repopilot.mcp_server.tools.execution_tools import run_test, run_command


def create_mcp_server(repo_path: str) -> MCPServer:
    """Instantiate and configure the official MCP Server for the repository."""
    repo_root = Path(repo_path).resolve()
    
    # Initialize storage & retriever
    if config.storage_mode == "postgres":
        dsn = f"postgresql://{config.postgres_user}:{config.postgres_password}@{config.postgres_host}:{config.postgres_port}/{config.postgres_db}"
        store = PostgresCodeStore(dsn)
    else:
        db_path = str(repo_root / config.sqlite_db_name)
        store = SQLiteCodeStore(db_path)

    retriever = HybridRetriever(store)
    server = MCPServer(name="RepoPilot")

    @server.tool()
    def mcp_search_code(query: str, path: Optional[str] = None, language: Optional[str] = None, limit: int = 10) -> str:
        """Search code repository using hybrid lexical (BM25) and vector retrieval."""
        res = search_code(retriever, query=query, path=path, language=language, limit=limit)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_search_text(
        query: str,
        path: Optional[str] = None,
    ) -> str:
        """Exhaustively search repository text for a literal query."""
        res = search_text(
            repo_root,
            query=query,
            path=path,
        )
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_read_file(path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> str:
        """Read exact source lines from a repository file."""
        res = read_file(repo_root, path=path, start_line=start_line, end_line=end_line)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_list_files(path: Optional[str] = None, depth: int = 4) -> str:
        """List repository files and directory tree."""
        res = list_files(repo_root, path=path, depth=depth)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_git_log(path: Optional[str] = None, limit: int = 10, since: Optional[str] = None, until: Optional[str] = None) -> str:
        """Inspect Git commit history."""
        res = git_log(repo_root, path=path, limit=limit, since=since, until=until)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_git_diff(commit: Optional[str] = None, base: Optional[str] = None, target: Optional[str] = None, path: Optional[str] = None) -> str:
        """Inspect exact Git diff between commits or revisions."""
        res = git_diff(repo_root, commit=commit, base=base, target=target, path=path)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_run_test(test_identifier: str, timeout_seconds: int = 30) -> str:
        """Execute a targeted test runner (pytest)."""
        res = run_test(repo_root, test_identifier=test_identifier, timeout_seconds=timeout_seconds)
        return json.dumps(res, indent=2)

    @server.tool()
    def mcp_run_command(command: str, category: str, timeout_seconds: int = 30) -> str:
        """Execute an allowlisted command in category 'build', 'test', 'lint', or 'type-check'."""
        res = run_command(repo_root, command=command, category=category, timeout_seconds=timeout_seconds)
        return json.dumps(res, indent=2)

    return server


class ToolExecutor:
    """In-process tool executor used directly by the RepoPilot agent for zero-latency execution."""
    def __init__(self, repo_path: str, store=None):
        self.repo_root = Path(repo_path).resolve()
        if store is not None:
            self.store = store
        elif config.storage_mode == "postgres":
            dsn = f"postgresql://{config.postgres_user}:{config.postgres_password}@{config.postgres_host}:{config.postgres_port}/{config.postgres_db}"
            self.store = PostgresCodeStore(dsn)
        else:
            db_path = str(self.repo_root / config.sqlite_db_name)
            self.store = SQLiteCodeStore(db_path)

        self.retriever = HybridRetriever(self.store)

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch tool call to exact implementation."""
        if tool_name == "search_code":
            return search_code(
                self.retriever,
                query=arguments.get("query", ""),
                path=arguments.get("path"),
                language=arguments.get("language"),
                limit=arguments.get("limit", 10),
            )
        elif tool_name == "read_file":
            return read_file(
                self.repo_root,
                path=arguments.get("path", ""),
                start_line=arguments.get("start_line"),
                end_line=arguments.get("end_line"),
            )
        elif tool_name == "list_files":
            return list_files(
                self.repo_root,
                path=arguments.get("path"),
                depth=arguments.get("depth", 4),
            )
        elif tool_name == "git_log":
            return git_log(
                self.repo_root,
                path=arguments.get("path"),
                limit=arguments.get("limit", 10),
                since=arguments.get("since"),
                until=arguments.get("until"),
            )
        elif tool_name == "git_diff":
            return git_diff(
                self.repo_root,
                commit=arguments.get("commit"),
                base=arguments.get("base"),
                target=arguments.get("target"),
                path=arguments.get("path"),
            )
        elif tool_name == "run_test":
            return run_test(
                self.repo_root,
                test_identifier=arguments.get("test_identifier", ""),
                timeout_seconds=arguments.get("timeout_seconds", 30),
            )
        elif tool_name == "run_command":
            return run_command(
                self.repo_root,
                command=arguments.get("command", ""),
                category=arguments.get("category", ""),
                timeout_seconds=arguments.get("timeout_seconds", 30),
            )
        elif tool_name == "search_text":
            return search_text(
                self.repo_root,
                query=arguments.get("query", ""),
                path=arguments.get("path"),
            )
        else:
            return {"error": f"Unknown tool '{tool_name}'."}
