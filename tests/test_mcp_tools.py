"""
Unit tests for all 7 MCP tools and security sandbox.
"""
from pathlib import Path
from demo_repo.setup_demo_repo import create_demo_repository
from repopilot.indexer.index_manager import IndexManager
from repopilot.mcp_server.server import ToolExecutor
from repopilot.mcp_server.security import validate_command_allowlist, validate_safe_path, SecurityError
import pytest


@pytest.fixture(scope="module")
def demo_fixture(tmp_path_factory):
    p = create_demo_repository(str(tmp_path_factory.mktemp("git") / "test_mcp_repo"))
    manager = IndexManager(str(p))
    manager.index_repository(force=True)
    return p


def test_code_tools(demo_fixture):
    executor = ToolExecutor(str(demo_fixture))

    # 1. list_files
    files_res = executor.execute("list_files", {"depth": 3})
    assert files_res["count"] >= 3
    assert any("auth/token.py" in f for f in files_res["files"])

    # 2. read_file
    read_res = executor.execute("read_file", {"path": "auth/token.py", "start_line": 1, "end_line": 10})
    assert "numbered_content" in read_res
    assert "1: " in read_res["numbered_content"]

    # 3. search_code
    search_res = executor.execute("search_code", {"query": "generate_jwt_token"})
    assert search_res["count"] >= 1
    assert any("generate_jwt_token" in str(c) for c in search_res["candidates"])


def test_git_tools(demo_fixture):
    executor = ToolExecutor(str(demo_fixture))

    # 4. git_log
    log_res = executor.execute("git_log", {"limit": 5})
    assert log_res["count"] >= 3
    assert any("v1.0.0" in c["message"] or "v1.1.0" in c["message"] for c in log_res["commits"])

    # 5. git_diff
    diff_res = executor.execute("git_diff", {"base": "v1.0.0", "target": "v1.1.0"})
    assert "diff" in diff_res
    assert "RS256" in diff_res["diff"]


def test_execution_tools(demo_fixture):
    executor = ToolExecutor(str(demo_fixture))

    # 6. run_test (targeted failing test)
    test_res = executor.execute("run_test", {"test_identifier": "tests/test_auth.py::testLoginWithExpiredToken"})
    assert test_res["status"] == "FAIL"
    assert "AssertionError" in test_res["stdout"] or "AssertionError" in test_res["stderr"]

    # 7. run_command - allowlisted category & command
    cmd_pass = executor.execute("run_command", {"command": "python -m pytest tests/test_auth.py::test_login_flow", "category": "test"})
    assert cmd_pass["status"] == "SUCCESS"

    # run_command - rejection of arbitrary shell injection
    cmd_reject = executor.execute("run_command", {"command": "rm -rf /", "category": "build"})
    assert cmd_reject["status"] == "REJECTED"

    cmd_reject_chain = executor.execute("run_command", {"command": "pytest && ls", "category": "test"})
    assert cmd_reject_chain["status"] == "REJECTED"


def test_generated_artifacts_are_ignored(demo_fixture):
    import subprocess

    artifacts = [
        ".repopilot_index.db", ".repopilot_index.db-wal", ".repopilot_index.db-shm",
        "auth/__pycache__/handler.pyc", "tests/test_auth.pyc", ".pytest_cache/v/cache/nodeids",
    ]
    ignored = subprocess.check_output(
        ["git", "check-ignore", "--", *artifacts], cwd=demo_fixture, text=True
    )
    assert set(ignored.splitlines()) == set(artifacts)
    assert not subprocess.check_output(["git", "status", "--porcelain"], cwd=demo_fixture)


def test_path_traversal_protection(demo_fixture):
    with pytest.raises(SecurityError):
        validate_safe_path(demo_fixture, "../../outside_file.txt")
