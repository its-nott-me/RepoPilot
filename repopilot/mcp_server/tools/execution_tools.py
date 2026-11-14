"""
Execution MCP tools: run_test and run_command.
Enforces process timeouts, output capture, working-tree safety, and strict allowlists (PRD Section 8 & 14).
"""
from __future__ import annotations

import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional
from repopilot.mcp_server.security import validate_command_allowlist, SecurityError


def _get_git_status(repo_root: Path) -> str:
    """Returns working tree status to check if any tracked files were modified."""
    try:
        res = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return res.stdout.strip()
    except Exception:
        return ""


def run_test(
    repo_root: Path,
    test_identifier: str,
    timeout_seconds: int = 30,
) -> Dict[str, Any]:
    """
    Execute a targeted test runner in the repository.
    Supports pytest test identifiers (e.g. tests/test_auth.py::testLoginWithExpiredToken).
    """
    before_status = _get_git_status(repo_root)
    start_time = time.time()

    # Determine test runner based on repo layout
    # Default to python -m pytest
    cmd = [sys.executable, "-m", "pytest", test_identifier, "-v", "--no-header"]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=min(timeout_seconds, 60),
            check=False,
        )
        duration = round(time.time() - start_time, 3)
        stdout = proc.stdout
        stderr = proc.stderr
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        duration = round(time.time() - start_time, 3)
        return {
            "test_identifier": test_identifier,
            "exit_code": -1,
            "status": "TIMEOUT",
            "stdout": "",
            "stderr": f"Test execution timed out after {timeout_seconds} seconds.",
            "duration": duration,
        }
    except Exception as e:
        duration = round(time.time() - start_time, 3)
        return {
            "test_identifier": test_identifier,
            "exit_code": -1,
            "status": "ERROR",
            "stdout": "",
            "stderr": str(e),
            "duration": duration,
        }

    # Verify working tree protection
    after_status = _get_git_status(repo_root)
    tree_modified = before_status != after_status

    return {
        "test_identifier": test_identifier,
        "exit_code": exit_code,
        "status": "PASS" if exit_code == 0 else "FAIL",
        "stdout": stdout[:10000],
        "stderr": stderr[:5000],
        "duration": duration,
        "working_tree_modified": tree_modified,
    }


def run_command(
    repo_root: Path,
    command: str,
    category: str,
    timeout_seconds: int = 30,
) -> Dict[str, Any]:
    """
    Execute an approved command within the allowlist categories:
    'build', 'test', 'lint', 'type-check'.
    Rejects arbitrary shell commands.
    """
    is_valid, err_msg = validate_command_allowlist(command, category)
    if not is_valid:
        return {
            "command": command,
            "category": category,
            "exit_code": -1,
            "status": "REJECTED",
            "error": err_msg,
        }

    before_status = _get_git_status(repo_root)
    start_time = time.time()

    try:
        # Use shell=False with split args for security
        import shlex
        args = shlex.split(command, posix=False)
        proc = subprocess.run(
            args,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=min(timeout_seconds, 60),
            check=False,
        )
        duration = round(time.time() - start_time, 3)
        stdout = proc.stdout
        stderr = proc.stderr
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        duration = round(time.time() - start_time, 3)
        return {
            "command": command,
            "category": category,
            "exit_code": -1,
            "status": "TIMEOUT",
            "stdout": "",
            "stderr": f"Command execution timed out after {timeout_seconds} seconds.",
            "duration": duration,
        }
    except Exception as e:
        duration = round(time.time() - start_time, 3)
        return {
            "command": command,
            "category": category,
            "exit_code": -1,
            "status": "ERROR",
            "stdout": "",
            "stderr": str(e),
            "duration": duration,
        }

    after_status = _get_git_status(repo_root)
    tree_modified = before_status != after_status

    return {
        "command": command,
        "category": category,
        "exit_code": exit_code,
        "status": "SUCCESS" if exit_code == 0 else "FAIL",
        "stdout": stdout[:10000],
        "stderr": stderr[:5000],
        "duration": duration,
        "working_tree_modified": tree_modified,
    }
