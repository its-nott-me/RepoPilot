"""
Security sandbox and validation rules for RepoPilot MCP tools.
Enforces read-only safety, path traversal prevention, and strict command allowlisting (PRD Section 8 & 14).
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Tuple, Optional
from repopilot.config import config


class SecurityError(Exception):
    pass


def validate_safe_path(repo_root: Path, relative_or_absolute_path: str) -> Path:
    """
    Ensure the path stays strictly within the repository root to prevent path traversal attacks.
    """
    try:
        resolved_path = (repo_root / relative_or_absolute_path).resolve()
    except Exception as e:
        raise SecurityError(f"Invalid path: {relative_or_absolute_path}")

    # Check if resolved_path is relative to repo_root
    try:
        resolved_path.relative_to(repo_root.resolve())
    except ValueError:
        raise SecurityError(f"Access denied: Path '{relative_or_absolute_path}' escapes repository boundary.")

    return resolved_path


def validate_command_allowlist(command_str: str, category: str) -> Tuple[bool, Optional[str]]:
    """
    Validates that a command strictly matches the approved categories (PRD Section 8):
    'build', 'test', 'lint', 'type-check'.
    Rejects chained commands (&&, ||, ;, |), backticks, redirections, and unapproved binaries.
    """
    if category not in ["build", "test", "lint", "type-check"]:
        return False, f"Invalid category '{category}'. Must be one of: build, test, lint, type-check."

    # Prevent shell injection operators
    forbidden_operators = [";", "&&", "||", "|", "`", "$", ">", "<", "\n", "\r"]
    for op in forbidden_operators:
        if op in command_str:
            return False, f"Security violation: Command chaining/redirection operator '{op}' is prohibited."

    cmd_stripped = command_str.strip()
    
    # Check if command matches any allowed prefix
    matched = False
    for prefix in config.allowed_command_prefixes:
        if cmd_stripped == prefix or cmd_stripped.startswith(prefix + " "):
            matched = True
            break

    if not matched:
        return False, f"Command '{command_str}' is not in the approved allowlist for category '{category}'."

    return True, None
