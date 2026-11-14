"""
Git inspection MCP tools: git_log, git_diff.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, List
from repopilot.mcp_server.security import validate_safe_path, SecurityError


def git_log(
    repo_root: Path,
    path: Optional[str] = None,
    limit: int = 10,
    since: Optional[str] = None,
    until: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Query Git commit history. Returns commit hash, author, date, and commit message.
    """
    cmd = ["git", "log", f"-n{max(1, limit)}", "--pretty=format:%H%x09%an%x09%ad%x09%s"]
    if since:
        cmd.append(f"--since={since}")
    if until:
        cmd.append(f"--until={until}")
    if path:
        try:
            validate_safe_path(repo_root, path)
            cmd.extend(["--", path])
        except SecurityError as e:
            return {"error": str(e)}

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Git log command timed out."}
    except Exception as e:
        return {"error": f"Failed to run git log: {e}"}

    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or "Git log failed", "exit_code": proc.returncode}

    commits: List[Dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 4:
            commits.append({
                "commit": parts[0],
                "author": parts[1],
                "date": parts[2],
                "message": parts[3],
            })

    return {
        "count": len(commits),
        "commits": commits,
    }


def git_diff(
    repo_root: Path,
    commit: Optional[str] = None,
    base: Optional[str] = None,
    target: Optional[str] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Compute exact unified Git diff. Supports inspecting a specific commit,
    comparing two revisions/tags/branches, or inspecting uncommitted changes.
    """
    cmd = ["git", "diff"]
    if commit:
        # Diff of a specific commit: git diff commit^! or git show
        cmd = ["git", "show", "--format=format:", commit]
    elif base and target:
        cmd = ["git", "diff", f"{base}..{target}"]
    elif base:
        cmd = ["git", "diff", base]

    if path:
        try:
            validate_safe_path(repo_root, path)
            cmd.extend(["--", path])
        except SecurityError as e:
            return {"error": str(e)}

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"error": "Git diff command timed out."}
    except Exception as e:
        return {"error": f"Failed to run git diff: {e}"}

    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or "Git diff failed", "exit_code": proc.returncode}

    diff_text = proc.stdout
    # Limit output length to prevent context explosion
    truncated = False
    if len(diff_text) > 20000:
        diff_text = diff_text[:20000] + "\n...[Diff truncated: exceeded 20,000 chars]..."
        truncated = True

    return {
        "diff": diff_text,
        "truncated": truncated,
        "length": len(diff_text),
    }
