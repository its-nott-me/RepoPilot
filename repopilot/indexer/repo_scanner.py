"""
Git repository scanner with file size and binary filtering.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Generator, Set
from repopilot.config import config


def is_binary_string(bytes_data: bytes) -> bool:
    """Check if byte data contains null bytes indicating a binary file."""
    if not bytes_data:
        return False
    if b"\x00" in bytes_data:
        return True
    text_characters = bytes(range(32, 127)) + b"\n\r\t\b"
    non_text = bytes_data.translate(None, text_characters)
    return len(non_text) / len(bytes_data) > 0.30


class RepoScanner:
    def __init__(
        self,
        repo_path: str,
        supported_extensions: List[str] = None,
        max_file_size: int = config.max_file_size_bytes,
        max_repo_size: int = config.max_repo_size_bytes,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.supported_extensions = set(supported_extensions or config.supported_extensions)
        self.max_file_size = max_file_size
        self.max_repo_size = max_repo_size
        self.ignored_dirs: Set[str] = {
            ".git", ".svn", ".hg", "node_modules", "__pycache__", ".pytest_cache",
            "venv", ".venv", "env", "build", "dist", ".idea", ".vscode", "target",
            ".repopilot"
        }

    def scan_files(self) -> Generator[Path, None, None]:
        total_size = 0
        for root, dirs, files in os.walk(self.repo_path):
            # Prune ignored directories in-place
            dirs[:] = [d for d in dirs if d not in self.ignored_dirs and not d.startswith(".git")]
            
            for file in files:
                file_path = Path(root) / file
                ext = file_path.suffix.lower()
                if ext not in self.supported_extensions:
                    continue

                try:
                    stat = file_path.stat()
                    file_size = stat.st_size
                    if file_size > self.max_file_size:
                        continue
                    total_size += file_size
                    if total_size > self.max_repo_size:
                        break

                    # Check for binary
                    with open(file_path, "rb") as f:
                        header = f.read(1024)
                        if is_binary_string(header):
                            continue

                    yield file_path
                except (OSError, PermissionError):
                    continue

    def list_all_tracked_files(self, depth: int = 10) -> List[str]:
        """Return relative paths of all relevant source and config files."""
        results = []
        repo_str = str(self.repo_path)
        for p in self.scan_files():
            rel = str(p.relative_to(self.repo_path)).replace("\\", "/")
            if rel.count("/") < depth:
                results.append(rel)
        return sorted(results)
