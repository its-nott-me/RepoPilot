"""
Configuration settings for RepoPilot.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load local .env if available
load_dotenv()


class RepoPilotConfig(BaseModel):
    # Storage settings
    storage_mode: str = Field(default_factory=lambda: os.getenv("REPOPILOT_STORAGE_MODE", "sqlite"))
    sqlite_db_name: str = ".repopilot_index.db"
    embedding_model: str = Field(default_factory=lambda: os.getenv("REPOPILOT_EMBEDDING_MODEL", "default"))
    
    # Postgres settings
    postgres_host: str = Field(default_factory=lambda: os.getenv("POSTGRES_HOST", "localhost"))
    postgres_port: int = Field(default_factory=lambda: int(os.getenv("POSTGRES_PORT", "5432")))
    postgres_db: str = Field(default_factory=lambda: os.getenv("POSTGRES_DB", "repopilot"))
    postgres_user: str = Field(default_factory=lambda: os.getenv("POSTGRES_USER", "postgres"))
    postgres_password: str = Field(default_factory=lambda: os.getenv("POSTGRES_PASSWORD", "postgres"))

    # File size limits (PRD Section 3)
    max_repo_size_bytes: int = 2 * 1024 * 1024 * 1024  # 2 GB
    max_file_size_bytes: int = 5 * 1024 * 1024  # 5 MB
    
    # Supported file extensions
    supported_extensions: List[str] = [
        ".py", ".pyw",
        ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs",
        ".java",
        ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hxx",
    ]

    # Investigation Limits (PRD Section 10)
    max_iterations: int = Field(default_factory=lambda: int(os.getenv("REPOPILOT_MAX_ITERATIONS", "20")))
    max_tool_calls: int = Field(default_factory=lambda: int(os.getenv("REPOPILOT_MAX_TOOL_CALLS", "40")))
    max_exec_time_seconds: int = Field(default_factory=lambda: int(os.getenv("REPOPILOT_MAX_EXEC_TIME_SEC", "300"))) # 5 min

    # LLM Settings (Free Groq & Gemini prioritized)
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: str = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    
    # Default model: e.g. "groq:openai/gpt-oss-120b", "gemini:gemini-3.1-flash-lite", "mock"
    default_model: str = Field(default_factory=lambda: os.getenv("REPOPILOT_MODEL", "groq:openai/gpt-oss-120b"))

    # Command Execution Allowlist (PRD Section 8, Section 14)
    # Categories: build, test, lint, type-check
    allowed_command_prefixes: List[str] = [
        # test
        "pytest", "python -m pytest", "python -m unittest", "npm test", "yarn test", "pnpm test", "mvn test", "gradle test", "ctest",
        # build
        "npm run build", "yarn build", "pnpm build", "mvn compile", "mvn package", "gradle build", "cmake --build", "make",
        # lint
        "flake8", "ruff check", "eslint", "pylint",
        # type-check
        "mypy", "pyright", "tsc --noEmit", "npm run typecheck", "yarn typecheck"
    ]


config = RepoPilotConfig()
