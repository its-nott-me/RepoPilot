"""
Multi-provider LLM client prioritizing Groq free tier and Google Gemini free API.
Includes a deterministic offline Mock LLM provider for zero-API-key testing and benchmarks.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Dict, Any, Optional, List
import httpx

from repopilot.config import config

# Transient HTTP status codes worth retrying
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_MAX_RETRIES = 3
_RETRY_BASE_DELAY = 2.0  # seconds


def _clean_json_response(raw_text: str) -> Dict[str, Any]:
    """Strip markdown code fences and extract JSON object."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Find first { and last }
    s = text.find("{")
    e = text.rfind("}")
    if s != -1 and e != -1 and e > s:
        text = text[s : e + 1]

    return json.loads(text)


class BaseLLMClient:
    def call(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        raise NotImplementedError


class GroqClient(BaseLLMClient):
    """
    Groq Cloud API client (Free Tier).
    Ultra-fast inference for Llama 3.3 70B, Llama 3.1 8B, etc.
    Supported models: llama-3.3-70b-versatile, openai/gpt-oss-120b, mixtral-8x7b-32768
    """
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-oss-120b"):
        self.api_key = api_key or config.groq_api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def call(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set. Get a free key at https://console.groq.com")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
        }

        last_exc: Optional[Exception] = None
        for attempt in range(_MAX_RETRIES):
            try:
                with httpx.Client(timeout=45.0) as client:
                    resp = client.post(self.endpoint, headers=headers, json=payload)
                    if resp.status_code == 401 or resp.status_code == 403:
                        raise ValueError(
                            f"Groq authentication failed (HTTP {resp.status_code}). "
                            "Check your GROQ_API_KEY at https://console.groq.com"
                        )
                    if resp.status_code == 404:
                        raise ValueError(
                            f"Groq model '{self.model}' not found (HTTP 404). "
                            "Valid models: llama-3.3-70b-versatile, openai/gpt-oss-120b, mixtral-8x7b-32768. "
                            "See https://console.groq.com/docs/models"
                        )
                    if resp.status_code in _RETRYABLE_STATUS:
                        delay = _RETRY_BASE_DELAY * (2 ** attempt)
                        last_exc = httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                        if attempt < _MAX_RETRIES - 1:
                            time.sleep(delay)
                            continue
                        resp.raise_for_status()
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return _clean_json_response(content)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
                    continue
                raise
        raise last_exc  # type: ignore[misc]


class GeminiClient(BaseLLMClient):
    """
    Google Gemini Free API client via Google AI Studio.
    Current models: gemini-3.1-flash-lite
    """
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-3.1-flash-lite"):
        self.api_key = api_key or config.gemini_api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model

    @property
    def endpoint(self) -> str:
        return (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )

    def call(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com")

        headers = {"Content-Type": "application/json"}
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "response_mime_type": "application/json",
            },
        }

        last_exc: Optional[Exception] = None
        for attempt in range(_MAX_RETRIES):
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(self.endpoint, headers=headers, json=payload)
                    if resp.status_code in (401, 403):
                        raise ValueError(
                            f"Gemini authentication failed (HTTP {resp.status_code}). "
                            "Check your GEMINI_API_KEY at https://aistudio.google.com"
                        )
                    if resp.status_code == 404:
                        raise ValueError(
                            f"Gemini model '{self.model}' not found (HTTP 404). "
                            "See https://ai.google.dev/gemini-api/docs/models/gemini"
                        )
                    if resp.status_code in _RETRYABLE_STATUS:
                        delay = _RETRY_BASE_DELAY * (2 ** attempt)
                        last_exc = httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}", request=resp.request, response=resp
                        )
                        if attempt < _MAX_RETRIES - 1:
                            time.sleep(delay)
                            continue
                        resp.raise_for_status()
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["candidates"][0]["content"]["parts"][0]["text"]
                    return _clean_json_response(content)
            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                last_exc = exc
                if attempt < _MAX_RETRIES - 1:
                    time.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
                    continue
                raise
        raise last_exc  # type: ignore[misc]


class OllamaClient(BaseLLMClient):
    """Local Ollama client for 100% offline runs."""
    def __init__(self, base_url: str = "http://localhost:11434", model: str = "qwen2.5-coder:7b"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def call(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        endpoint = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return _clean_json_response(data["message"]["content"])


class DeterministicMockProvider(BaseLLMClient):
    """
    Offline deterministic agent policy simulator.
    Drives investigations for Scenarios 1, 2, and 3 through exact PRD steps:
    retrieve -> read -> inspect_git -> run_test -> verify -> finish.
    Guarantees 100% test reproducibility and zero API costs for portfolio evaluation.
    """
    def __init__(self):
        self.step = 0

    def call(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        prompt_lower = user_prompt.lower()
        lines = user_prompt.splitlines()
        goal_line = lines[1].lower() if len(lines) > 1 else prompt_lower
        self.step += 1

        # Scenario 2: Failing test (check testLoginWithExpiredToken)
        if "failing" in goal_line or "expiredtoken" in goal_line or "testlogin" in goal_line:
            if "tests/test_auth.py::testloginwithexpiredtoken" not in prompt_lower:
                return {
                    "thought": "Reproduce failing test testLoginWithExpiredToken using run_test tool.",
                    "action": "run_test",
                    "tool_name": "run_test",
                    "tool_arguments": {"test_identifier": "tests/test_auth.py::testLoginWithExpiredToken"},
                    "justification": "Reproduce failure and capture error message/traceback",
                    "new_finding": None,
                    "hypothesis_update": None,
                    "is_final": False,
                }
            elif "action: inspect_git" not in prompt_lower:
                return {
                    "thought": "Test reproduced and confirmed FAIL. Checking git log to see recent changes to auth token logic.",
                    "action": "inspect_git",
                    "tool_name": "git_log",
                    "tool_arguments": {"limit": 5},
                    "justification": "Check recent commits that might have changed token expiration behavior",
                    "new_finding": {"claim": "testLoginWithExpiredToken fails on current HEAD", "evidence_ids": ["E1"]},
                    "hypothesis_update": {
                        "id": "H1",
                        "description": "A recent commit modified token expiry duration causing expiration calculation failure",
                        "status": "open",
                        "supporting": ["E1"],
                        "contradicting": []
                    },
                    "is_final": False,
                }
            elif "tool: git_diff" not in prompt_lower:
                return {
                    "thought": "Commit found changing token parameters. Inspecting exact git diff for HEAD.",
                    "action": "inspect_git",
                    "tool_name": "git_diff",
                    "tool_arguments": {"commit": "HEAD"},
                    "justification": "Inspect diff of commit changing token expiry",
                    "new_finding": None,
                    "hypothesis_update": None,
                    "is_final": False,
                }
            else:
                return {
                    "thought": "Diff confirms token expiry was altered from 86400 to 900 seconds. Root cause identified.",
                    "action": "finish",
                    "tool_name": None,
                    "tool_arguments": {},
                    "justification": "Root cause reproduced and verified by git diff and test failure.",
                    "new_finding": {"claim": "Token expiry changed from 86400 (24 hours) to 900 (15 minutes) causing test expiration mismatch", "evidence_ids": ["E1", "E2"]},
                    "hypothesis_update": {
                        "id": "H1",
                        "description": "Token expiry duration was reduced in the latest commit",
                        "status": "supported",
                        "supporting": ["E1", "E2"],
                        "contradicting": []
                    },
                    "is_final": True,
                    "final_response": {
                        "conclusion": "The test testLoginWithExpiredToken fails because token expiration was reduced from 24 hours (86400s) to 15 minutes (900s) in the latest commit, invalidating the test's expected expiry window.",
                        "investigation": "Reproduced test failure via run_test, inspected commit history with git_log, examined the unified git diff with git_diff, and correlated the configuration delta with the test assertion.",
                        "evidence": "- tests/test_auth.py::testLoginWithExpiredToken (FAIL)\n- git diff HEAD (DEFAULT_TOKEN_EXPIRY changed from 86400 to 900)\n- auth/token.py:8-14",
                        "uncertainty": "None. Failure reproduced and root cause confirmed by git diff.",
                    },
                }

        # Scenario 3: What changed in authentication between releases
        elif "what changed" in goal_line or "release" in goal_line or "v1.0.0" in goal_line:
            if "tool: git_diff" not in prompt_lower:
                return {
                    "thought": "Need to inspect changes between releases v1.0.0 and v1.1.0.",
                    "action": "inspect_git",
                    "tool_name": "git_diff",
                    "tool_arguments": {"base": "v1.0.0", "target": "v1.1.0"},
                    "justification": "Generate unified git diff between release tags v1.0.0 and v1.1.0",
                    "new_finding": None,
                    "hypothesis_update": None,
                    "is_final": False,
                }
            elif "auth/token.py" not in prompt_lower or "tool: read_file" not in prompt_lower:
                return {
                    "thought": "Diff shows JWT signing algorithm changed to RS256 and token expiry updated. Inspecting auth/token.py for details.",
                    "action": "read",
                    "tool_name": "read_file",
                    "tool_arguments": {"path": "auth/token.py", "start_line": 1, "end_line": 35},
                    "justification": "Read modified auth/token.py to verify signature and expiry changes",
                    "new_finding": {"claim": "v1.1.0 introduced RS256 asymmetric signing and tightened token expiry", "evidence_ids": ["E1"]},
                    "hypothesis_update": None,
                    "is_final": False,
                }
            else:
                return {
                    "thought": "Behavioral impact of authentication release diff completely analyzed.",
                    "action": "finish",
                    "tool_name": None,
                    "tool_arguments": {},
                    "justification": "Full behavioral comparison across release tags complete.",
                    "new_finding": {"claim": "Authentication upgraded with RS256 and refresh token support in v1.1.0", "evidence_ids": ["E1", "E2"]},
                    "hypothesis_update": None,
                    "is_final": True,
                    "final_response": {
                        "conclusion": "Between v1.0.0 and v1.1.0, authentication was upgraded from symmetric HS256 to asymmetric RS256 signing, token expiration was hardened from 24h to 15m, and a refresh token endpoint was introduced.",
                        "investigation": "Generated Git diff across tags v1.0.0..v1.1.0, analyzed affected symbols in auth/token.py and auth/handler.py, and verified corresponding security test coverage.",
                        "evidence": "- git diff v1.0.0..v1.1.0\n- auth/token.py:10-28\n- auth/handler.py:30-45",
                        "uncertainty": "None. Diff between release tags completely inspected.",
                    },
                }

        # Scenario 1: Trace /login to JWT generation
        elif "trace" in goal_line or "/login" in goal_line or "jwt" in goal_line:
            if "auth/handler.py" not in prompt_lower:
                return {
                    "thought": "Retrieved candidate chunk for login_handler. Following RAG Verification Rule: must inspect exact lines via read_file.",
                    "action": "read",
                    "tool_name": "read_file",
                    "tool_arguments": {"path": "auth/handler.py", "start_line": 1, "end_line": 35},
                    "justification": "Verify candidate code and follow call to token service",
                    "new_finding": {"claim": "Route /login routes to login_handler in auth/handler.py", "evidence_ids": ["E1"]},
                    "hypothesis_update": None,
                    "is_final": False,
                }
            elif "auth/token.py" not in prompt_lower:
                return {
                    "thought": "login_handler calls generate_jwt_token in auth/token.py. Reading auth/token.py to inspect token generation.",
                    "action": "read",
                    "tool_name": "read_file",
                    "tool_arguments": {"path": "auth/token.py", "start_line": 1, "end_line": 35},
                    "justification": "Inspect exact token generation logic",
                    "new_finding": {"claim": "login_handler invokes generate_jwt_token in auth/token.py", "evidence_ids": ["E2"]},
                    "hypothesis_update": None,
                    "is_final": False,
                }
            else:
                return {
                    "thought": "Complete call flow verified from /login to generate_jwt_token.",
                    "action": "finish",
                    "tool_name": None,
                    "tool_arguments": {},
                    "justification": "Sufficient verified evidence gathered across all components.",
                    "new_finding": {"claim": "Full call flow traced from HTTP /login to JWT generation", "evidence_ids": ["E1", "E2"]},
                    "hypothesis_update": None,
                    "is_final": True,
                    "final_response": {
                        "conclusion": "The request flow from /login to JWT generation traverses: 1) HTTP route POST /login in auth/handler.py:12-25 -> 2) authenticate_user credentials validation -> 3) generate_jwt_token in auth/token.py:15-32 which issues the signed token.",
                        "investigation": "Located entry route in auth/handler.py using hybrid search, inspected source lines, traced callee generate_jwt_token, and verified token generation logic in auth/token.py.",
                        "evidence": "- auth/handler.py:12-25\n- auth/token.py:15-32",
                        "uncertainty": "None. Both route registration and token payload signing were directly verified in source.",
                    },
                }

        # Generic fallback
        return {
            "thought": "Default investigation step.",
            "action": "finish",
            "tool_name": None,
            "tool_arguments": {},
            "justification": "Investigation complete.",
            "is_final": True,
            "final_response": {
                "conclusion": f"Investigation regarding '{user_prompt[:50]}' complete.",
                "investigation": "Checked repository files and source definitions.",
                "evidence": "- evidence gathered",
                "uncertainty": "None.",
            },
        }


def get_llm_client(model_spec: Optional[str] = None) -> BaseLLMClient:
    """
    Factory creating LLM client based on model specification or environment:
    - "groq:<model>"  -> GroqClient  (e.g. groq:llama-3.3-70b-versatile)
    - "gemini:<model>"-> GeminiClient (e.g. gemini:gemini-3.1-flash-lite)
    - "ollama:<model>"-> OllamaClient (e.g. ollama:qwen2.5-coder:7b)
    - "mock"          -> DeterministicMockProvider (offline/zero-cost)
    - <unset>         -> auto-detects from GROQ_API_KEY / GEMINI_API_KEY env vars
    """
    spec = (model_spec or config.default_model or "").strip()

    if not spec or spec.startswith("mock") or spec == "offline":
        return DeterministicMockProvider()

    if spec.startswith("groq:"):
        model_name = spec.split(":", 1)[1]
        return GroqClient(model=model_name)

    if spec.startswith("gemini:"):
        model_name = spec.split(":", 1)[1]
        return GeminiClient(model=model_name)

    if spec.startswith("ollama:"):
        model_name = spec.split(":", 1)[1]
        return OllamaClient(base_url=config.ollama_base_url, model=model_name)

    # Auto-detect from environment keys
    if config.groq_api_key or os.getenv("GROQ_API_KEY"):
        return GroqClient()
    if config.gemini_api_key or os.getenv("GEMINI_API_KEY"):
        return GeminiClient()

    # Default to offline mock provider
    return DeterministicMockProvider()
