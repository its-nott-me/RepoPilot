"""Decision policy and loop-prevention engine.

The policy is deliberately strict about tool calls and investigation completion:
- executable tools must satisfy their argument contracts;
- duplicate searches are blocked when existing RAG candidates are available;
- a trace investigation cannot finish until its requested endpoint/layer
  coverage is backed by verified source evidence.
"""
from __future__ import annotations
from repopilot.agent import state

import json
from typing import Tuple, Optional, Dict, Any, List, Set

from repopilot.config import config
from repopilot.agent.state import InvestigationState, EvidenceType


VALID_ACTIONS = {
    "retrieve",
    "read",
    "inspect_git",
    "run_test",
    "run_command",
    "formulate_hypothesis",
    "verify_hypothesis",
    "finish",
}

TOOL_REQUIRED_ARGS: Dict[str, List[str]] = {
    "search_code": ["query"],
    "search_text": ["query"],
    "read_file": ["path"],
    "run_test": ["test_identifier"],
    "run_command": ["command"],
}

ACTION_TOOL_NAMES = {
    "retrieve": {"search_code", "search_text", "read_file", "list_files"},
    "read": {"read_file"},
    "inspect_git": {"git_log", "git_diff"},
    "run_test": {"run_test"},
    "run_command": {"run_command"},
}

ACTIONS_WITHOUT_TOOLS = {
    "finish",
    "formulate_hypothesis",
    "verify_hypothesis",
}


class DecisionPolicy:
    def __init__(
        self,
        max_iterations: int = config.max_iterations,
        max_tool_calls: int = config.max_tool_calls,
        max_exec_time_seconds: int = config.max_exec_time_seconds,
    ):
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.max_exec_time_seconds = max_exec_time_seconds
        self._action_history: List[str] = []

    def check_limits(self, state: InvestigationState) -> Tuple[bool, Optional[str]]:
        """Check whether investigation limits have been reached."""
        if state.iteration_count >= self.max_iterations:
            return True, f"Maximum iteration limit ({self.max_iterations}) reached."
        if len(state.tools_used) >= self.max_tool_calls:
            return True, f"Maximum tool calls limit ({self.max_tool_calls}) reached."
        if state.total_execution_time_sec >= self.max_exec_time_seconds:
            return True, (
                "Maximum command execution time "
                f"({self.max_exec_time_seconds}s) exceeded."
            )
        return False, None

    @staticmethod
    def _tool_signature(tool_name: str, tool_arguments: Dict[str, Any]) -> str:
        return f"{tool_name}::{json.dumps(tool_arguments, sort_keys=True, default=str)}"

    @staticmethod
    def _is_non_empty(value: Any) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        return True

    def validate_tool_arguments(
        self,
        tool_name: Optional[str],
        tool_arguments: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Optional[str]]:
        """Validate the minimum argument contract for an MCP tool."""
        if not tool_name or tool_name == "null":
            return True, None

        if not isinstance(tool_arguments, dict):
            return False, f"Tool '{tool_name}' arguments must be a JSON object."

        for arg_name in TOOL_REQUIRED_ARGS.get(tool_name, []):
            if not self._is_non_empty(tool_arguments.get(arg_name)):
                return False, (
                    f"Tool '{tool_name}' requires a non-empty '{arg_name}' argument."
                )

        return True, None

    def validate_action(
        self,
        action: str,
        tool_name: Optional[str],
        tool_arguments: Optional[Dict[str, Any]],
        justification: str,
        state: InvestigationState,
    ) -> Tuple[bool, Optional[str]]:
        """Validate action/tool consistency and prevent repetitive loops."""

        # 1. Validate action itself
        if action not in VALID_ACTIONS:
            return False, (
                f"Invalid action '{action}'. Must be one of: "
                f"{sorted(VALID_ACTIONS)}"
            )

        # 2. Normalize tool name
        args = tool_arguments if isinstance(tool_arguments, dict) else {}
        normalized_tool = None if tool_name in (None, "", "null") else tool_name

        # 3. Actions that must NOT have a tool
        if action in ACTIONS_WITHOUT_TOOLS and normalized_tool is not None:
            return False, (
                f"Action '{action}' must not specify a tool; "
                f"got '{normalized_tool}'."
            )

        # 4. Actions that MUST use a specific tool
        if action in ACTION_TOOL_NAMES:
            allowed = ACTION_TOOL_NAMES[action]

            if normalized_tool not in allowed:
                return False, (
                    f"Action '{action}' requires one of these tools: "
                    f"{sorted(allowed)}; got '{normalized_tool}'."
                )

        # 5. Validate arguments
        valid_args, arg_error = self.validate_tool_arguments(
            normalized_tool,
            args,
        )

        if not valid_args:
            return False, arg_error

        # 6. Duplicate-call protection
        if normalized_tool:
            sig = self._tool_signature(normalized_tool, args)

            recent = {
                self._tool_signature(record.tool_name, record.arguments)
                for record in state.tools_used
                if record.tool_name
            }

            if sig in recent:
                return False, (
                    f"Anti-loop detected: Tool '{normalized_tool}' was already "
                    "called with identical arguments during this investigation."
                )

        return True, None

    @staticmethod
    def evidence_categories(state: InvestigationState) -> Set[str]:
        """Classify verified source evidence by repository architectural layer."""
        categories: Set[str] = set()
        for evidence in state.evidence:
            if not evidence.verified or not evidence.path:
                continue
            path = evidence.path.replace("\\", "/").lower()

            if "/cli/" in path or path.startswith("cli/"):
                categories.add("cli")
            if "/mcp_server/" in path or path.startswith("mcp_server/"):
                categories.add("mcp")
            if "/retriever/" in path or "retriever" in path:
                categories.add("retriever")
            if "/storage/" in path or path.startswith("storage/"):
                categories.add("storage")
            if "/api/" in path or path.startswith("api/"):
                categories.add("api")
            if "/agent/" in path or path.startswith("agent/"):
                categories.add("agent")

        return categories

    @staticmethod
    def required_trace_categories(question: str) -> Set[str]:
        """Infer explicit architectural layers mentioned by the user."""
        q = question.lower()
        required: Set[str] = set()

        if "cli" in q or "command line" in q or "terminal" in q:
            required.add("cli")
        if "storage" in q or "database" in q or " db " in f" {q} ":
            required.add("storage")
        if "mcp" in q:
            required.add("mcp")
        if "retriever" in q or "retrieval" in q:
            required.add("retriever")
        if "api" in q:
            required.add("api")

        return required

    @staticmethod
    def question_type(question: str) -> str:
        """Classify the investigation question."""
        q = question.lower()

        if any(token in q for token in (
            "does the code include",
            "does the project include",
            "is there",
            "does the project use",
            "does the code use",
            "is jwt",
            "is authentication",
            "is authorization",
        )):
            return "existence"

        if any(token in q for token in (
            "trace",
            "flow",
            "call path",
            "execution path",
            "how does",
            "from",
        )):
            return "trace"

        return "general"

    @staticmethod
    def has_verified_search(
        state: InvestigationState,
        query_terms: list[str],
        scope_prefix: Optional[str] = None,
    ) -> bool:
        for evidence in state.evidence:
            if not evidence.verified:
                continue

            if evidence.type != EvidenceType.SEARCH:
                continue

            query = (evidence.query or "").lower()

            if not any(term.lower() in query for term in query_terms):
                continue

            if scope_prefix:
                scope = (evidence.scope or "").replace("\\", "/").lower()

                if not scope.startswith(scope_prefix.lower()):
                    continue

            return True

        return False

    def finish_requirements(
        self,
        state: InvestigationState,
        question: str,
    ) -> Tuple[bool, str]:
        """Return whether the investigation has enough verified trace coverage."""
        verified_source_count = sum(
            1
            for evidence in state.evidence
            if evidence.verified and evidence.type.value == "SOURCE"
        )
        categories = self.evidence_categories(state)
        kind = self.question_type(question)

        required = self.required_trace_categories(question)
        missing = sorted(required - categories)

        if kind == "existence":
            search_evidence = [
                e
                for e in state.evidence
                if (
                    e.verified
                    and e.type == EvidenceType.SEARCH
                    and e.exhaustive
                )
            ]

            if not search_evidence:
                return False, (
                    "Existence/absence question requires an exhaustive "
                    "verified search over the relevant source scope."
                )

            def is_production_scope(scope: Optional[str]) -> bool:
                normalized = (scope or ".").replace("\\", "/").strip().lower()

                return (
                    normalized == "."
                    or normalized == "repopilot"
                    or normalized.startswith("repopilot/")
                    or normalized.endswith("/repopilot")
                    or "/repopilot/" in normalized
                )

            production_searches = [
                e for e in search_evidence
                if is_production_scope(e.scope)
            ]

            if not production_searches:
                return False, (
                    "No exhaustive verified search covers the production "
                    "source tree."
                )

            # Positive existence claim is supported by at least one match.
            if any((e.match_count or 0) > 0 for e in production_searches):
                return True, (
                    "Exhaustive production search found matching code."
                )

            # Negative existence claim requires an exhaustive zero-match search.
            if all((e.match_count or 0) == 0 for e in production_searches):
                return True, (
                    "Exhaustive production search found no matching code."
                )

            return False, "Search evidence is insufficient to determine existence."

        elif kind == "trace":
            # A trace spanning multiple architectural layers needs
            # multiple verified source files.
            minimum_sources = 3 if len(required) >= 2 else 2

        else:
            minimum_sources = 1

        if missing:
            return False, (
                "Missing verified architectural coverage: "
                + ", ".join(missing)
                + "."
            )

        if verified_source_count < minimum_sources:
            return False, (
                f"Only {verified_source_count} verified source file(s) inspected; "
                f"at least {minimum_sources} are required for this trace."
            )

        verified_evidence = [e for e in state.evidence if e.verified]
        if not verified_evidence:
            return False, "No verified evidence exists yet."

        # A finding is model metadata, not evidence. Do not make successful
        # repository inspection depend on the LLM remembering to emit one.
        return True, "Minimum verified evidence and trace coverage requirements are satisfied."

    def should_finish(self, state: InvestigationState, question: str) -> bool:
        """Determine whether enough verified evidence exists to answer."""
        ok, _ = self.finish_requirements(state, question)
        return ok
