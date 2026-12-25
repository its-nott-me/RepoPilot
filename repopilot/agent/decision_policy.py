"""Decision policy and loop-prevention engine.

The policy is deliberately strict about tool calls and investigation completion:
- executable tools must satisfy their argument contracts;
- duplicate searches are blocked when existing RAG candidates are available;
- a trace investigation cannot finish until its requested endpoint/layer
  coverage is backed by verified source evidence.
"""

from __future__ import annotations
import posixpath
import re

import json
from typing import Tuple, Optional, Dict, Any, List, Set

from repopilot.config import config
from repopilot.agent.state import InvestigationState, EvidenceType


DEFINITION = re.compile(r"(?i:where is (?:the function )?)\x60?(\w+)\x60?(?i: defined)?\??")

LAYERS = {
    "cli": r"\b(cli|command line|terminal)\b",
    "storage": r"\b(storage|database|db|sqlite|postgres|persistence)\b",
    "mcp": r"\bmcp\b",
    "retriever": r"\b(retriever|retrieval)\b",
    "api": r"\b(api(?! key)|routes?|controllers?)\b",
}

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

    def check_limits(self, state: InvestigationState) -> Tuple[bool, Optional[str]]:
        """Check whether investigation limits have been reached."""
        if state.iteration_count >= self.max_iterations:
            return True, f"Maximum iteration limit ({self.max_iterations}) reached."
        if len(state.tools_used) >= self.max_tool_calls:
            return True, f"Maximum tool calls limit ({self.max_tool_calls}) reached."
        if state.total_execution_time_sec >= self.max_exec_time_seconds:
            return True, ("Maximum command execution time " f"({self.max_exec_time_seconds}s) exceeded.")
        return False, None

    @staticmethod
    def _tool_signature(tool_name: str, tool_arguments: Dict[str, Any]) -> str:
        tool_arguments = dict(tool_arguments)
        if tool_arguments.get("path"):
            tool_arguments["path"] = posixpath.normpath(str(tool_arguments["path"]).replace("\\", "/"))
        if tool_name == "search_code":
            tool_arguments["query"] = " ".join(str(tool_arguments.get("query")).casefold().split())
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
                return False, (f"Tool '{tool_name}' requires a non-empty '{arg_name}' argument.")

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
            return False, (f"Invalid action '{action}'. Must be one of: " f"{sorted(VALID_ACTIONS)}")

        # 2. Normalize tool name
        args = tool_arguments if isinstance(tool_arguments, dict) else {}
        normalized_tool = None if tool_name in (None, "", "null") else tool_name

        # 3. Actions that must NOT have a tool
        if action in ACTIONS_WITHOUT_TOOLS and normalized_tool is not None:
            return False, (f"Action '{action}' must not specify a tool; " f"got '{normalized_tool}'.")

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

        if normalized_tool == "read_file":
            if not isinstance(args.get("path"), str):
                return False, "Provide a file path as a string."
            start, end = args.get("start_line") or 1, args.get("end_line")
            if not isinstance(start, int) or (end is not None and not isinstance(end, int)):
                return False, "Use integer line numbers."
            path = posixpath.normpath(str(args["path"]).replace("\\", "/"))
            if start < 1 or (end is not None and end < start):
                return False, "Invalid line range."
            for item in state.current_evidence:
                if (
                    item.type == EvidenceType.SOURCE
                    and item.verified
                    and item.path == path
                    and end is not None
                    and (item.start_line or 1) <= start
                    and (item.end_line or 0) >= end
                ):
                    return False, f"Anti-loop detected: {path}:{start}-{end} already covered by {item.id}."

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
    def question_type(question: str) -> str:
        if DEFINITION.fullmatch(question.strip()):
            return "lookup"
        q = question.casefold()
        if re.search(r"\b(trace|call (path|chain)|execution (path|flow)|request flow|flow from)\b", q):
            return "trace"
        if re.search(r"\b(failing|fails?|failure|debug|crash(?:es)?)\b", q):
            return "debug"
        if re.search(r"\b(what changed|git diff|which commit|compare releases)\b", q):
            return "history"
        if re.search(
            r"^(is there|are there|does .+ (use|include|contain|support|have|implement)|"
            r"is .+ (used|present|implemented|supported|defined|available))\b",
            q.strip(),
        ):
            return "existence"
        return "general"

    @staticmethod
    def definition_location(state):
        """Only resolve literal, single-symbol definition questions automatically."""
        lookup = DEFINITION.fullmatch(state.goal.strip())
        if not lookup:
            return None
        name = lookup.group(1)
        for e in state.current_evidence:
            if e.type != EvidenceType.SOURCE or not e.verified:
                continue
            for line, code in enumerate((e.content_snippet or "").splitlines(), e.start_line or 1):
                if re.match(
                    rf"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function)\s+{re.escape(name)}\b", code
                ):
                    return f"{name} is defined at {e.path}:{line}.", e.id
        return None

    @classmethod
    def required_trace_categories(cls, question: str) -> Set[str]:
        if cls.question_type(question) != "trace":
            return set()
        return {layer for layer, pattern in LAYERS.items() if re.search(pattern, question, re.I)}

    @staticmethod
    def evidence_categories(state: InvestigationState) -> Set[str]:
        return {
            layer
            for e in state.current_evidence
            if e.verified and e.type == EvidenceType.SOURCE and e.path
            for layer, pattern in LAYERS.items()
            if re.search(pattern, e.path.replace("_", " "), re.I)
        }

    def soft_budget(self, question: str) -> int:
        return min(
            self.max_tool_calls,
            {"lookup": 3, "trace": 10, "debug": 12, "history": 10, "existence": 4, "general": 5}[
                self.question_type(question)
            ],
        )

    def finish_requirements(self, state: InvestigationState, question: str) -> Tuple[bool, str]:
        """Minimum evidence gate. Meeting it alone does not establish an answer."""
        kind = self.question_type(question)
        verified = [e for e in state.current_evidence if e.verified]
        paths = {e.path for e in verified if e.type == EvidenceType.SOURCE and e.path}
        if any(h.contradicting_evidence and h.status.value != "rejected" for h in state.hypotheses):
            return False, "Resolve contradictory evidence or reject the conflicting hypothesis."
        if kind == "lookup" and not self.definition_location(state):
            return False, "Read the actual definition, not a reference."
        if kind == "existence":
            for e in verified:
                if (
                    e.type == EvidenceType.SEARCH
                    and e.exhaustive
                    and e.query
                    and e.match_count is not None
                    and (e.scope or ".") == "."
                    and re.search(r"(?<!\w)" + re.escape(e.query.strip()) + r"(?!\w)", question, re.I)
                    and e.query.strip().lower()
                    not in {"is", "there", "the", "code", "use", "project", "does"}
                ):
                    if e.match_count and not any(
                        source.type == EvidenceType.SOURCE
                        and e.query.casefold() in (source.content_snippet or "").casefold()
                        for source in verified
                    ):
                        return False, "Read a matching source file to verify usage."
                    return True, "Report only what the literal search establishes. Verify usage in source."
            return (
                False,
                "Use search_text at repository root for the requested term. Never infer absence from retrieval.",
            )
        if kind == "history" and not any(e.type == EvidenceType.GIT for e in verified):
            return False, "Inspect the requested Git revisions."
        if (
            kind == "debug"
            and re.search(r"\btests?|\btest\w+", question.lower())
            and not any(e.type == EvidenceType.TEST for e in verified)
        ):
            return False, "Verify the failing test result."
        missing = self.required_trace_categories(question) - self.evidence_categories(state)
        if missing:
            return False, "Inspect the missing trace layers: " + ", ".join(sorted(missing))
        minimum = (3 if len(self.required_trace_categories(question)) >= 2 else 2) if kind == "trace" else 1
        if len(paths) < minimum:
            return False, f"Inspect {minimum - len(paths)} more distinct relevant source file(s)."
        return True, "Minimum evidence present. Finish now if the question is answered."

    @staticmethod
    def unverified_citation(state: InvestigationState, answer: dict) -> str | None:
        """Source ranges in the answer must be covered by current, visible reads."""
        cited = " ".join(str(answer.get(k, "")) for k in ("conclusion", "evidence", "investigation"))
        for match in re.finditer(
            r"([\w./-]+\.(?:py|[jt]sx?|java|cpp|cc|c|h|hpp|rs|go)):(\d+)(?:[-–](\d+))?", cited
        ):
            path, start, end = match.groups()
            start, end = int(start), int(end or start)
            spans = sorted(
                (e.start_line or 1, e.end_line or 0)
                for e in state.current_evidence
                if e.verified and e.type == EvidenceType.SOURCE and e.path == posixpath.normpath(path)
            )
            cursor = start
            for first, last in spans:
                if first <= cursor <= last:
                    cursor = last + 1
            if cursor <= end or end < start:
                return match.group()
        return None

    def should_finish(self, state: InvestigationState, question: str) -> bool:
        return self.finish_requirements(state, question)[0]
