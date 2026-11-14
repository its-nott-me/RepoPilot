"""
Stateful Agent Orchestrator.
Coordinates iterative investigation loops, MCP tool calls, evidence ledger,
and response synthesis.
"""
from __future__ import annotations

import json
import time
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from repopilot.config import config
from repopilot.agent.state import (
    EvidenceType,
    HypothesisStatus,
    InvestigationState,
    ToolCallRecord,
)
from repopilot.agent.decision_policy import DecisionPolicy
from repopilot.agent.llm_client import BaseLLMClient, get_llm_client
from repopilot.agent.prompts import SYSTEM_PROMPT
from repopilot.mcp_server.server import ToolExecutor


class InvestigationOrchestrator:
    """Run a bounded, evidence-backed investigation over a repository."""

    # Gemini/OpenAI-compatible providers can transiently return 429/5xx errors.
    # Keep retries local to the LLM call so tool execution is not repeated.
    MAX_LLM_RETRIES = 3
    LLM_RETRY_BASE_DELAY_SEC = 0.75

    def __init__(
        self,
        repo_path: str,
        llm_client: Optional[BaseLLMClient] = None,
        tool_executor: Optional[ToolExecutor] = None,
        on_step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.repo_path = Path(repo_path).resolve()
        self.tool_executor = tool_executor or ToolExecutor(str(self.repo_path))
        self.llm = llm_client or get_llm_client()
        self.policy = DecisionPolicy()
        self.on_step = on_step_callback

    def investigate(
        self,
        question: str,
        conversation_history: Optional[list[dict]] = None,
        session_state: Optional[InvestigationState | dict] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full investigation loop for a user question.

        Candidate retrieval is explicitly unverified. Only successful source,
        test, or git tool executions create verified evidence.
        """
        start_time = time.time()
        state = InvestigationState(
            goal=question,
            plan=[
                "Retrieve relevant repository context",
                "Formulate and verify hypotheses via MCP source/git/test tools",
                "Synthesize evidence-backed final answer",
            ],
            status="investigating",
        )

        # Carry forward verified evidence, examined files, and findings from
        # previous turns.
        if session_state:
            prev_s = (
                session_state
                if isinstance(session_state, InvestigationState)
                else InvestigationState.model_validate(session_state)
            )
            state.files_examined = list(prev_s.files_examined)
            state.tests_run = list(prev_s.tests_run)
            for ev in prev_s.evidence:
                if ev.verified:
                    state.evidence.append(ev)
            for finding in prev_s.findings:
                state.findings.append(finding)
            for hypothesis in prev_s.hypotheses:
                state.hypotheses.append(hypothesis)

        iteration_history: list[str] = []
        final_answer: Optional[Dict[str, Any]] = None

        # ------------------------------------------------------------------
        # Initial retrieval happens exactly once. The model is told to inspect
        # these candidates instead of blindly repeating the same search.
        # ------------------------------------------------------------------
        initial_args = {"query": question, "limit": 5}
        try:
            initial_search = self.tool_executor.execute("search_code", initial_args)
        except Exception as exc:
            initial_search = {
                "count": 0,
                "candidates": [],
                "error": f"Initial search_code failed: {exc}",
            }

        initial_search = (
            initial_search if isinstance(initial_search, dict) else {"result": initial_search}
        )

        state.tools_used.append(
            ToolCallRecord(
                iteration=0,
                tool_name="search_code",
                arguments=initial_args,
                result_summary=(
                    f"Retrieved {initial_search.get('count', 0)} candidate symbols"
                    if not initial_search.get("error")
                    else "Initial search_code failed"
                ),
                timestamp=time.time(),
            )
        )

        for candidate in initial_search.get("candidates", []) or []:
            if not isinstance(candidate, dict):
                continue
            file_path = candidate.get("file_path")
            start_line = candidate.get("start_line")
            end_line = candidate.get("end_line")
            if not file_path:
                continue
            state.add_evidence(
                evidence_type=EvidenceType.RAG,
                path=file_path,
                start_line=start_line,
                end_line=end_line,
                content_snippet=candidate.get("preview"),
                verified=False,
            )

        iteration_history.append(
            "Initial Candidate Retrieval:\n"
            + json.dumps(initial_search, indent=2, default=str)[:6000]
        )

        # ------------------------------------------------------------------
        # Main investigation loop.
        # ------------------------------------------------------------------
        while state.status == "investigating":
            state.iteration_count += 1

            is_limit_reached, limit_reason = self.policy.check_limits(state)
            if is_limit_reached:
                state.status = "budget_exceeded"
                state.open_questions.append(
                    f"Investigation halted: {limit_reason}"
                )
                break

            user_prompt = self._build_user_prompt(
                state,
                iteration_history,
                conversation_history,
            )

            try:
                step_data = self._call_llm_with_retry(SYSTEM_PROMPT, user_prompt)
            except Exception as exc:
                state.open_questions.append(f"LLM generation failed: {exc}")

                # Do not throw away a completed repository investigation just
                # because final model synthesis/routing hit a transient 429/5xx.
                can_finish, finish_reason = self.policy.finish_requirements(
                    state, question
                )
                if can_finish:
                    state.status = "completed"
                    state.open_questions.append(
                        "LLM synthesis unavailable; final answer generated from verified repository evidence."
                    )
                else:
                    state.status = "error"
                    state.open_questions.append(
                        f"Investigation cannot finish safely yet: {finish_reason}"
                    )
                break

            if not isinstance(step_data, dict):
                state.open_questions.append(
                    "LLM returned an invalid decision payload; expected a JSON object."
                )
                state.status = "error"
                break

            action = step_data.get("action", "retrieve")
            tool_name = step_data.get("tool_name")
            tool_arguments = step_data.get("tool_arguments") or {}
            justification = step_data.get("justification", "")
            thought = step_data.get("thought", "")

            # Validate action/tool contract BEFORE executing anything.
            is_valid, validation_err = self.policy.validate_action(
                action=action,
                tool_name=tool_name,
                tool_arguments=tool_arguments,
                justification=justification,
                state=state,
            )
            if not is_valid:
                state.open_questions.append(f"Action skipped: {validation_err}")
                iteration_history.append(
                    f"Warning: {validation_err}. "
                    "Choose a different action or valid tool arguments."
                )
                self._emit_step(
                    state,
                    thought=thought,
                    action=action,
                    tool=tool_name,
                    arguments=tool_arguments,
                )
                continue

            # A finish/final flag is not allowed to bypass the investigation
            # coverage requirements. This is checked again after tool execution
            # so a final read can contribute evidence before the decision.
            if action == "finish" and not any(e.verified for e in state.evidence):
                msg = (
                    "Finish rejected: no verified evidence exists yet. "
                    "Inspect at least one source before finishing."
                )
                state.open_questions.append(msg)
                iteration_history.append(msg)
                self._emit_step(
                    state,
                    thought=thought,
                    action=action,
                    tool=tool_name,
                    arguments=tool_arguments,
                )
                continue

            # Tool execution happens before accepting a new finding so findings
            # can be tied to evidence actually produced by this step.
            tool_result: Optional[dict[str, Any]] = None
            new_evidence_id: Optional[str] = None

            if tool_name and tool_name != "null":
                preflight_error = self._preflight_tool_call(tool_name, tool_arguments, state)
                if preflight_error:
                    tool_result = {"error": preflight_error}
                    state.open_questions.append(preflight_error)
                    iteration_history.append(
                        f"Iteration {state.iteration_count} Action: {action}\n"
                        f"Tool: {tool_name}\n"
                        f"Arguments: {json.dumps(tool_arguments, default=str)}\n"
                        f"Preflight rejected tool call: {preflight_error}"
                    )
                else:
                    t_start = time.time()
                    try:
                        raw_result = self.tool_executor.execute(tool_name, tool_arguments)
                        tool_result = (
                            raw_result
                            if isinstance(raw_result, dict)
                            else {"result": raw_result}
                        )
                    except Exception as exc:
                        tool_result = {"error": str(exc)}
                    t_duration = round(time.time() - t_start, 3)
                    state.total_execution_time_sec += t_duration

                    execution_error = self._tool_execution_error(tool_result)
                    summary = (
                        f"Executed {tool_name} in {t_duration}s"
                        if not execution_error
                        else f"{tool_name} failed in {t_duration}s: {execution_error}"
                    )
                    state.tools_used.append(
                        ToolCallRecord(
                            iteration=state.iteration_count,
                            tool_name=tool_name,
                            arguments=tool_arguments,
                            result_summary=summary,
                            timestamp=time.time(),
                        )
                    )

                    if execution_error:
                        state.open_questions.append(
                            f"Tool '{tool_name}' failed: {execution_error}"
                        )
                    else:
                        new_evidence_id = self._record_verified_evidence(
                            state,
                            tool_name,
                            tool_arguments,
                            tool_result,
                        )

                    iteration_history.append(
                        f"Iteration {state.iteration_count} Action: {action}\n"
                        f"Tool: {tool_name}\n"
                        f"Arguments: {json.dumps(tool_arguments, default=str)}\n"
                        f"Result:\n"
                        f"{json.dumps(tool_result, indent=2, default=str)[:6000]}"
                    )

            # Now that tool execution/evidence creation has happened, accept a
            # finding only when it can be anchored to verified evidence.
            self._accept_finding(
                state,
                step_data.get("new_finding"),
                new_evidence_id=new_evidence_id,
            )

            # Hypotheses are allowed to exist before verification; their status
            # remains whatever the model requested until evidence supports it.
            self._accept_hypothesis(state, step_data.get("hypothesis_update"))

            self._emit_step(
                state,
                thought=thought,
                action=action,
                tool=tool_name,
                arguments=tool_arguments,
            )

            if step_data.get("is_final") or action == "finish":
                can_finish, finish_reason = self.policy.finish_requirements(
                    state, question
                )
                if not can_finish:
                    msg = f"Finish rejected: {finish_reason}"
                    state.open_questions.append(msg)
                    iteration_history.append(msg)
                    # Keep investigating; the just-executed tool result remains
                    # available as context for the next LLM decision.
                    continue

                state.status = "completed"
                final_answer = step_data.get("final_response")
                break

        # ------------------------------------------------------------------
        # Fallback is deliberately status-aware and never claims success after
        # an error/budget stop.
        # ------------------------------------------------------------------
        if not final_answer:
            final_answer = self._synthesize_fallback_answer(state)

        total_duration = round(time.time() - start_time, 2)

        return {
            "question": question,
            "repository": str(self.repo_path),
            "status": state.status,
            "duration_seconds": total_duration,
            "final_answer": final_answer,
            "state": state.model_dump(),
        }

    def _call_llm_with_retry(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """Retry transient provider failures without replaying repository tools."""
        last_error: Optional[Exception] = None

        for attempt in range(1, self.MAX_LLM_RETRIES + 1):
            try:
                return self.llm.call(system_prompt, user_prompt)
            except Exception as exc:
                last_error = exc
                if not self._is_transient_llm_error(exc) or attempt == self.MAX_LLM_RETRIES:
                    raise
                time.sleep(self.LLM_RETRY_BASE_DELAY_SEC * attempt)

        # Defensive fallback; the loop above either returns or raises.
        raise RuntimeError(f"LLM call failed: {last_error}")

    @staticmethod
    def _is_transient_llm_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "503",
                "502",
                "500",
                "429",
                "service unavailable",
                "rate limit",
                "temporarily unavailable",
                "timeout",
                "timed out",
            )
        )

    @staticmethod
    def _tool_execution_error(result: dict[str, Any]) -> Optional[str]:
        """Extract an MCP execution error without treating test failures as errors."""
        error = result.get("error")
        if error:
            return str(error)

        if result.get("ok") is False:
            return str(result.get("message") or result.get("status") or "tool returned ok=false")

        return None

    def _preflight_tool_call(
        self,
        tool_name: str,
        tool_arguments: Dict[str, Any],
        state: InvestigationState,
    ) -> Optional[str]:
        """Reject impossible local tool calls before invoking the MCP executor."""
        if tool_name != "read_file":
            return None

        raw_path = str(tool_arguments.get("path", "")).strip()
        if not raw_path:
            return "Tool 'read_file' requires a non-empty repository-relative path."

        repo_root = self.repo_path.resolve()
        requested = (repo_root / raw_path).resolve()

        try:
            requested.relative_to(repo_root)
        except ValueError:
            return f"Tool 'read_file' rejected path outside repository: {raw_path}"

        if requested.is_file():
            return None

        # Give the model concrete alternatives instead of allowing it to loop
        # on a hallucinated filename such as repopilot/agent/search.py.
        known_paths = [
            e.path.replace("\\", "/")
            for e in state.evidence
            if e.path
        ]
        repo_candidates = []
        try:
            repo_candidates = [
                p.relative_to(repo_root).as_posix()
                for p in repo_root.rglob("*.py")
                if ".git" not in p.parts and "__pycache__" not in p.parts
            ]
        except OSError:
            pass

        candidates = list(dict.fromkeys(known_paths + repo_candidates))
        suggestions = get_close_matches(raw_path.replace("\\", "/"), candidates, n=5, cutoff=0.35)
        suggestion_text = (
            " Known valid paths: " + ", ".join(suggestions) + "."
            if suggestions
            else " Use a path returned by search_code/list_files or an already verified evidence path."
        )
        return f"Tool 'read_file' failed: File '{raw_path}' does not exist.{suggestion_text}"

    def _record_verified_evidence(
        self,
        state: InvestigationState,
        tool_name: str,
        tool_arguments: Dict[str, Any],
        tool_result: Dict[str, Any],
    ) -> Optional[str]:
        """Record evidence only after a successful tool execution."""
        if tool_name == "search_text":
            return state.add_evidence(
                evidence_type=EvidenceType.SEARCH,
                content_snippet=json.dumps(
                    tool_result.get("matches", []),
                    indent=2,
                    default=str,
                )[:12000],
                query=tool_result.get(
                    "query",
                    tool_arguments.get("query"),
                ),
                scope=tool_result.get(
                    "scope",
                    tool_arguments.get("path") or ".",
                ),
                match_count=tool_result.get("match_count", 0),
                exhaustive=tool_result.get("exhaustive", False),
                verified=True,
            )

        if tool_name == "search_code":
            query = str(tool_arguments.get("query", "")).strip()

            candidates = tool_result.get("candidates") or []

            return state.add_evidence(
                evidence_type=EvidenceType.SEARCH,
                content_snippet=json.dumps(
                    candidates,
                    indent=2,
                    default=str,
                )[:12000],
                query=query,
                scope=tool_result.get("scope", "repository"),
                match_count=tool_result.get(
                    "total_matches",
                    tool_result.get("count", len(candidates)),
                ),
                verified=True,
            )
        if tool_name == "read_file":
            path = tool_arguments.get("path")
            if path and path not in state.files_examined:
                state.files_examined.append(path)

            return state.add_evidence(
                evidence_type=EvidenceType.SOURCE,
                path=path,
                start_line=tool_arguments.get("start_line", 1),
                end_line=tool_arguments.get("end_line"),
                content_snippet=str(tool_result.get("content", ""))[:12000],
                verified=True,
            )

        if tool_name == "run_test":
            test_id = tool_arguments.get("test_identifier", "")
            if test_id and test_id not in state.tests_run:
                state.tests_run.append(test_id)

            return state.add_evidence(
                evidence_type=EvidenceType.TEST,
                test_identifier=test_id,
                content_snippet=(
                    f"Exit: {tool_result.get('exit_code')}, "
                    f"Status: {tool_result.get('status')}"
                ),
                verified=True,
            )

        if tool_name in {"git_log", "git_diff"}:
            return state.add_evidence(
                evidence_type=EvidenceType.GIT,
                commit=tool_arguments.get("commit") or tool_arguments.get("target"),
                content_snippet=(
                    str(tool_result.get("diff", ""))[:300]
                    if tool_name == "git_diff"
                    else str(tool_result)[:300]
                ),
                verified=True,
            )

        return None

    def _accept_finding(
        self,
        state: InvestigationState,
        finding: Any,
        new_evidence_id: Optional[str] = None,
    ) -> None:
        """Accept only evidence-backed findings."""
        if not isinstance(finding, dict) or not finding.get("claim"):
            return

        requested_ids = finding.get("evidence_ids") or []
        verified_ids = {e.id for e in state.evidence if e.verified}

        # A finding created from the current successful source/test/git call can
        # be linked automatically to that newly-created evidence.
        if not requested_ids and new_evidence_id:
            requested_ids = [new_evidence_id]

        if not requested_ids or not set(requested_ids).issubset(verified_ids):
            state.open_questions.append(
                "Unverified finding ignored: findings must reference verified evidence."
            )
            return

        state.add_finding(
            claim=finding["claim"],
            evidence_ids=list(requested_ids),
        )

    def _accept_hypothesis(self, state: InvestigationState, update: Any) -> None:
        """Store a hypothesis without letting unsupported hypotheses become supported."""
        if not isinstance(update, dict) or not update.get("description"):
            return

        status_str = update.get("status", "open")

        try:
            status = HypothesisStatus(status_str)
        except ValueError:
            status = HypothesisStatus.OPEN

        supporting = update.get("supporting") or []
        contradicting = update.get("contradicting") or []

        # Only verified evidence can support a SUPPORTED hypothesis.
        verified_ids = {
            e.id
            for e in state.evidence
            if e.verified
        }

        if status == HypothesisStatus.SUPPORTED:
            if not supporting:
                status = HypothesisStatus.OPEN
            elif not set(supporting).issubset(verified_ids):
                status = HypothesisStatus.OPEN
                state.open_questions.append(
                    "Hypothesis marked SUPPORTED but its supporting "
                    "evidence is not fully verified; status reset to OPEN."
                )

        state.add_or_update_hypothesis(
            description=update["description"],
            hypothesis_id=update.get("id"),
            supporting=supporting,
            contradicting=contradicting,
            status=status,
        )

    def _emit_step(
        self,
        state: InvestigationState,
        *,
        thought: str,
        action: str,
        tool: Optional[str],
        arguments: Dict[str, Any],
    ) -> None:
        if not self.on_step:
            return
        self.on_step(
            {
                "iteration": state.iteration_count,
                "thought": thought,
                "action": action,
                "tool": tool,
                "arguments": arguments,
                "status": state.status,
            }
        )

    def _build_user_prompt(
        self,
        state: InvestigationState,
        history: list[str],
        conversation_history: Optional[list[dict]] = None,
    ) -> str:
        recent_history = "\n---\n".join(history[-4:]) if history else "No actions taken yet."
        findings_summary = [
            f"- {f.claim} (evidence: {f.evidence_ids})"
            for f in state.findings
        ]
        hypo_summary = [
            f"- [{h.status.value}] {h.description} "
            f"(supp: {h.supporting_evidence}, cont: {h.contradicting_evidence})"
            for h in state.hypotheses
        ]
        verified_ev = [
            f"- {e.id} ({e.type.value}): "
            f"{e.path or e.commit or e.test_identifier}"
            for e in state.evidence
            if e.verified
        ]

        required_categories = self.policy.required_trace_categories(state.goal)
        covered_categories = self.policy.evidence_categories(state)
        missing_categories = sorted(required_categories - covered_categories)
        source_count = sum(
            1
            for e in state.evidence
            if e.verified and e.type.value == "SOURCE"
        )
        minimum_sources = (
            3
            if (
                len(required_categories) >= 2
                and any(
                    token in state.goal.lower()
                    for token in ("trace", "flow", "call path", "execution path", "from")
                )
            )
            else 1
        )

        prior_context = ""
        if conversation_history:
            turns = []
            for turn in conversation_history[-3:]:
                q = turn.get("question", "")
                ans = turn.get("answer") or turn.get("result", {}).get(
                    "final_answer", {}
                ).get("conclusion", "")
                if q:
                    turns.append(f"User: {q}\nRepoPilot Conclusion: {ans}")
            if turns:
                prior_context = (
                    "Prior Conversational Context:\n"
                    + "\n---\n".join(turns)
                    + "\n\n"
                )

        return f"""{prior_context}User Engineering Question:
"{state.goal}"

Current Investigation State:
Iteration: {state.iteration_count}/{self.policy.max_iterations}
Files Examined: {state.files_examined}
Tests Run: {state.tests_run}
Verified Evidence:
{chr(10).join(verified_ev) if verified_ev else "None verified yet."}

Findings:
{chr(10).join(findings_summary) if findings_summary else "No findings yet."}

Hypotheses:
{chr(10).join(hypo_summary) if hypo_summary else "No hypotheses yet."}

Recent Observations & Tool Outputs:
{recent_history}

TRACE COVERAGE REQUIREMENTS:
- Explicit layers requested by the user: {sorted(required_categories) if required_categories else "none"}
- Layers already verified: {sorted(covered_categories) if covered_categories else "none"}
- Missing layers: {missing_categories if missing_categories else "none"}
- Verified source files: {source_count}
- Minimum source files before finish: {minimum_sources}

IMPORTANT TOOL RULES:
1. The initial search_code retrieval has already been performed.
2. Do not repeat the exact same search_code query.
    You MAY issue a refined search_code query when:
    - the initial candidates do not answer the question,
    - you need a specific symbol/function/class,
    - you need to distinguish production code from tests,
    - or you need broader evidence for an existence/absence question.
3. For a trace question, prioritize files matching the requested start and end layers (for example CLI and storage), then inspect the intermediate call path.
4. Do not waste iterations listing directories when the required file path is already known from search_code.
5. read_file requires a non-empty relative repository path in tool_arguments.path.
6. Do not invent a file path. Use a path returned by search_code/list_files or a path already established by verified evidence.
7. A candidate RAG result is NOT verified evidence until read_file (or another source tool) succeeds.
8. Propose hypotheses before verification, but only claim a finding when it is backed by verified evidence.
9. Do NOT finish or set is_final=true until every explicit required layer is verified and the minimum source count is satisfied.
10. If the required storage layer is missing, you must inspect a concrete file under repopilot/storage/ (or the actual storage implementation path established by evidence) before finishing.

For existence/absence questions such as
"does the code include X?":

- search_code is a relevance/RAG search and cannot prove absence.
- Use search_text for exhaustive repository/source-tree searches.
- Do not finish an absence investigation until an exhaustive search
  has verified the relevant scope.
- A file inspection alone cannot prove that a feature is absent from
  the repository.

Select the next action (retrieve | read | inspect_git | run_test | run_command | formulate_hypothesis | verify_hypothesis | finish) and return your decision JSON.
"""

    def _synthesize_fallback_answer(self, state: InvestigationState) -> Dict[str, Any]:
        findings_text = (
            "\n".join(f"- {f.claim}" for f in state.findings)
            if state.findings
            else "No evidence-backed findings were recorded."
        )

        evidence_lines = []
        for e in state.evidence:
            if not e.verified:
                continue

            if e.type == EvidenceType.SEARCH:
                evidence_lines.append(
                    f"- SEARCH query={e.query!r}, "
                    f"scope={e.scope!r}, "
                    f"matches={e.match_count}"
                )
            else:
                evidence_lines.append(
                    f"- {e.path or ''}:"
                    f"{e.start_line or ''}-{e.end_line or ''}"
                )

        evidence_text = "\n".join(evidence_lines)

        uncertainty_text = (
            "None."
            if not state.open_questions
            else "; ".join(state.open_questions)
        )

        verified_paths = [
            e.path for e in state.evidence
            if e.verified and e.path
        ]
        verified_paths = list(dict.fromkeys(verified_paths))

        if state.status == "completed":
            if state.findings:
                conclusion = (
                    f"Investigation of '{state.goal}' completed from verified repository evidence.\n"
                    f"{findings_text}"
                )
            else:
                conclusion = (
                    f"Investigation of '{state.goal}' completed from verified repository evidence.\n"
                    "The final LLM synthesis was unavailable, so RepoPilot is returning the verified files "
                    "that cover the requested trace: " + ", ".join(verified_paths) + "."
                )
        else:
            conclusion = (
                f"Investigation of '{state.goal}' did not complete successfully "
                f"(status: {state.status}).\n{findings_text}"
            )

        return {
            "conclusion": conclusion,
            "investigation": (
                f"Analyzed repository through {state.iteration_count} iterations "
                f"examining {len(state.files_examined)} files and "
                f"{len(state.tools_used)} tool executions."
            ),
            "evidence": evidence_text,
            "uncertainty": uncertainty_text,
        }
