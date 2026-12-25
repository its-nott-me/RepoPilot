"""
Stateful Agent Orchestrator.
Coordinates iterative investigation loops, MCP tool calls, evidence ledger,
and response synthesis.
"""

from __future__ import annotations

import json
import posixpath
import re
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
from repopilot.agent.llm_client import BaseLLMClient, DeterministicMockProvider, get_llm_client
from repopilot.query import SearchQuery, tokens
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

        # Preserve prior references for the session, but require fresh support for this turn.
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
            state.prior_evidence_count = len(state.evidence)

        iteration_history: list[str] = []
        final_answer: Optional[Dict[str, Any]] = None

        # ------------------------------------------------------------------
        # Initial retrieval happens exactly once. The model is told to inspect
        # these candidates instead of blindly repeating the same search.
        # ------------------------------------------------------------------
        initial_args = {"query": question, "limit": 5}
        limited, reason = self.policy.check_limits(state)
        if limited:
            self._stop(state, reason)
            return self._result(state, start_time, None)
        retrieval_start = time.monotonic()
        try:
            initial_search = self.tool_executor.execute("search_code", initial_args)
        except Exception as exc:
            initial_search = {
                "count": 0,
                "candidates": [],
                "error": f"Initial search_code failed: {exc}",
            }

        state.total_execution_time_sec += time.monotonic() - retrieval_start
        initial_search = initial_search if isinstance(initial_search, dict) else {"result": initial_search}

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
            "Initial Candidate Retrieval:\n" + json.dumps(initial_search, indent=2, default=str)[:6000]
        )

        # ------------------------------------------------------------------
        # Main investigation loop.
        # ------------------------------------------------------------------
        literal = self._literal_fallback(question, initial_search)
        offline = isinstance(self.llm, DeterministicMockProvider) and not self.llm.is_demo(
            question, self.repo_path
        )
        seen_hits = self._hits(initial_search)
        pursued_gaps = set()
        while state.status == "investigating":
            limited, reason = self.policy.check_limits(state)
            # Reserve one answer-only decision at the tool cap. No further tools
            # can run, even if the model ignores the synthesis instruction.
            answer_only = (
                limited
                and len(state.tools_used) >= self.policy.max_tool_calls
                and state.iteration_count < self.policy.max_iterations
                and self.policy.should_finish(state, question)
            )
            # Stop a stalled investigation after four attempts without progress.
            if (limited and not answer_only) or state.stalled_steps >= 4:
                self._stop(state, reason or "No new evidence after changing strategy.")
                break

            state.iteration_count += 1
            # Every attempt (including invalid actions and refused finishes)
            # consumes patience. Only new observations restore it.
            state.stalled_steps += 1
            user_prompt = self._build_user_prompt(
                state,
                iteration_history,
                conversation_history,
            )

            if answer_only:
                user_prompt += "\nTool budget reached. Return finish now using only verified evidence."
            try:
                if literal and not answer_only:
                    step_data = {
                        "action": "retrieve",
                        "tool_name": "search_text",
                        "tool_arguments": {"query": literal},
                        "justification": "Check the exact identifier in source.",
                    }
                    literal = None
                elif offline:
                    step_data = self.llm.source_step(state)
                    if step_data is None:
                        self._stop(
                            state, "Offline mode can show source evidence but cannot synthesize this answer."
                        )
                        break
                else:
                    step_data = self._call_llm_with_retry(SYSTEM_PROMPT, user_prompt)
            except Exception as exc:
                state.open_questions.append(f"LLM generation failed: {exc}")

                if self._is_transient_llm_error(exc) and not state.files_examined:
                    self._inspect_candidate(state, initial_search)
                if state.status != "completed":
                    self._stop(state, "Provider unavailable.", error=True)
                break

            if not isinstance(step_data, dict):
                state.open_questions.append(
                    "LLM returned an invalid decision payload; expected a JSON object."
                )
                self._stop(state, "Invalid model response.", error=True)
                break

            action = step_data.get("action", "retrieve")
            tool_name = step_data.get("tool_name")
            tool_arguments = step_data.get("tool_arguments") or {}
            justification = step_data.get("justification", "")
            thought = step_data.get("thought", "")

            ready, _ = self.policy.finish_requirements(state, question)
            if ready and state.findings and step_data.get("can_answer_now") is True and action != "finish":
                state.status = "completed"
                state.stop_reason = "Verified findings answer the question"
                break

            if answer_only and (action != "finish" or tool_name not in (None, "", "null")):
                self._stop(state, reason)
                break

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
                    f"Warning: {validation_err}. " "Choose a different action or valid tool arguments."
                )
                self._emit_step(
                    state,
                    thought=thought,
                    action=action,
                    tool=tool_name,
                    arguments=tool_arguments,
                )
                continue

            over_target = len(state.tools_used) >= self.policy.soft_budget(question)
            if ready and over_target and state.stalled_steps >= 4 and tool_name not in (None, "", "null"):
                self._stop(state, "Additional exploration produced no new supported findings.")
                break
            if (ready or over_target) and tool_name and tool_name != "null":
                gap = " ".join(str(step_data.get("missing_information") or "").casefold().split())
                if not gap and tool_name == "read_file" and not over_target:
                    # A targeted read verifies an earlier search hit. Never force
                    # synthesis from a preview just because another file was read.
                    gap = f"verify {tool_arguments.get('path')}:{tool_arguments.get('start_line')}"
                if not gap or (over_target and gap in pursued_gaps and state.stalled_steps > 1):
                    msg = (
                        "Finish or name the unresolved fact in missing_information. Change strategy if stuck."
                    )
                    iteration_history.append(msg)
                    state.open_questions.append(msg)
                    continue
                pursued_gaps.add(gap)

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
                        tool_result = raw_result if isinstance(raw_result, dict) else {"result": raw_result}
                    except Exception as exc:
                        tool_result = {"error": str(exc)}
                    t_duration = round(time.time() - t_start, 3)
                    state.total_execution_time_sec += t_duration

                    if tool_name == "read_file" and tool_result.get("content"):
                        tool_result = self._source_window(tool_result, tool_arguments, question)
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
                        state.open_questions.append(f"Tool '{tool_name}' failed: {execution_error}")
                    else:
                        new_evidence_id = self._record_verified_evidence(
                            state,
                            tool_name,
                            tool_arguments,
                            tool_result,
                        )

                    if new_evidence_id:
                        item = state.evidence[-1]
                        hits = self._hits(tool_result)
                        # After coverage and the soft target, browsing more files
                        # alone no longer extends the investigation.
                        if not (ready and over_target) and (
                            self._is_progress(state, item) or hits - seen_hits
                        ):
                            state.stalled_steps = 0
                        seen_hits.update(hits)

                    iteration_history.append(
                        f"Iteration {state.iteration_count} Action: {action}\n"
                        f"Tool: {tool_name}\n"
                        f"Arguments: {json.dumps(tool_arguments, default=str)}\n"
                        f"Result:\n"
                        f"{self._format_observation(tool_result)}"
                    )

            # Now that tool execution/evidence creation has happened, accept a
            # finding only when it can be anchored to verified evidence.
            previous_findings = len(state.findings)
            self._accept_finding(
                state,
                step_data.get("new_finding"),
                new_evidence_id=new_evidence_id,
            )

            if len(state.findings) > previous_findings:
                used = set(state.findings[-1].evidence_ids)
                previous_ids = {eid for f in state.findings[:-1] for eid in f.evidence_ids}
                if used - previous_ids:
                    state.stalled_steps = 0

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

            can_finish, finish_reason = self.policy.finish_requirements(state, question)
            if can_finish and not ready:
                state.stalled_steps = 0
            location = self.policy.definition_location(state)
            if location and can_finish:
                claim, eid = location
                state.add_finding(claim, [eid])
                state.status = "completed"
                state.stop_reason = "Exact definition located"
                break

            if action == "finish" or (step_data.get("is_final") and tool_name in (None, "", "null")):
                if not can_finish:
                    msg = f"Finish rejected: {finish_reason}"
                    state.open_questions.append(msg)
                    iteration_history.append(msg)
                    # Keep investigating; the just-executed tool result remains
                    # available as context for the next LLM decision.
                    continue

                answer = step_data.get("final_response")
                if (
                    not isinstance(answer, dict)
                    or not isinstance(answer.get("conclusion"), str)
                    or not answer["conclusion"].strip()
                ):
                    if answer_only:
                        self._stop(state, reason)
                        break
                    iteration_history.append(
                        "Provide a final_response with a supported conclusion and citations."
                    )
                    continue
                unsupported = self.policy.unverified_citation(state, answer)
                if unsupported:
                    msg = f"Unverified citation {unsupported}. Read those lines or cite only the verified ranges."
                    iteration_history.append(msg)
                    state.open_questions.append(msg)
                    if answer_only:
                        self._stop(state, reason)
                        break
                    continue
                fallback = self._synthesize_fallback_answer(state)
                for field in ("evidence", "investigation", "uncertainty"):
                    if not answer.get(field):
                        answer[field] = fallback[field]
                state.status = "completed"
                state.stop_reason = "Verified answer"
                final_answer = answer
                break

        return self._result(state, start_time, final_answer)

    def _result(self, state, start_time, final_answer):
        if not final_answer:
            final_answer = self._synthesize_fallback_answer(state)

        total_duration = round(time.time() - start_time, 2)

        return {
            "question": state.goal,
            "repository": str(self.repo_path),
            "status": state.status,
            "stop_reason": state.stop_reason,
            "duration_seconds": total_duration,
            "final_answer": final_answer,
            "state": state.model_dump(),
        }

    @staticmethod
    def _source_window(result, arguments, question):
        """Record exactly the source lines that will fit in the next prompt."""
        lines = result["content"].splitlines()
        first = result.get("start_line") or arguments.get("start_line") or 1
        offset = 0
        if len(lines) > 100 and not arguments.get("start_line") and not arguments.get("end_line"):
            terms = set(SearchQuery.parse(question).terms)
            # For unspecific whole-file reads choose a compact region rich in
            # query terms. Explicit user/model ranges always keep their start.
            weights = [len(terms.intersection(tokens(line))) for line in lines]
            best = max(range(len(lines)), key=lambda i: sum(weights[i : i + 18]))
            offset = max(0, best - 20)
        start = first + offset
        window = []
        remaining = 6000
        for line in lines[offset : offset + 100]:
            if len(line) + 10 > remaining:
                break
            window.append(line)
            remaining -= len(line) + 10
        if not window:
            return {"error": "Line exceeds the source window. Search for a smaller relevant section."}
        return {
            "path": arguments["path"],
            "start_line": start,
            "end_line": start + len(window) - 1,
            "total_lines": result.get("total_lines"),
            "content": "\n".join(window),
            "truncated": len(window) < len(lines),
        }

    @staticmethod
    def _format_observation(result):
        if "truncated" in result and "content" in result and "start_line" in result:
            header = f"{result['path']}:{result['start_line']}-{result['end_line']}"
            if result["truncated"]:
                header += " (excerpt only, specify start_line and end_line to inspect another range)"
            return (
                header
                + "\n"
                + "\n".join(
                    f"{i}: {line}"
                    for i, line in enumerate(result["content"].splitlines(), result["start_line"])
                )
            )
        return json.dumps(result, indent=2, default=str)[:6000]

    def _literal_fallback(self, question, initial):
        """Use one budgeted literal search for an unlocated identifier or a usage check."""
        if initial.get("search_type") != "hybrid_retrieval":
            return None
        plan = SearchQuery.parse(question)
        if len(plan.identifiers) != 1:
            return None
        name = plan.identifiers[0]
        kind = self.policy.question_type(question)
        if kind == "existence":
            return name
        if any(
            (hit.get("symbol_name") or "").casefold() == name.casefold()
            for hit in initial.get("candidates", [])
        ):
            return None
        if kind == "lookup" or "_" in name or (len(plan.terms) <= 4 and re.search("[a-z][A-Z]", name)):
            return name
        return None

    @staticmethod
    def _hits(result):
        return {
            (c.get("file_path"), c.get("symbol_name"), c.get("start_line"))
            for c in (result.get("candidates") or [])
            if isinstance(c, dict)
        }

    @staticmethod
    def _is_progress(state, item):
        """Compare observations, not tool names. Repeated search results and
        mostly overlapping source ranges do not reset the stall counter.
        Retrieval candidates are separately compared against seen_hits.
        """
        previous = state.current_evidence[:-1]
        if item.type == EvidenceType.SEARCH:
            return item.exhaustive and not any(
                e.type == item.type and e.content_snippet == item.content_snippet and e.scope == item.scope
                for e in previous
            )
        if item.type == EvidenceType.RAG:
            return False
        if item.type == EvidenceType.SOURCE:
            for old in previous:
                if old.type != item.type or old.path != item.path:
                    continue
                start, end = item.start_line, item.end_line
                overlap = min(end, old.end_line) - max(start, old.start_line) + 1
                if overlap >= 0.85 * (end - start + 1):
                    return False
            return True
        return not any(
            e.type == item.type
            and e.content_snippet == item.content_snippet
            and e.test_identifier == item.test_identifier
            for e in previous
        )

    def _stop(self, state, reason, error=False):
        state.stop_reason = reason
        state.open_questions.append(reason)
        enough, missing = self.policy.finish_requirements(state, state.goal)
        if not enough:
            state.open_questions.append(missing)
        useful = any(
            e.verified and (e.type != EvidenceType.SEARCH or e.exhaustive) for e in state.current_evidence
        )
        state.status = "partial" if useful else ("error" if error else "inconclusive")

    def _inspect_candidate(self, state, result):
        """On outage, allow one bounded read for an exact symbol lookup."""
        if (
            self.policy.question_type(state.goal) not in ("general", "lookup")
            or self.policy.check_limits(state)[0]
        ):
            return
        for candidate in result.get("candidates", []) or []:
            if not isinstance(candidate, dict):
                continue
            symbol = candidate.get("symbol_name")
            if not symbol or not re.search(r"\b" + re.escape(symbol) + r"\b", state.goal):
                continue
            start = candidate.get("start_line") or 1
            args = {
                "path": candidate.get("file_path"),
                "start_line": start,
                "end_line": min(start + 59, candidate.get("end_line") or start + 59),
            }
            if self._preflight_tool_call("read_file", args, state):
                return
            state.tools_used.append(
                ToolCallRecord(
                    iteration=state.iteration_count,
                    tool_name="read_file",
                    arguments=args,
                    result_summary="Provider fallback",
                    timestamp=time.time(),
                )
            )
            try:
                result = self.tool_executor.execute("read_file", args)
            except Exception:
                return
            if self._tool_execution_error(result):
                return
            eid = self._record_verified_evidence(state, "read_file", args, result)
            content = result.get("content", "").strip()
            if eid and re.search(
                r"(?m)^\s*(?:async\s+)?(?:def|function|class)\s+" + re.escape(symbol) + r"\b", content
            ):
                state.add_finding(f"{args['path']}:{start}\n{content}", [eid])
                if (
                    re.fullmatch(
                        r"(?:What does |Where is )" + re.escape(symbol) + r"(?: do| defined)?\??",
                        state.goal,
                        re.I,
                    )
                    and candidate.get("end_line")
                    and candidate["end_line"] <= state.evidence[-1].end_line
                ):
                    state.status = "completed"
                    state.stop_reason = "Exact symbol source recovered during provider outage"
            return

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

        if result.get("status") in ("ERROR", "TIMEOUT"):
            return result["status"]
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
        known_paths = [e.path.replace("\\", "/") for e in state.evidence if e.path]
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
                    tool_result.get("matches", [])[:20],
                    default=str,
                ),
                query=tool_result.get(
                    "query",
                    tool_arguments.get("query"),
                ),
                scope=tool_result.get(
                    "scope",
                    tool_arguments.get("path") or ".",
                ),
                match_count=tool_result.get("match_count"),
                exhaustive=tool_result.get("exhaustive", False),
                verified=True,
            )

        if tool_name == "search_code":
            query = str(tool_arguments.get("query", "")).strip()

            return state.add_evidence(EvidenceType.RAG, query=query, verified=False)

        if tool_name == "read_file":
            content = str(tool_result.get("content") or "")
            if not content.strip():
                return None
            path = posixpath.normpath(tool_arguments["path"].replace("\\", "/"))
            start = tool_result.get("start_line") or tool_arguments.get("start_line") or 1
            if path and path not in state.files_examined:
                state.files_examined.append(path)

            return state.add_evidence(
                evidence_type=EvidenceType.SOURCE,
                path=path,
                start_line=start,
                end_line=tool_result.get("end_line") or start + len(content.splitlines()) - 1,
                content_snippet=content[:12000],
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
                    f"Exit: {tool_result.get('exit_code')}, " f"Status: {tool_result.get('status')}"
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
        if (
            not isinstance(finding, dict)
            or not isinstance(finding.get("claim"), str)
            or not finding["claim"].strip()
        ):
            return

        requested_ids = finding.get("evidence_ids") or []
        if not isinstance(requested_ids, list) or not all(isinstance(i, str) for i in requested_ids):
            return
        verified_ids = {e.id for e in state.current_evidence if e.verified}
        if new_evidence_id in verified_ids:
            current = state.evidence[-1]
            # A candidate may be rebound only to a read covering its exact span.
            aliases = {
                e.id
                for e in state.current_evidence
                if e.type == EvidenceType.RAG
                and current.type == EvidenceType.SOURCE
                and e.path == current.path
                and e.start_line
                and e.end_line
                and current.start_line <= e.start_line <= e.end_line <= current.end_line
            }
            requested_ids = [new_evidence_id if i in aliases else i for i in requested_ids] or [
                new_evidence_id
            ]

        if not requested_ids or not set(requested_ids).issubset(verified_ids):
            state.open_questions.append(
                "Unverified finding ignored: findings must reference verified evidence."
            )
            return

        if any(f.claim == finding["claim"] for f in state.findings):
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
        verified_ids = {e.id for e in state.current_evidence if e.verified}

        contradicting = [eid for eid in contradicting if eid in verified_ids]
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
                "stalled_steps": state.stalled_steps,
                "tools_used": len(state.tools_used),
                "soft_budget": self.policy.soft_budget(state.goal),
            }
        )

    def _build_user_prompt(
        self,
        state: InvestigationState,
        history: list[str],
        conversation_history: Optional[list[dict]] = None,
    ) -> str:
        recent_history = "\n---\n".join(history[-4:]) if history else "No actions taken yet."
        findings_summary = [f"- {f.claim} (evidence: {f.evidence_ids})" for f in state.findings]
        hypo_summary = [
            f"- [{h.status.value}] {h.description} "
            f"(supp: {h.supporting_evidence}, cont: {h.contradicting_evidence})"
            for h in state.hypotheses
        ]
        verified_ev = [
            f"- {e.id} ({e.type.value}): "
            f"{e.path or e.commit or e.test_identifier or e.query} {e.start_line or ''}-{e.end_line or ''}"
            for e in state.current_evidence
            if e.verified
        ]

        ready, guidance = self.policy.finish_requirements(state, state.goal)
        budget = self.policy.soft_budget(state.goal)
        steering = ""
        if state.stalled_steps >= 3:
            steering = "Change strategy now. Do not rephrase searches or reread covered lines."
        if len(state.tools_used) >= budget:
            steering += " Soft budget reached. Name a concrete missing_information for any further tool."
        if ready and len(state.tools_used) >= budget and state.stalled_steps >= 4:
            steering = "No new supported findings. Return finish with the verified answer and remaining uncertainty now."
        elif ready:
            steering += (
                " Finish now unless a specific missing_information could materially change the answer."
            )

        prior_context = ""
        if conversation_history:
            turns = []
            for turn in conversation_history[-3:]:
                q = turn.get("question", "")
                ans = turn.get("answer") or turn.get("result", {}).get("final_answer", {}).get(
                    "conclusion", ""
                )
                if q:
                    turns.append(f"User: {q}\nRepoPilot Conclusion: {ans}")
            if turns:
                prior_context = "Prior Conversational Context:\n" + "\n---\n".join(turns) + "\n\n"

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

Investigation goal: {self.policy.question_type(state.goal)}
Evidence gate: {guidance}
Tools used: {len(state.tools_used)} (soft target {budget}, hard limit {self.policy.max_tool_calls}).
{steering}
Initial search_code already ran. Read the relevant candidate before citing it.
Use search_text for existence checks. A zero result establishes literal absence only.
Prior turns are context only. Verify this answer using current observations.
Verify the behavior requested, not just the declaration or caller. For a behavior across
a boundary (background worker, process, API), follow the operation to the receiving
side. Verify what is actually affected. Cite only ranges in Verified Evidence.
Finish as soon as the required facts are supported. Skip optional background.

Select the next action (retrieve | read | inspect_git | run_test | run_command | formulate_hypothesis | verify_hypothesis | finish) and return your decision JSON.
"""

    def _synthesize_fallback_answer(self, state: InvestigationState) -> Dict[str, Any]:
        query_terms = set(SearchQuery.parse(state.goal).terms)
        findings_text = (
            "\n".join(f"- {f.claim}" for f in state.findings)
            if state.findings
            else "No evidence-backed findings were recorded."
        )

        evidence_lines = []
        for e in state.current_evidence:
            if not e.verified:
                continue

            if e.type == EvidenceType.SEARCH:
                evidence_lines.append(
                    f"- SEARCH query={e.query!r}, " f"scope={e.scope!r}, " f"matches={e.match_count}"
                )
            elif e.type == EvidenceType.SOURCE:
                lines = (e.content_snippet or "").splitlines()
                # Quote the best matching window instead of the first 500 bytes
                # of a class, which often contain only unrelated declarations.
                if lines:
                    best = max(
                        range(len(lines)), key=lambda i: len(query_terms.intersection(tokens(lines[i])))
                    )
                    start = max(0, best - 1)
                    window = lines[start : start + 6]
                    line = (e.start_line or 1) + start
                    excerpt = "\n".join(window)[:600]
                    evidence_lines.append(f"- {e.id} {e.path}:{line}-{line + len(window) - 1}\n{excerpt}")
            else:
                evidence_lines.append(
                    f"- {e.id} {e.test_identifier or e.commit or e.type.value}: {e.content_snippet}"
                )

        evidence_text = "\n".join(evidence_lines)
        uncertainty_text = "\n".join(dict.fromkeys(state.open_questions)) or "None."
        conclusion = findings_text if state.findings else "No conclusive answer. See the observations below."
        if state.status == "partial" and not state.findings:
            conclusion = (
                "The available evidence is incomplete. Verified observations:\n" + evidence_text[:1200]
            )
        if state.status != "completed":
            conclusion = f"{state.status.capitalize()} investigation. {conclusion}"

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
