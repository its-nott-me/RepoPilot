"""Exercise stopping decisions with a scripted model and real local reads."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from repopilot.agent.decision_policy import DecisionPolicy
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.state import EvidenceType, InvestigationState
from repopilot.mcp_server.tools.code_tools import read_file, search_text


def read(path="client.py", **args):
    return {"action": "read", "tool_name": "read_file", "tool_arguments": {"path": path, **args}}


def search(term, tool="search_code", **args):
    return {"action": "retrieve", "tool_name": tool, "tool_arguments": {"query": term, **args}}


def finish(conclusion):
    return {"action": "finish", "final_response": {"conclusion": conclusion}}


@pytest.fixture
def run(tmp_path):
    (tmp_path / "client.py").write_text("def retries():\n    return 3\n")
    (tmp_path / "caller.py").write_text("from client import retries\nprint(retries())\n")

    def execute(name, args):
        if name == "read_file":
            return read_file(tmp_path, **args)
        if name == "search_text":
            return search_text(tmp_path, **args)
        assert name == "search_code"
        return {
            "candidates": [
                {"file_path": "client.py", "symbol_name": "retries", "start_line": 1, "end_line": 2}
            ]
        }

    def investigate(question, steps, previous=None, **limits):
        model = Mock()
        model.call.side_effect = steps
        executor = Mock()
        executor.execute.side_effect = execute
        agent = InvestigationOrchestrator(str(tmp_path), llm_client=model, tool_executor=executor)
        agent.policy = DecisionPolicy(**limits)
        result = agent.investigate(question, session_state=previous)
        assert model.call.call_count <= len(steps)
        return (
            result,
            [c.args[0] for c in executor.execute.call_args_list],
            [c.args[1] for c in model.call.call_args_list],
        )

    return investigate


def test_lookup_stops_immediately_on_definition_not_reference(run):
    result, tools, _ = run(
        "Where is retries defined?", [read("caller.py"), dict(read(), missing_information="definition")]
    )
    assert result["status"] == "completed"
    assert "client.py:1" in result["final_answer"]["conclusion"]
    assert tools == ["search_code", "read_file", "read_file"]


def test_simple_question_does_not_require_cli_or_api_directories(run):
    result, tools, prompts = run(
        "How does the API key client get retries from configuration?",
        [read(), search("optional history"), finish("It returns 3.")],
    )
    assert tools == ["search_code", "read_file"]
    assert "Finish now" in prompts[-1]
    assert result["status"] == "completed"
    assert "client.py" in result["final_answer"]["evidence"]


def test_controller_stops_optional_tool_when_checkpoint_supported(run):
    first = dict(read(), new_finding={"claim": "retries returns 3", "evidence_ids": ["E1"]})
    result, tools, _ = run("What does retries return?", [first, dict(search("more"), can_answer_now=True)])
    assert result["status"] == "completed"
    assert "returns 3" in result["final_answer"]["conclusion"]
    assert tools == ["search_code", "read_file"]


def test_specific_gap_allows_necessary_second_read(run):
    second = dict(read("caller.py"), missing_information="Who calls retries?")
    result, tools, _ = run("Explain retries and its caller", [read(), second, finish("caller.py prints 3")])
    assert tools.count("read_file") == 2
    assert result["status"] == "completed"


def test_same_search_results_trigger_change_then_stop(run):
    result, tools, prompts = run("Explain retries", [search(f"variation {i}") for i in range(4)])
    assert len(tools) == 5
    assert "Change strategy" in prompts[-1]
    assert result["status"] == "inconclusive"
    assert not result["final_answer"]["evidence"]


def test_recovery_before_stall_resets_counter(run):
    result, _, _ = run("Explain retries", [search("x"), search("y"), search("z"), read(), finish("3")])
    assert result["status"] == "completed"


def test_trace_needs_distinct_paths_and_rejects_overlapping_ranges(run):
    result, tools, prompts = run(
        "Trace execution from caller to retries",
        [
            read(start_line=1, end_line=2),
            read("./client.py", start_line=2, end_line=2),
            finish("premature"),
            read("caller.py"),
            finish("caller prints retries()"),
        ],
    )
    assert result["status"] == "completed"
    assert tools.count("read_file") == 2
    assert "already covered" in prompts[2]
    assert "caller prints" in result["final_answer"]["conclusion"]


def test_partial_retains_findings_and_missing_goal_at_budget(run):
    first = dict(read(), new_finding={"claim": "The default is 3."})
    result, tools, _ = run("Trace the call chain", [first], max_tool_calls=2)
    assert result["status"] == "partial"
    assert len(tools) == 2
    assert "default is 3" in result["final_answer"]["conclusion"]
    assert "distinct" in result["final_answer"]["uncertainty"]
    assert "Maximum tool" in result["state"]["stop_reason"]


def test_unverified_and_empty_reads_never_finish(run):
    result, _, _ = run(
        "Explain retries", [finish("guess"), read(start_line=90), finish("guess"), finish("guess")]
    )
    assert result["status"] == "inconclusive"
    assert "guess" not in result["final_answer"]["conclusion"]


def test_absence_needs_matching_exhaustive_root_search(run):
    result, _, _ = run(
        "Is there Redis?",
        [
            search("Redis", "search_text", path="client.py"),
            finish("premature"),
            search("Mongo", "search_text"),
            finish("wrong term"),
            search("Redis", "search_text"),
            finish("No literal Redis matches"),
        ],
    )
    assert result["status"] == "completed"
    assert result["final_answer"]["conclusion"] == "No literal Redis matches"
    assert result["state"]["evidence"][-1]["exhaustive"]


def test_unreadable_file_prevents_exhaustive_claim(tmp_path, monkeypatch):
    (tmp_path / "client.py").touch()
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=PermissionError()))
    assert not search_text(tmp_path, "Redis")["exhaustive"]


def test_prior_turn_cannot_satisfy_new_goal_or_reuse_ids(run):
    previous = InvestigationState(goal="earlier")
    previous.add_evidence(EvidenceType.RAG, path="other.py")
    previous.add_evidence(EvidenceType.SOURCE, path="other.py", verified=True)
    result, tools, _ = run("Explain retries", [finish("old"), read(), finish("3")], previous)
    assert result["final_answer"]["conclusion"] == "3"
    assert tools.count("read_file") == 1
    ids = [e["id"] for e in result["state"]["evidence"]]
    assert len(ids) == len(set(ids))


def test_last_tool_can_still_be_synthesized_without_exceeding_budget(run):
    result, tools, prompts = run(
        "Explain retries", [read(), finish("The client returns 3.")], max_tool_calls=2
    )
    assert len(tools) == 2
    assert "Tool budget reached" in prompts[-1]
    assert result["status"] == "completed"


def test_synthesis_turn_cannot_execute_more_tools(run):
    result, tools, _ = run(
        "Explain retries", [read(), dict(read("caller.py"), missing_information="caller")], max_tool_calls=2
    )
    assert len(tools) == 2
    assert result["status"] == "partial"
    assert "return 3" in result["final_answer"]["evidence"]


def test_rag_citation_cannot_be_rebound_to_another_file(run):
    step = dict(read("caller.py"), new_finding={"claim": "made up", "evidence_ids": ["E1"]})
    result, _, _ = run("Explain the call chain", [step], max_iterations=1)
    assert not result["state"]["findings"]
    assert "made up" not in result["final_answer"]["conclusion"]


def test_zero_budget_never_executes_initial_search(run):
    result, tools, _ = run("Explain retries", [], max_tool_calls=0)
    assert result["status"] == "inconclusive"
    assert not tools


def test_positive_search_requires_source_confirmation(run):
    result, tools, _ = run(
        "Does the project use retries?",
        [
            search("retries", "search_text"),
            finish("unverified"),
            read("caller.py"),
            finish("caller invokes retries"),
        ],
    )
    assert result["status"] == "completed"
    assert "read_file" in tools
    assert "caller invokes" in result["final_answer"]["conclusion"]


def test_credible_contradiction_blocks_early_completion(run):
    step = dict(
        read(),
        new_finding={"claim": "returns 3"},
        hypothesis_update={"description": "retries is absent", "contradicting": ["E2"]},
    )
    result, _, _ = run("Explain retries", [step, finish("no retries")], max_iterations=2)
    assert result["status"] == "partial"
    assert "contradictory" in result["final_answer"]["uncertainty"]


def test_distinct_trace_layers_are_required():
    question = "Trace the CLI to storage"
    state = InvestigationState(goal=question)
    policy = DecisionPolicy()
    for path in ("src/cli/main.py", "src/service.py", "src/util.py"):
        state.add_evidence(EvidenceType.SOURCE, path=path, verified=True)
    assert not policy.should_finish(state, question)
    state.add_evidence(EvidenceType.SOURCE, path="src/database.py", verified=True)
    assert policy.should_finish(state, question)


def test_opening_unrelated_files_cannot_extend_investigation_indefinitely(run, tmp_path):
    steps = [dict(read(), new_finding={"claim": "The default is 3."})]
    for index in range(6):
        name = f"other{index}.py"
        (tmp_path / name).write_text(f"other = {index}")
        steps.append(dict(read(name), missing_information=f"optional background {index}"))
    steps.append(finish("The default is 3."))
    result, tools, prompts = run("Explain retries", steps)
    assert len(tools) == 8
    assert "No new supported findings" in prompts[-1]
    assert result["status"] == "completed"
    assert result["final_answer"]["conclusion"] == "The default is 3."
