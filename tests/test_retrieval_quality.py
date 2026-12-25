"""Small independent corpus for retrieval regressions. No network or API keys."""

import pytest

from repopilot.agent.llm_client import DeterministicMockProvider
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.indexer.embedding import DeterministicCodeEmbedding, get_embedding_generator
from repopilot.indexer.index_manager import IndexManager
from repopilot.mcp_server.server import ToolExecutor
from repopilot.query import tokens
from repopilot.storage.sqlite_store import SQLiteCodeStore


@pytest.fixture
def corpus(tmp_path):
    files = {
        "src/billing.py": "def apply_discount(cart):\n    return cart.total * 0.9\n",
        "src/upload.py": "def readHTTPHeader(request):\n    return request.headers\n",
        "src/settings.py": "class Options:\n    max_upload_bytes = 3000\n",
        "tests/test_prices.py": "def test_apply_discount():\n    assert apply_discount(cart)\n",
        "tests/test_upload.py": "def readHTTPHeader(request):\n    return 'stub'\n",
    }
    for path, contents in files.items():
        f = tmp_path / path
        f.parent.mkdir(exist_ok=True)
        f.write_text(contents, encoding="utf8")
    store = SQLiteCodeStore(":memory:")
    manager = IndexManager(str(tmp_path), store=store)
    manager.index_repository()
    yield manager, ToolExecutor(str(tmp_path), store=store)
    store.close()


def test_code_tokens():
    assert {"max_upload_bytes", "max", "upload", "bytes", "read", "http", "header"} <= set(
        tokens("self.max_upload_bytes=readHTTPHeader(x)")
    )


def test_definition_before_test_double_and_respects_scope(corpus):
    _, tools = corpus
    query = "Where is readHTTPHeader defined?"
    hits = tools.execute("search_code", {"query": query, "limit": 3})["candidates"]
    assert hits[0]["file_path"] == "src/upload.py"
    assert len(hits[0]["preview"].splitlines()) == 2
    assert len(set((h["file_path"], h["start_line"]) for h in hits)) == len(hits)
    assert all(
        h["file_path"].startswith("tests/")
        for h in tools.execute("search_code", {"query": query, "path": "tests/"})["candidates"]
    )
    assert not tools.execute("search_code", {"query": query, "language": "java"})["candidates"]


def test_natural_language_and_test_intent(corpus):
    _, tools = corpus
    for query, expected in [
        ("How much is the maximum upload size in bytes?", "src/settings.py"),
        ("Where is apply_discount defined?", "src/billing.py"),
        ("Which tests cover apply_discount?", "tests/test_prices.py"),
    ]:
        hits = tools.execute("search_code", {"query": query, "limit": 1})["candidates"]
        assert hits[0]["file_path"] == expected, query


def test_literal_fallback_after_new_unindexed_definition(corpus):
    manager, tools = corpus
    (manager.repo_path / "fresh.py").write_text("def compute_tax():\n    return 4\n")
    result = InvestigationOrchestrator(
        str(manager.repo_path), DeterministicMockProvider(), tools
    ).investigate("Where is compute_tax defined?")
    assert result["status"] == "completed"
    assert "fresh.py:1" in result["final_answer"]["conclusion"]
    assert [t["tool_name"] for t in result["state"]["tools_used"]] == [
        "search_code",
        "search_text",
        "read_file",
    ]


def test_non_demo_trace_never_runs_fixture_script(corpus):
    manager, tools = corpus
    result = InvestigationOrchestrator(
        str(manager.repo_path), DeterministicMockProvider(), tools
    ).investigate("Trace the apply_discount call path")
    assert result["status"] == "partial"
    assert "src/billing.py" in result["state"]["files_examined"]
    assert "auth/handler.py" not in str(result)
    assert len(result["state"]["tools_used"]) <= 4


def test_embedding_change_reindexes_unchanged_files(corpus):
    manager, _ = corpus
    assert manager.index_repository()["files_indexed"] == 0
    manager.embedding_gen = DeterministicCodeEmbedding(dim=128)
    assert manager.index_repository()["files_indexed"] == 5
    assert manager.index_repository()["files_indexed"] == 0


def test_explicit_embedding_configuration_never_silently_falls_back():
    with pytest.raises(ValueError):
        get_embedding_generator("unrecognized")


def test_coverage_is_limited_to_visible_lines(tmp_path):
    (tmp_path / "long.py").write_text("pass\n" * 160 + "actual_value = 900\n")
    from unittest.mock import Mock

    llm = Mock()
    llm.call.side_effect = [
        {"action": "read", "tool_name": "read_file", "tool_arguments": {"path": "long.py", "start_line": 1}},
        {
            "action": "read",
            "tool_name": "read_file",
            "missing_information": "Find the actual value",
            "tool_arguments": {"path": "long.py", "start_line": 150, "end_line": 161},
        },
        {"action": "finish", "final_response": {"conclusion": "900"}},
    ]
    store = SQLiteCodeStore(":memory:")
    agent = InvestigationOrchestrator(str(tmp_path), llm, ToolExecutor(str(tmp_path), store=store))
    result = agent.investigate("What is actual_value?")
    store.close()
    assert result["status"] == "completed"
    assert [
        (e["start_line"], e["end_line"]) for e in result["state"]["evidence"] if e["type"] == "SOURCE"
    ] == [(1, 100), (150, 161)]
    assert "161: actual_value = 900" in llm.call.call_args.args[1]


def test_search_preview_is_not_a_valid_final_citation(corpus):
    from unittest.mock import Mock

    manager, tools = corpus
    llm = Mock()
    llm.call.side_effect = [
        {"action": "read", "tool_name": "read_file", "tool_arguments": {"path": "src/upload.py"}},
        {"action": "finish", "final_response": {"conclusion": "Discount", "evidence": "src/billing.py:1-2"}},
        {"action": "read", "tool_name": "read_file", "tool_arguments": {"path": "src/billing.py"}},
        {
            "action": "finish",
            "final_response": {"conclusion": "10% discount", "evidence": "src/billing.py:1-2"},
        },
    ]
    result = InvestigationOrchestrator(str(manager.repo_path), llm, tools).investigate(
        "Explain apply_discount"
    )
    assert result["status"] == "completed"
    assert result["final_answer"]["conclusion"] == "10% discount"
    assert "Unverified citation" in llm.call.call_args_list[2].args[1]
