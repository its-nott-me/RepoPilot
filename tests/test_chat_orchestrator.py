"""
Unit and integration tests for multi-turn conversational investigation orchestrator.
"""
from pathlib import Path
import pytest
from demo_repo.setup_demo_repo import create_demo_repository
from repopilot.indexer.index_manager import IndexManager
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.llm_client import DeterministicMockProvider
from repopilot.agent.state import InvestigationState, EvidenceType, Finding


@pytest.fixture(scope="module")
def initialized_repo(tmp_path_factory):
    p = create_demo_repository(str(tmp_path_factory.mktemp("git") / "test_chat_orchestrator_repo"))
    manager = IndexManager(str(p))
    manager.index_repository(force=True)
    return p


def test_orchestrator_multi_turn_context(initialized_repo):
    """Test that orchestrator retains prior turns and verified evidence across conversational queries."""
    orchestrator = InvestigationOrchestrator(
        repo_path=str(initialized_repo),
        llm_client=DeterministicMockProvider(),
    )

    # Turn 1: Initial query
    t1_result = orchestrator.investigate("Trace a request from /login to JWT generation.")
    assert t1_result["status"] == "completed"
    assert "state" in t1_result
    t1_evidence_count = len(t1_result["state"]["evidence"])
    assert t1_evidence_count >= 1

    # Turn 2: Follow-up query passing conversation_history and session_state
    history = [
        {"question": "Trace a request from /login to JWT generation.", "result": t1_result}
    ]
    t2_result = orchestrator.investigate(
        "Which function generates the JWT token?",
        conversation_history=history,
        session_state=t1_result["state"],
    )
    assert t2_result["status"] == "completed"
    # Files examined and verified evidence should be preserved
    assert len(t2_result["state"]["files_examined"]) >= len(t1_result["state"]["files_examined"])
    assert len(t2_result["state"]["evidence"]) >= 1


def test_build_user_prompt_with_prior_turns(initialized_repo):
    """Verify that _build_user_prompt properly embeds prior dialog context."""
    orchestrator = InvestigationOrchestrator(
        repo_path=str(initialized_repo),
        llm_client=DeterministicMockProvider(),
    )
    state = InvestigationState(goal="Follow-up question")
    state.add_evidence(
        evidence_type=EvidenceType.SOURCE,
        path="src/auth.py",
        start_line=10,
        end_line=20,
        verified=True,
    )
    history = [
        {
            "question": "What is the token expiration?",
            "answer": "The expiration is configured to 900 seconds in config.py.",
        }
    ]
    prompt = orchestrator._build_user_prompt(state, [], conversation_history=history)
    assert "Prior Conversational Context:" in prompt
    assert "What is the token expiration?" in prompt
    assert "900 seconds" in prompt
    assert "src/auth.py" in prompt
