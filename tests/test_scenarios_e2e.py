"""
End-to-End integration tests for PRD Section 19 Demonstration Scenarios:
- Scenario 1: Code Tracing (/login -> JWT)
- Scenario 2: Debugging Failing Test (testLoginWithExpiredToken)
- Scenario 3: Change Investigation (v1.0.0 vs v1.1.0)
"""
from pathlib import Path
import pytest
from demo_repo.setup_demo_repo import create_demo_repository
from repopilot.indexer.index_manager import IndexManager
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.agent.llm_client import DeterministicMockProvider


@pytest.fixture(scope="module")
def initialized_repo(tmp_path_factory):
    p = create_demo_repository(str(tmp_path_factory.mktemp("git") / "test_e2e_repo"))
    manager = IndexManager(str(p))
    manager.index_repository(force=True)
    return p


def test_scenario_1_code_tracing(initialized_repo):
    orchestrator = InvestigationOrchestrator(
        repo_path=str(initialized_repo),
        llm_client=DeterministicMockProvider(),
    )
    result = orchestrator.investigate("Trace a request from /login to JWT generation.")
    assert result["status"] == "completed"
    assert "final_answer" in result
    ans = result["final_answer"]
    assert "login" in ans["conclusion"].lower()
    assert "jwt" in ans["conclusion"].lower()
    assert len(result["state"]["evidence"]) >= 1


def test_scenario_2_failure_investigation(initialized_repo):
    orchestrator = InvestigationOrchestrator(
        repo_path=str(initialized_repo),
        llm_client=DeterministicMockProvider(),
    )
    result = orchestrator.investigate("Why is testLoginWithExpiredToken failing?")
    assert result["status"] == "completed"
    ans = result["final_answer"]
    assert "900" in ans["conclusion"] or "expiration" in ans["conclusion"].lower()
    # Verified evidence must include test execution
    test_evidence = [e for e in result["state"]["evidence"] if e["type"] == "TEST"]
    assert len(test_evidence) >= 1
    assert test_evidence[0]["verified"] is True


def test_scenario_3_change_investigation(initialized_repo):
    orchestrator = InvestigationOrchestrator(
        repo_path=str(initialized_repo),
        llm_client=DeterministicMockProvider(),
    )
    result = orchestrator.investigate("What changed in authentication between v1.0.0 and v1.1.0?")
    assert result["status"] == "completed"
    ans = result["final_answer"]
    assert "rs256" in ans["conclusion"].lower() or "expiry" in ans["conclusion"].lower()
    git_evidence = [e for e in result["state"]["evidence"] if e["type"] == "GIT"]
    assert len(git_evidence) >= 1
