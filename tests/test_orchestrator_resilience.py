"""Regression coverage for evidence anchoring and provider outages."""
from repopilot.agent.llm_client import BaseLLMClient
from repopilot.agent.orchestrator import InvestigationOrchestrator
from repopilot.indexer.index_manager import IndexManager


class SameStepCandidateFindingClient(BaseLLMClient):
    def __init__(self):
        self.calls = 0

    def call(self, system_prompt, user_prompt):
        self.calls += 1
        if self.calls == 1:
            return {"action": "read", "tool_name": "read_file", "tool_arguments": {"path": "module.py", "start_line": 1, "end_line": 2}, "justification": "Verify source.", "new_finding": {"claim": "module.py defines search_code", "evidence_ids": ["E1"]}, "is_final": False}
        return {"action": "finish", "tool_name": None, "tool_arguments": {}, "justification": "Enough evidence.", "new_finding": None, "is_final": True, "final_response": {"conclusion": "done", "investigation": "read", "evidence": "module.py:1-2", "uncertainty": "None."}}


class UnavailableClient(BaseLLMClient):
    def call(self, system_prompt, user_prompt):
        raise RuntimeError("HTTP 503 Service Unavailable")


def _make_repo(tmp_path):
    (tmp_path / "module.py").write_text("def search_code():\n    return 'ok'\n", encoding="utf-8")
    IndexManager(str(tmp_path)).index_repository(force=True)
    return tmp_path


def test_same_step_read_anchors_candidate_citation_to_verified_evidence(tmp_path):
    result = InvestigationOrchestrator(str(_make_repo(tmp_path)), llm_client=SameStepCandidateFindingClient()).investigate("What does search_code do?")
    assert result["status"] == "completed"
    finding = result["state"]["findings"][0]
    assert finding["evidence_ids"] != ["E1"]
    assert all(e["verified"] for e in result["state"]["evidence"] if e["id"] in finding["evidence_ids"])


def test_provider_503_returns_verified_fallback_evidence(tmp_path):
    result = InvestigationOrchestrator(str(_make_repo(tmp_path)), llm_client=UnavailableClient()).investigate("What does search_code do?")
    assert result["status"] == "completed"
    assert any(e["verified"] and e["path"] == "module.py" for e in result["state"]["evidence"])
