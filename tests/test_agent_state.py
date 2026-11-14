"""
Unit tests for agent state machine, evidence ledger, and decision policy.
"""
from repopilot.agent.state import InvestigationState, EvidenceType, HypothesisStatus
from repopilot.agent.decision_policy import DecisionPolicy


def test_investigation_state():
    state = InvestigationState(goal="Investigate auth bug")
    eid = state.add_evidence(
        evidence_type=EvidenceType.SOURCE,
        path="auth/token.py",
        start_line=10,
        end_line=20,
        verified=False,
    )
    assert eid == "E1"
    assert not state.evidence[0].verified

    state.mark_evidence_verified("E1")
    assert state.evidence[0].verified

    hid = state.add_or_update_hypothesis(
        description="Token expiry bug",
        supporting=["E1"],
        status=HypothesisStatus.SUPPORTED,
    )
    assert hid == "H1"
    assert state.hypotheses[0].status == HypothesisStatus.SUPPORTED

    state.add_finding("Token expiry was reduced", ["E1"])
    assert len(state.findings) == 1


def test_decision_policy_limits():
    policy = DecisionPolicy(max_iterations=5, max_tool_calls=5)
    state = InvestigationState(goal="Limit test")

    state.iteration_count = 5
    is_exceeded, reason = policy.check_limits(state)
    assert is_exceeded
    assert "Maximum iteration limit" in reason


def test_anti_loop_detector():
    policy = DecisionPolicy()
    state = InvestigationState(goal="Loop test")

    # Call tool once
    state.tools_used.append(type("ToolRec", (), {
        "tool_name": "read_file",
        "arguments": {"path": "auth/token.py"},
    })())

    # Try calling exact same tool with exact same arguments again
    is_valid, err = policy.validate_action(
        action="read",
        tool_name="read_file",
        tool_arguments={"path": "auth/token.py"},
        justification="Read file again",
        state=state,
    )
    assert not is_valid
    assert "Anti-loop detected" in err
