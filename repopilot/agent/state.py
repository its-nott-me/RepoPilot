"""
Structured investigation state, hypotheses, findings, and evidence ledger.
Adheres strictly to PRD Section 9, 12, and 13.
"""
from __future__ import annotations

from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class EvidenceType(str, Enum):
    SOURCE = "SOURCE"
    SEARCH = "SEARCH"
    GIT = "GIT"
    TEST = "TEST"
    COMMAND = "COMMAND"
    RAG = "RAG"


class HypothesisStatus(str, Enum):
    OPEN = "open"
    SUPPORTED = "supported"
    REJECTED = "rejected"


class EvidenceItem(BaseModel):
    id: str
    type: EvidenceType
    path: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    commit: Optional[str] = None
    test_identifier: Optional[str] = None
    content_snippet: Optional[str] = None

    # Search evidence metadata
    query: Optional[str] = None
    scope: Optional[str] = None
    match_count: Optional[int] = None
    exhaustive: bool = False
    verified: bool = False


class Finding(BaseModel):
    claim: str
    evidence_ids: List[str] = Field(default_factory=list)


class Hypothesis(BaseModel):
    id: str
    description: str
    supporting_evidence: List[str] = Field(default_factory=list)
    contradicting_evidence: List[str] = Field(default_factory=list)
    status: HypothesisStatus = HypothesisStatus.OPEN


class ToolCallRecord(BaseModel):
    iteration: int
    tool_name: str
    arguments: Dict[str, Any]
    result_summary: str
    timestamp: float


class InvestigationState(BaseModel):
    goal: str
    plan: List[str] = Field(default_factory=list)
    findings: List[Finding] = Field(default_factory=list)
    hypotheses: List[Hypothesis] = Field(default_factory=list)
    evidence: List[EvidenceItem] = Field(default_factory=list)
    tools_used: List[ToolCallRecord] = Field(default_factory=list)
    files_examined: List[str] = Field(default_factory=list)
    tests_run: List[str] = Field(default_factory=list)
    open_questions: List[str] = Field(default_factory=list)
    next_action: str = "retrieve"
    status: str = "investigating"
    stop_reason: Optional[str] = None
    stalled_steps: int = 0
    prior_evidence_count: int = 0
    iteration_count: int = 0
    total_execution_time_sec: float = 0.0

    @property
    def current_evidence(self) -> List[EvidenceItem]:
        return self.evidence[self.prior_evidence_count:]

    def add_evidence(
        self,
        evidence_type: EvidenceType,
        path: Optional[str] = None,
        start_line: Optional[int] = None,
        end_line: Optional[int] = None,
        commit: Optional[str] = None,
        test_identifier: Optional[str] = None,
        content_snippet: Optional[str] = None,
        verified: bool = False,
        query: Optional[str] = None,
        scope: Optional[str] = None,
        match_count: Optional[int] = None,
        exhaustive: bool = False,
    ) -> str:
        """Register a new evidence item and return its unique ID."""
        # Carried evidence can have gaps where unverified candidates were dropped.
        last = max((int(e.id[1:]) for e in self.evidence if e.id[1:].isdigit()), default=0)
        eid = f"E{last + 1}"
        item = EvidenceItem(
            id=eid,
            type=evidence_type,
            path=path,
            start_line=start_line,
            end_line=end_line,
            commit=commit,
            test_identifier=test_identifier,
            content_snippet=content_snippet,
            query=query,
            scope=scope,
            match_count=match_count,
            exhaustive=exhaustive,
            verified=verified,
        )
        self.evidence.append(item)
        return eid

    def mark_evidence_verified(self, evidence_id: str) -> None:
        for ev in self.evidence:
            if ev.id == evidence_id:
                ev.verified = True
                break

    def add_finding(self, claim: str, evidence_ids: List[str]) -> None:
        self.findings.append(Finding(claim=claim, evidence_ids=evidence_ids))

    def add_or_update_hypothesis(
        self,
        description: str,
        hypothesis_id: Optional[str] = None,
        supporting: Optional[List[str]] = None,
        contradicting: Optional[List[str]] = None,
        status: HypothesisStatus = HypothesisStatus.OPEN,
    ) -> str:
        hid = hypothesis_id or f"H{len(self.hypotheses) + 1}"
        for h in self.hypotheses:
            if h.id == hid:
                if supporting:
                    h.supporting_evidence.extend([s for s in supporting if s not in h.supporting_evidence])
                if contradicting:
                    h.contradicting_evidence.extend([c for c in contradicting if c not in h.contradicting_evidence])
                h.status = status
                return hid

        new_h = Hypothesis(
            id=hid,
            description=description,
            supporting_evidence=supporting or [],
            contradicting_evidence=contradicting or [],
            status=status,
        )
        self.hypotheses.append(new_h)
        return hid
