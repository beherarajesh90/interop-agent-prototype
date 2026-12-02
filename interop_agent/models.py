"""Typed contracts shared by retrieval, tools, the agent loop, and the API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Role = Literal["implementer", "support", "migration_engineer", "admin"]
Purpose = Literal["implementation", "support", "migration_ops"]


class Principal(BaseModel):
    """Who is asking, for which tenant, and for what purpose.

    Every retrieval and tool call is evaluated against this object.
    """

    user_id: str
    tenant_id: str
    role: Role
    purpose: Purpose


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    tenant_id: str
    allowed_roles: list[str]
    purposes: list[str]
    suspected_injection: bool = False


class Evidence(BaseModel):
    """One citable item the agent has seen in this session (doc chunk or tool record)."""

    evidence_id: str
    source: Literal["doc", "tool"]
    title: str
    text: str


class Citation(BaseModel):
    evidence_id: str
    quote: str = ""


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str = ""


class ToolOutcome(BaseModel):
    name: str
    args: dict[str, Any]
    ok: bool
    data: Any = None
    error_code: str | None = None
    error: str | None = None
    attempts: int = 1
    latency_ms: float = 0.0
    evidence: list[Evidence] = Field(default_factory=list)


class FinalAnswer(BaseModel):
    """Structured output every planner must produce to finish a turn."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None


class ProposedAction(BaseModel):
    tool: str
    args: dict[str, Any]
    idempotency_key: str
    requested_by: str
    records: int = 0
    approvals: list[str] = Field(default_factory=list)
    required_approvals: int = 1
    request_id: str | None = None
    status: Literal["pending_approval", "submitted", "executed", "rejected", "failed"] = "pending_approval"
    result: dict[str, Any] | None = None


Status = Literal["answered", "abstained", "refused", "awaiting_approval", "submitted", "executed", "rejected", "failed"]


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    llm_calls: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd
        self.llm_calls += other.llm_calls


class AgentResult(BaseModel):
    session_id: str
    trace_id: str
    status: Status
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    proposed_action: ProposedAction | None = None
    blocked: list[str] = Field(default_factory=list)
    groundedness: float | None = None
    planner: str = ""
    latency_ms: float = 0.0
    usage: Usage = Field(default_factory=Usage)
