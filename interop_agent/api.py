"""HTTP API: ask, inspect, approve/reject, and read traces.

Run:  uvicorn interop_agent.api:app --reload      then open http://127.0.0.1:8000/docs

Identity comes from X-User / X-Tenant / X-Role / X-Purpose headers to keep the
prototype small. In production these come from a verified token, never from
client-supplied headers.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ValidationError

from .agent import SessionState
from .factory import build_agent
from .models import AgentResult, Principal

agent = build_agent(planner=os.environ.get("INTEROP_PLANNER", "offline"), model=os.environ.get("INTEROP_AGENT_MODEL"),
                    state_dir=os.environ.get("INTEROP_STATE_DIR", ".state"), trace_path=".state/api-traces.jsonl")
app = FastAPI(title="interop-agent-prototype",
              description="Synthetic-data agent: permission-aware RAG, tool contracts, approval checkpoints, traces.")


class AskIn(BaseModel):
    question: str


def who(x_user: str, x_tenant: str, x_role: str, x_purpose: str) -> Principal:
    try:
        return Principal(user_id=x_user, tenant_id=x_tenant, role=x_role, purpose=x_purpose)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise HTTPException(400, "invalid identity headers") from exc


def owned(session_id: str, p: Principal) -> SessionState:
    """Only the user who asked can read a session (answer, citations, trace)."""
    state = agent.store.load(session_id)
    if state is None or state.principal.tenant_id != p.tenant_id or state.principal.user_id != p.user_id:
        raise HTTPException(404, "session not found")  # same 404 for missing, other user, other tenant
    return state


def pending(session_id: str, p: Principal) -> SessionState:
    """Approvers may act on a session only if it carries a proposed action in their tenant."""
    state = agent.store.load(session_id)
    if state is None or state.proposed_action is None or state.principal.tenant_id != p.tenant_id:
        raise HTTPException(404, "pending action not found")
    return state


class ActionView(BaseModel):
    """What an approver sees: the action, never the requester's answer or retrieved text."""
    session_id: str
    status: str
    tool: str
    args: dict
    records: int
    requested_by: str
    approvals: list[str]
    required_approvals: int
    request_id: str | None


def view(state: SessionState) -> ActionView:
    a = state.proposed_action
    assert a is not None
    return ActionView(session_id=state.session_id, status=a.status, tool=a.tool, args=a.args, records=a.records,
                      requested_by=a.requested_by, approvals=a.approvals, required_approvals=a.required_approvals,
                      request_id=a.request_id)


@app.post("/ask", response_model=AgentResult)
def ask(body: AskIn, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return agent.ask(who(x_user, x_tenant, x_role, x_purpose), body.question)


@app.get("/sessions/{session_id}", response_model=AgentResult)
def get_session(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return owned(session_id, who(x_user, x_tenant, x_role, x_purpose)).result


@app.get("/actions/{session_id}", response_model=ActionView)
def get_action(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return view(pending(session_id, who(x_user, x_tenant, x_role, x_purpose)))


@app.post("/actions/{session_id}/approve", response_model=ActionView)
def approve(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    p = who(x_user, x_tenant, x_role, x_purpose)
    pending(session_id, p)
    try:
        agent.approve(session_id, p)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return view(pending(session_id, p))


@app.post("/actions/{session_id}/reject", response_model=ActionView)
def reject(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    p = who(x_user, x_tenant, x_role, x_purpose)
    pending(session_id, p)
    try:
        agent.reject(session_id, p)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return view(pending(session_id, p))


@app.get("/sessions/{session_id}/trace")
def trace(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return agent.tracer.get(owned(session_id, who(x_user, x_tenant, x_role, x_purpose)).trace_id)
