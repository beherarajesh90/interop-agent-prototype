"""HTTP API: ask, inspect, approve/reject, and read traces.

Run:  python -m interop_agent.serve        then open http://127.0.0.1:8000 (live demo UI) or /docs

Identity comes from X-User / X-Tenant / X-Role / X-Purpose headers to keep the
prototype small. In production these come from a verified token, never from
client-supplied headers.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError

from .agent import Agent, SessionState
from .factory import build_agent, load_dotenv
from .models import AgentResult, Principal
from .planners import OpenRouterPlanner

agent = build_agent(planner=os.environ.get("INTEROP_PLANNER", "offline"), model=os.environ.get("INTEROP_AGENT_MODEL"),
                    state_dir=os.environ.get("INTEROP_STATE_DIR", ".state"), trace_path=".state/api-traces.jsonl")
# Optional second planner for the demo UI. It shares tools, platform, session store and tracer with `agent`,
# so approvals, idempotency and traces behave the same whichever planner answered.
load_dotenv()
llm_agent: Agent | None = None
if os.environ.get("OPENROUTER_API_KEY") and agent.planner.name == "offline-router":
    llm_agent = Agent(OpenRouterPlanner(model=os.environ.get("INTEROP_AGENT_MODEL")), agent.registry,
                      tracer=agent.tracer, store=agent.store)
WEB = Path(__file__).resolve().parent / "web" / "index.html"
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


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(WEB)


@app.get("/config")
def config():
    planners = [{"id": "offline", "label": "Offline router (no LLM)"}]
    if llm_agent is not None:
        planners.append({"id": "llm", "label": f"LLM: {llm_agent.planner.model}"})  # type: ignore[attr-defined]
    return {"planners": planners}


@app.post("/ask", response_model=AgentResult)
def ask(body: AskIn, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header(),
        x_planner: str = Header("offline")):
    chosen = llm_agent if (x_planner == "llm" and llm_agent is not None) else agent
    return chosen.ask(who(x_user, x_tenant, x_role, x_purpose), body.question)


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
