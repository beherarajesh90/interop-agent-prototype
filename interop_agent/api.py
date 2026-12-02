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
from pydantic import BaseModel

from . import routes
from .agent import Agent
from .factory import build_agent, load_dotenv
from .models import AgentResult, Principal
from .planners import OpenRouterPlanner
from .routes import ActionView

agent = build_agent(planner=os.environ.get("INTEROP_PLANNER", "offline"), model=os.environ.get("INTEROP_AGENT_MODEL"),
                    state_dir=os.environ.get("INTEROP_STATE_DIR", ".state"), trace_path=".state/api-traces.jsonl")
# Optional second planner for the demo UI. It shares tools, platform, session store and tracer with `agent`,
# so approvals, idempotency and traces behave the same whichever planner answered.
load_dotenv()
llm_agent: Agent | None = None
if os.environ.get("OPENROUTER_API_KEY") and agent.planner.name == "offline-router":
    llm_agent = Agent(OpenRouterPlanner(model=os.environ.get("INTEROP_AGENT_MODEL")), agent.registry,
                      tracer=agent.tracer, store=agent.store)
router = routes.Router(agent, llm_agent)
WEB = Path(__file__).resolve().parent / "web" / "index.html"
app = FastAPI(title="interop-agent-prototype",
              description="Synthetic-data agent: permission-aware RAG, tool contracts, approval checkpoints, traces.")


class AskIn(BaseModel):
    question: str


def http(fn, *args):
    """Run a shared route function and turn its ApiError into an HTTP error."""
    try:
        return fn(*args)
    except routes.ApiError as exc:
        raise HTTPException(exc.status, exc.detail) from exc


def who(x_user: str, x_tenant: str, x_role: str, x_purpose: str) -> Principal:
    return http(routes.principal, x_user, x_tenant, x_role, x_purpose)


@app.get("/", include_in_schema=False)
def ui():
    return FileResponse(WEB)


@app.get("/config")
def config():
    return router.handle("GET", "/config", {})[1]


@app.post("/ask", response_model=AgentResult)
def ask(body: AskIn, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header(),
        x_planner: str = Header("offline")):
    chosen = llm_agent if (x_planner == "llm" and llm_agent is not None) else agent
    return chosen.ask(who(x_user, x_tenant, x_role, x_purpose), body.question)


@app.get("/sessions/{session_id}", response_model=AgentResult)
def get_session(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return http(routes.owned, agent, session_id, who(x_user, x_tenant, x_role, x_purpose)).result


@app.get("/actions/{session_id}", response_model=ActionView)
def get_action(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return routes.view(http(routes.pending, agent, session_id, who(x_user, x_tenant, x_role, x_purpose)))


@app.post("/actions/{session_id}/approve", response_model=ActionView)
def approve(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return http(routes.decide, agent, session_id, who(x_user, x_tenant, x_role, x_purpose), True)


@app.post("/actions/{session_id}/reject", response_model=ActionView)
def reject(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return http(routes.decide, agent, session_id, who(x_user, x_tenant, x_role, x_purpose), False)


@app.get("/sessions/{session_id}/trace")
def trace(session_id: str, x_user: str = Header(), x_tenant: str = Header(), x_role: str = Header(), x_purpose: str = Header()):
    return agent.tracer.get(http(routes.owned, agent, session_id, who(x_user, x_tenant, x_role, x_purpose)).trace_id)
