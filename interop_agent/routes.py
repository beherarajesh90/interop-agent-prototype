"""Request handling shared by the HTTP API (api.py) and the in-browser demo (Pyodide).

The access rules live here once, so the server and the static demo cannot drift:
only the asker can read a session, approvers see only actions in their own tenant,
and a refused approval is a 403. Nothing here imports FastAPI.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ValidationError

from .agent import Agent, SessionState
from .models import Principal


class ApiError(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status, self.detail = status, detail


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


def principal(user: str, tenant: str, role: str, purpose: str) -> Principal:
    try:
        return Principal(user_id=user, tenant_id=tenant, role=role, purpose=purpose)  # type: ignore[arg-type]
    except ValidationError as exc:
        raise ApiError(400, "invalid identity headers") from exc


def owned(agent: Agent, session_id: str, p: Principal) -> SessionState:
    """Only the user who asked can read a session (answer, citations, trace)."""
    state = agent.store.load(session_id)
    if state is None or state.principal.tenant_id != p.tenant_id or state.principal.user_id != p.user_id:
        raise ApiError(404, "session not found")  # same 404 for missing, other user, other tenant
    return state


def pending(agent: Agent, session_id: str, p: Principal) -> SessionState:
    """Approvers may act on a session only if it carries a proposed action in their tenant."""
    state = agent.store.load(session_id)
    if state is None or state.proposed_action is None or state.principal.tenant_id != p.tenant_id:
        raise ApiError(404, "pending action not found")
    return state


def view(state: SessionState) -> ActionView:
    a = state.proposed_action
    assert a is not None
    return ActionView(session_id=state.session_id, status=a.status, tool=a.tool, args=a.args, records=a.records,
                      requested_by=a.requested_by, approvals=a.approvals, required_approvals=a.required_approvals,
                      request_id=a.request_id)


def decide(agent: Agent, session_id: str, p: Principal, approve: bool) -> ActionView:
    pending(agent, session_id, p)
    try:
        (agent.approve if approve else agent.reject)(session_id, p)
    except PermissionError as exc:
        raise ApiError(403, str(exc)) from exc
    return view(pending(agent, session_id, p))


class Router:
    """Plain-Python dispatcher with the same paths and status codes as the HTTP API.

    Known differences from FastAPI, none of which the UI relies on: missing identity headers
    give 400 here (FastAPI: 422), a missing question gives a string detail, and identity is
    checked before an unknown method, so that case can be 400 instead of 405.

    The static demo calls ``handle`` from JavaScript instead of ``fetch``; api.py serves the
    same functions over HTTP.
    """

    def __init__(self, agent: Agent, llm_agent: Agent | None = None) -> None:
        self.agent, self.llm_agent = agent, llm_agent

    def handle(self, method: str, path: str, headers: dict[str, str], body: dict[str, Any] | None = None) -> tuple[int, Any]:
        try:
            return 200, self._route(method.upper(), path, {k.lower(): v for k, v in headers.items()}, body or {})
        except ApiError as exc:
            return exc.status, {"detail": exc.detail}

    def handle_json(self, method: str, path: str, headers_json: str, body_json: str = "") -> str:
        """JSON in, JSON out: the entry point the browser calls through Pyodide."""
        status, payload = self.handle(method, path, json.loads(headers_json), json.loads(body_json) if body_json else None)
        return json.dumps({"status": status, "body": payload}, default=str)

    def _who(self, h: dict[str, str]) -> Principal:
        return principal(h.get("x-user", ""), h.get("x-tenant", ""), h.get("x-role", ""), h.get("x-purpose", ""))

    def _route(self, method: str, path: str, h: dict[str, str], body: dict[str, Any]) -> Any:
        if method == "GET" and path == "/config":
            planners = [{"id": "offline", "label": "Offline router (no LLM)"}]
            if self.llm_agent is not None:
                planners.append({"id": "llm", "label": f"LLM: {self.llm_agent.planner.model}"})  # type: ignore[attr-defined]
            return {"planners": planners}
        if method == "POST" and path == "/ask":
            question = body.get("question")
            if not isinstance(question, str):
                raise ApiError(422, "question is required")
            chosen = self.llm_agent if (h.get("x-planner") == "llm" and self.llm_agent is not None) else self.agent
            return chosen.ask(self._who(h), question).model_dump(mode="json")
        m = re.fullmatch(r"/(sessions|actions)/([^/]+)(?:/(trace|approve|reject))?", path)
        if m is None:
            raise ApiError(404, "not found")
        kind, sid, sub = m.groups()
        p = self._who(h)
        if kind == "sessions" and method == "GET" and sub is None:
            return owned(self.agent, sid, p).result.model_dump(mode="json")
        if kind == "sessions" and method == "GET" and sub == "trace":
            return self.agent.tracer.get(owned(self.agent, sid, p).trace_id)
        if kind == "actions" and method == "GET" and sub is None:
            return view(pending(self.agent, sid, p)).model_dump(mode="json")
        if kind == "actions" and method == "POST" and sub in ("approve", "reject"):
            return decide(self.agent, sid, p, approve=sub == "approve").model_dump(mode="json")
        raise ApiError(405, "method not allowed")
