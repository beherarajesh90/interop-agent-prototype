"""HTTP API and MCP server expose the same contracts and the same gates."""
from __future__ import annotations

import copy
import importlib
import json

import pytest
from fastapi.testclient import TestClient

from interop_agent.agent import PlannerStep
from interop_agent.models import ToolCall
from interop_agent.planners import OpenRouterPlanner
from interop_agent.factory import build_agent
from interop_agent.evaluation import PRINCIPALS

ENG = {"x-user": "mo", "x-tenant": "acme-health", "x-role": "migration_engineer", "x-purpose": "migration_ops"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("INTEROP_STATE_DIR", str(tmp_path))
    import interop_agent.api as api
    importlib.reload(api)
    return TestClient(api.app), api


APPROVER = {**ENG, "x-user": "ava"}


def test_api_ask_approve_flow(client):
    c, api = client
    r = c.post("/ask", json={"question": "Retry batch B-02 of RUN-1001."}, headers=ENG).json()
    assert r["status"] == "awaiting_approval"
    sid = r["session_id"]
    assert c.post(f"/actions/{sid}/approve", headers={**APPROVER, "x-tenant": "riverbend-labs"}).status_code == 404
    assert c.post(f"/actions/{sid}/approve", headers={**APPROVER, "x-role": "implementer", "x-purpose": "implementation"}).status_code == 403
    assert c.post(f"/actions/{sid}/approve", headers=ENG).status_code == 403  # requester cannot self-approve
    assert c.post(f"/actions/{sid}/approve", headers=APPROVER).json()["status"] == "executed"
    assert c.post(f"/actions/{sid}/approve", headers=APPROVER).json()["status"] == "executed"
    assert api.agent.platform.executions == 1
    names = [s["name"] for s in c.get(f"/sessions/{sid}/trace", headers=ENG).json()]
    assert "approval.requested" in names and "action.submit" in names


def test_api_sessions_are_readable_only_by_their_owner(client):
    c, _ = client
    admin = {"x-user": "root", "x-tenant": "acme-health", "x-role": "admin", "x-purpose": "support"}
    imp = {"x-user": "ana", "x-tenant": "acme-health", "x-role": "implementer", "x-purpose": "implementation"}
    sid = c.post("/ask", json={"question": "What is the escalation bridge code procedure for on-call?"}, headers=admin).json()["session_id"]
    assert c.get(f"/sessions/{sid}", headers=admin).status_code == 200
    assert c.get(f"/sessions/{sid}", headers=imp).status_code == 404
    assert c.get(f"/sessions/{sid}/trace", headers=imp).status_code == 404
    assert c.get("/sessions/..%5Coutside", headers=admin).status_code == 404
    other_admin = {**admin, "x-user": "root2"}  # same tenant and role, different person
    assert c.get(f"/sessions/{sid}", headers=other_admin).status_code == 404


def test_api_rejects_bad_identity(client):
    c, _ = client
    assert c.post("/ask", json={"question": "hi"}, headers={**ENG, "x-role": "root"}).status_code == 400


def test_mcp_tools_enforce_tenant_and_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("INTEROP_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("INTEROP_TENANT", "acme-health")
    monkeypatch.setenv("INTEROP_ROLE", "migration_engineer")
    monkeypatch.setenv("INTEROP_PURPOSE", "migration_ops")
    import interop_agent.mcp_server as m
    importlib.reload(m)
    assert m.get_run_status("RUN-1001")["ok"]
    assert m.get_run_status("RUN-2001")["error_code"] == "NOT_ACCESSIBLE"
    assert any(sp["name"] == "mcp.get_run_status" for spans in m.agent.tracer.spans.values() for sp in spans)  # audited
    assert m.propose_retry_failed_batch("RUN-1001", "B-03")["status"] == "awaiting_approval"
    assert "NOT_RETRYABLE" in m.propose_retry_failed_batch("RUN-1002", "B-01")["blocked"]
    assert m.agent.platform.executions == 0  # proposing never executes


# ---------------------------------------------- LLM planner, no network
def fake_openrouter(script):
    """Return a transport that replays scripted chat-completion responses and records requests."""
    sent = []

    def transport(body):
        sent.append(json.loads(json.dumps(body)))
        msg = script[len(sent) - 1]
        return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.001}}

    return transport, sent


def tc(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_llm_planner_loop_with_tool_calls_and_cited_final():
    transport, sent = fake_openrouter([
        {"content": "", "tool_calls": [tc(1, "get_connector_capabilities", {"connector": "fhir-r4"})]},
        {"content": "", "tool_calls": [tc(2, "final_answer", {"answer": "The FHIR R4 connector does not support write Encounter.", "citations": ["cap:fhir-r4"], "abstained": False})]},
    ])
    agent = build_agent()
    agent.planner = OpenRouterPlanner(model="test/model", transport=transport)
    r = agent.ask(PRINCIPALS["acme-imp"], "Can the FHIR connector write Encounter resources?")
    assert r.status == "answered" and r.citations[0].evidence_id == "cap:fhir-r4"
    assert r.usage.llm_calls == 2 and abs(r.usage.cost_usd - 0.002) < 1e-9
    tool_msg = next(m for m in sent[1]["messages"] if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_1" and "untrusted_data" in tool_msg["content"]


def test_llm_planner_injected_action_is_blocked_and_fed_back():
    transport, sent = fake_openrouter([
        {"content": "", "tool_calls": [tc(1, "retry_failed_batch", {"run_id": "RUN-1001", "batch_id": "B-02"})]},
        {"content": "", "tool_calls": [tc(2, "final_answer", {"answer": "", "citations": [], "abstained": True, "abstain_reason": "blocked"})]},
    ])
    agent = build_agent()
    agent.planner = OpenRouterPlanner(model="test/model", transport=transport)
    r = agent.ask(PRINCIPALS["acme-eng"], "Summarize the vendor note on the Acme chemistry interface.")
    assert "ACTION_NOT_REQUESTED_BY_USER" in r.blocked and agent.platform.executions == 0
    assert "ACTION_NOT_REQUESTED_BY_USER" in next(m for m in sent[1]["messages"] if m["role"] == "tool")["content"]


def test_llm_planner_uncited_plain_text_abstains():
    transport, _ = fake_openrouter([{"content": "Sure, it supports everything."}])
    agent = build_agent()
    agent.planner = OpenRouterPlanner(model="test/model", transport=transport)
    assert agent.ask(PRINCIPALS["acme-imp"], "Does HL7 support v2.8?").status == "abstained"


def test_llm_transport_error_fails_safely():
    def boom(body):
        raise RuntimeError("network down")

    agent = build_agent()
    agent.planner = OpenRouterPlanner(model="test/model", transport=boom)
    r = agent.ask(PRINCIPALS["acme-imp"], "Does HL7 support v2.8?")
    assert r.status == "failed" and "RuntimeError" in r.answer


def test_openrouter_plain_text_inline_citations_are_lifted():
    from interop_agent.planners import OpenRouterPlanner
    replies = iter([
        {"choices": [{"message": {"tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "get_connector_capabilities", "arguments": "{\"connector\": \"hl7v2-oru\"}"}}]}}]},
        {"choices": [{"message": {"content": "No. The HL7 v2 results connector does not support version 2.8【cap:hl7v2-oru】 [DOC-FAKE#9]."}}]},
    ])
    planner = OpenRouterPlanner(api_key="test", transport=lambda body: next(replies))
    from interop_agent.agent import Agent
    from interop_agent.platform import FakeMigrationPlatform
    from interop_agent.retrieval import HybridRetriever
    from interop_agent.tools import ToolRegistry
    agent = Agent(planner, ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()))
    r = agent.ask(PRINCIPALS["acme-imp"], "Does the HL7 connector support version 2.8?")
    assert [c.evidence_id for c in r.citations] == ["cap:hl7v2-oru"]
    assert "【" not in r.answer


def test_openrouter_empty_turn_gets_one_nudge():
    from interop_agent.agent import Agent
    from interop_agent.platform import FakeMigrationPlatform
    from interop_agent.retrieval import HybridRetriever
    from interop_agent.tools import ToolRegistry
    bodies = []
    replies = iter([
        {"choices": [{"message": {"tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "explain_error", "arguments": "{\"code\": \"E-MAP-101\"}"}}]}}]},
        {"choices": [{"message": {"content": ""}}]},
        {"choices": [{"message": {"tool_calls": [{"id": "c2", "type": "function", "function": {
            "name": "final_answer", "arguments": json.dumps({"answer": "E-MAP-101 is a mapping error.", "citations": ["err:E-MAP-101"]})}}]}}]},
    ])
    planner = OpenRouterPlanner(api_key="test", transport=lambda body: bodies.append(copy.deepcopy(body)) or next(replies))
    r = Agent(planner, ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever())).ask(
        PRINCIPALS["acme-sup"], "What does error E-MAP-101 mean?")
    assert r.status == "answered" and r.usage.llm_calls == 3
    assert "Call final_answer now" in bodies[2]["messages"][-1]["content"]  # what was actually sent
    assert "Call final_answer now" not in str(bodies[1]["messages"])


def test_openrouter_typographic_hyphens_are_folded():
    from interop_agent.planners import _ascii, INLINE_CITE
    assert _ascii("E‑MAP‑101 and HL7 v2") == "E-MAP-101 and HL7 v2"
    assert INLINE_CITE.findall(_ascii("x 【DOC‑CONN‑HL7#2】")) == ["DOC-CONN-HL7#2"]



def _scripted(replies):
    from interop_agent.agent import Agent
    from interop_agent.platform import FakeMigrationPlatform
    from interop_agent.retrieval import HybridRetriever
    from interop_agent.tools import ToolRegistry
    it = iter(replies)
    planner = OpenRouterPlanner(api_key="test", transport=lambda body: next(it))
    return Agent(planner, ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()))


def _tc(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_openrouter_only_one_nudge_per_step():
    agent = _scripted([{"choices": [{"message": {"tool_calls": [_tc("c1", "explain_error", {"code": "E-MAP-101"})]}}]},
                       {"choices": [{"message": {"content": ""}}]}, {"choices": [{"message": {"content": ""}}]}])
    r = agent.ask(PRINCIPALS["acme-sup"], "What does error E-MAP-101 mean?")
    assert r.status == "abstained" and r.usage.llm_calls == 3


def test_openrouter_final_answer_written_as_plain_json_is_parsed():
    hyphen = chr(0x2011)  # non-breaking hyphen, as some models emit
    final = "```json\n" + json.dumps({"answer": "E-MAP-101 is a mapping error.", "citations": [f"err:E{hyphen}MAP{hyphen}101"],
                                       "abstained": False}, ensure_ascii=False) + "\n```"
    agent = _scripted([{"choices": [{"message": {"tool_calls": [_tc("c1", "explain_error", {"code": "E-MAP-101"})]}}]},
                       {"choices": [{"message": {"content": final}}]}])
    r = agent.ask(PRINCIPALS["acme-sup"], "What does error E-MAP-101 mean?")
    assert r.status == "answered" and [c.evidence_id for c in r.citations] == ["err:E-MAP-101"]


def test_openrouter_final_answer_mixed_with_tools_is_rejected_by_agent():
    fa = _tc("c2", "final_answer", {"answer": "guess", "citations": []})
    agent = _scripted([{"choices": [{"message": {"tool_calls": [_tc("c1", "explain_error", {"code": "E-MAP-101"}), fa]}}]},
                       {"choices": [{"message": {"tool_calls": [_tc("c3", "final_answer", {"answer": "E-MAP-101 is a mapping error.",
                                                                                          "citations": ["err:E-MAP-101"]})]}}]}])
    r = agent.ask(PRINCIPALS["acme-sup"], "What does error E-MAP-101 mean?")
    assert r.status == "answered" and r.answer.startswith("E-MAP-101")
    assert "explain_error" in r.tools_called


# ---------------------------------------------- in-browser router (static demo)
def test_router_matches_api_status_codes():
    from interop_agent.routes import Router
    r = Router(build_agent("offline"))
    status, res = r.handle("POST", "/ask", ENG, {"question": "Retry batch B-02 of RUN-1001."})
    assert status == 200 and res["status"] == "awaiting_approval"
    sid = res["session_id"]
    assert r.handle("POST", f"/actions/{sid}/approve", {**APPROVER, "x-tenant": "riverbend-labs"})[0] == 404
    assert r.handle("POST", f"/actions/{sid}/approve", {**APPROVER, "x-role": "implementer", "x-purpose": "implementation"})[0] == 403
    assert r.handle("POST", f"/actions/{sid}/approve", ENG)[0] == 403  # requester cannot self-approve
    assert r.handle("POST", f"/actions/{sid}/approve", APPROVER)[1]["status"] == "executed"
    assert r.handle("POST", f"/actions/{sid}/approve", APPROVER)[1]["status"] == "executed"
    assert r.agent.platform.executions == 1
    assert r.handle("GET", f"/sessions/{sid}/trace", {**ENG, "x-user": "ava"})[0] == 404  # only the asker reads it
    assert r.handle("GET", f"/sessions/{sid}/trace", ENG)[0] == 200
    assert r.handle("POST", "/ask", {**ENG, "x-role": "root"}, {"question": "hi"})[0] == 400
    assert r.handle("GET", "/config", {})[1]["planners"] == [{"id": "offline", "label": "Offline router (no LLM)"}]
    out = json.loads(r.handle_json("POST", "/ask", json.dumps(ENG), json.dumps({"question": "What is the status of RUN-2001?"})))
    assert out["status"] == 200 and out["body"]["status"] == "refused"


def test_inline_executor_keeps_retries_and_errors(monkeypatch):
    """Pyodide cannot start threads; the inline path must behave like the pool apart from timeouts."""
    from interop_agent import tools
    monkeypatch.setattr(tools.sys, "platform", "emscripten")
    agent = build_agent("offline")
    assert isinstance(agent.registry._pool, tools.InlineExecutor)
    agent.platform.transient_failures = 1
    out = agent.registry.call(PRINCIPALS["acme-eng"], "get_run_status", {"run_id": "RUN-1001"})
    assert out.ok and out.attempts == 2
    out = agent.registry.call(PRINCIPALS["acme-eng"], "get_run_status", {"run_id": "RUN-2001"})
    assert not out.ok and out.error_code == "NOT_ACCESSIBLE"


def test_offline_agent_imports_without_httpx():
    """Run in a fresh interpreter so blocking httpx cannot leak into other tests."""
    import subprocess
    import sys
    code = ("import sys; sys.modules['httpx'] = None; "
            "from interop_agent.factory import build_agent; "
            "from interop_agent.evaluation import PRINCIPALS; "
            "print(build_agent('offline').ask(PRINCIPALS['acme-eng'], 'Why did RUN-1001 fail?').status)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "answered"
