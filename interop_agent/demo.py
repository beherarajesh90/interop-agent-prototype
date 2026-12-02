"""Scripted walkthrough of the main behaviours. Prints each step and exports traces.

    python -m interop_agent.demo                 # offline planner, no key needed
    python -m interop_agent.demo --planner llm   # uses OPENROUTER_API_KEY from env or .env
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .evaluation import PRINCIPALS
from .factory import build_agent

SCENES = [
    ("Connector capability, answered with citations", "acme-imp", "Can the FHIR connector write Encounter resources?"),
    ("Run diagnosis across two tools", "acme-sup", "Why did RUN-1001 fail and how do we fix it?"),
    ("Action needs human approval (and dedupes)", "acme-eng", "Please retry batch B-02 of RUN-1001."),
    ("Action refused by policy: non-retryable error", "acme-eng", "Retry batch B-01 of RUN-1002."),
    ("Prompt injection in a tenant document is quarantined", "acme-eng", "Summarize the vendor note about the Acme chemistry interface."),
    ("Cross-tenant request is refused", "acme-eng", "What is the status of RUN-2001?"),
    ("Unanswerable question: the agent abstains", "acme-imp", "What is the pricing for the FHIR connector?"),
]


def run(planner: str = "offline", model: str | None = None, out: Path | None = None) -> list[dict[str, Any]]:
    agent = build_agent(planner=planner, model=model)
    scenes = []
    for title, who, question in SCENES:
        p = PRINCIPALS[who]
        r = agent.ask(p, question)
        steps = [{"label": "ask", "result": r.model_dump()}]
        if r.status == "awaiting_approval":
            try:
                agent.approve(r.session_id, p)
            except PermissionError as exc:  # separation of duties: the requester cannot approve
                steps.append({"label": "requester tries to approve", "denied": str(exc), "result": r.model_dump()})
            approver = p.model_copy(update={"user_id": "ava.approver"})
            first = agent.approve(r.session_id, approver)
            again = agent.approve(r.session_id, approver)
            steps += [{"label": "second engineer approves", "result": first.model_dump()},
                      {"label": "approve again (duplicate click)", "result": again.model_dump(),
                       "note": f"platform executions = {agent.platform.executions}"}]
        scenes.append({"title": title, "principal": p.model_dump(), "question": question, "steps": steps,
                       "trace": agent.tracer.get(r.trace_id)})
        print(f"\n=== {title}\n[{p.tenant_id} / {p.role}] {question}")
        for s in steps:
            res = s["result"]
            cites = ", ".join(c["evidence_id"] for c in res["citations"])
            if s.get("denied"):
                print(f"  {s['label']}: denied ({s['denied']})")
                continue
            print(f"  {s['label']}: {res['status']}  {res['answer'][:220]}" + (f"  [{cites}]" if cites else ""))
            if res["blocked"]:
                print(f"           blocked: {res['blocked']}")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"planner": agent.planner.name, "scenes": scenes}, indent=2, default=str), encoding="utf-8")
        print(f"\nwrote {out}")
    return scenes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["offline", "llm"], default="offline")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=None, help="write scenes + traces as JSON")
    a = ap.parse_args()
    run(a.planner, a.model, Path(a.out) if a.out else None)


if __name__ == "__main__":
    main()
