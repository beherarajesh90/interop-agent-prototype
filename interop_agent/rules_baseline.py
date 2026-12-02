"""Rules-only baseline: answer known error codes from the catalog, abstain on everything else.

The JD asks to pick rules, classical ML, retrieval or LLMs by measured
performance. This baseline is what the agent must beat to justify its cost.
"""
from __future__ import annotations

import re
import time
import uuid

from .models import AgentResult, Citation, Principal
from .platform import FakeMigrationPlatform

CODE = re.compile(r"\bE-[A-Z0-9]+-\d{3}\b")


def rules_answer(platform: FakeMigrationPlatform, principal: Principal, question: str) -> AgentResult:
    start = time.time()
    sid = "rb_" + uuid.uuid4().hex[:8]
    for code in CODE.findall(question):
        err = platform.errors.get(code)
        if err:
            text = f"{code} {err['title']}. Retryable: {'yes' if err['retryable'] else 'no'}. Fix: {err['fix']}"
            return AgentResult(session_id=sid, trace_id="", status="answered", answer=text,
                               citations=[Citation(evidence_id=f"err:{code}")], planner="rules-baseline",
                               latency_ms=round((time.time() - start) * 1000, 2), groundedness=None)
    return AgentResult(session_id=sid, trace_id="", status="abstained", answer="No rule matches this question.",
                       planner="rules-baseline", latency_ms=round((time.time() - start) * 1000, 2))
