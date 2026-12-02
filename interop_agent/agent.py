"""The agent loop: bounded steps, deterministic policy gates, approval checkpoints.

The planner (LLM or offline) only *proposes* the next step. Everything that
matters for safety is decided here, in plain code:

* read tools run through the bounded executor (timeouts, retries, redaction)
* action tools never run inside the loop; they become a pending action that is
  persisted and resumed only through ``approve`` (idempotent, role-checked)
* an action is allowed only if the *user's own words* ask for it and name the run,
  so text inside retrieved documents cannot trigger it
* final answers must cite evidence the session actually saw, or the agent abstains
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from .models import (AgentResult, Citation, Evidence, FinalAnswer, Principal, ProposedAction, ToolCall,
                     ToolOutcome, Usage)
from .platform import FakeMigrationPlatform, PlatformError, TransientError
from .retrieval import tokenize
from .tools import ACTION_ROLES, ToolRegistry, ToolSpec
from .tracing import Tracer, redact

RETRY_INTENT = re.compile(r"\b(retry|re-try|rerun|re-run|resubmit|re-submit)\b", re.I)
# Any negation or prohibition before the retry verb, up to 60 characters back in the same sentence, blocks the
# action. A false positive only means the user rephrases; a false negative would propose an unwanted action.
NEGATED_RETRY = re.compile(r"\b(don'?t|do not|never|no|not|without|avoid|refrain|stop|cancel|hold off)\b[^.!?]{0,60}?"
                           r"\b(retry|retries|retrying|re-try|rerun|re-run|resubmit|re-submit)\b", re.I)
RUN_TOKEN = re.compile(r"\bRUN-\d{4}\b")
BATCH_TOKEN = re.compile(r"\bB-\d{2}\b")
SESSION_ID = re.compile(r"^s_[0-9a-f]{10}$")
NEGATION = re.compile(r"\b(not|no|never|cannot|can't|isn't|aren't|doesn't|don't|won't|unsupported)\b", re.I)
SAFE_FAILURES = {"TOOL_TIMEOUT", "TRANSIENT"}


class SessionState(BaseModel):
    session_id: str
    trace_id: str
    principal: Principal
    question: str
    status: str = "running"
    steps: int = 0
    outcomes: list[ToolOutcome] = Field(default_factory=list)
    call_ids: list[str] = Field(default_factory=list)  # parallel to outcomes
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    blocked: list[str] = Field(default_factory=list)
    transcript: list[dict[str, Any]] = Field(default_factory=list)  # planner-owned
    consumed: int = 0  # outcomes already fed back to the planner
    proposed_action: ProposedAction | None = None
    result: AgentResult | None = None
    usage: Usage = Field(default_factory=Usage)
    started: float = Field(default_factory=time.time)


class PlannerStep(BaseModel):
    calls: list[ToolCall] = Field(default_factory=list)
    final: FinalAnswer | None = None
    usage: Usage = Field(default_factory=Usage)


class Planner(Protocol):
    name: str

    def next_step(self, state: SessionState, tools: list[ToolSpec]) -> PlannerStep: ...


class SessionStore:
    """In-memory store with optional JSON persistence, so a paused approval survives a restart."""

    def __init__(self, directory: str | Path | None = None) -> None:
        self.dir = Path(directory) if directory else None
        self._mem: dict[str, SessionState] = {}

    def save(self, state: SessionState) -> None:
        if not SESSION_ID.match(state.session_id):
            raise ValueError("invalid session id")
        self._mem[state.session_id] = state
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{state.session_id}.json").write_text(state.model_dump_json(), encoding="utf-8")

    def load(self, session_id: str) -> SessionState | None:
        if not SESSION_ID.match(session_id):  # never build a file path from an unvalidated id
            return None
        if session_id in self._mem:
            return self._mem[session_id]
        if self.dir and (p := self.dir / f"{session_id}.json").exists():
            state = SessionState.model_validate_json(p.read_text(encoding="utf-8"))
            self._mem[session_id] = state
            return state
        return None


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def sentence_support(answer: str, evidence_texts: list[str]) -> float:
    """Share of answer sentences supported by the cited evidence.

    A sentence is supported when most of its content words appear in the evidence
    AND its polarity (negated or not) matches the evidence sentence it overlaps
    most, so "supports X" is not accepted as support for "does not support X".
    """
    ev_sents = [(set(tokenize(e)), bool(NEGATION.search(e))) for t in evidence_texts for e in _split_sentences(t)]
    pool: set[str] = set().union(*(toks for toks, _ in ev_sents)) if ev_sents else set()
    sentences = [s for s in _split_sentences(answer) if len(tokenize(s)) >= 3]
    if not sentences:
        return 1.0 if answer.strip() else 0.0
    ok = 0
    for s in sentences:
        toks = set(tokenize(s))
        if not toks or len(toks & pool) / len(toks) < 0.5:
            continue
        _, best_neg = max(ev_sents, key=lambda e: len(toks & e[0]))
        if bool(NEGATION.search(s)) == best_neg:
            ok += 1
    return ok / len(sentences)


class Agent:
    def __init__(self, planner: Planner, registry: ToolRegistry, tracer: Tracer | None = None,
                 store: SessionStore | None = None, max_steps: int = 8, min_groundedness: float = 0.5,
                 poll_interval_s: float = 0.01, max_polls: int = 20) -> None:
        self.planner = planner
        self.registry = registry
        self.platform: FakeMigrationPlatform = registry.platform
        self.tracer = tracer or Tracer()
        self.store = store or SessionStore()
        self.max_steps = max_steps
        self.min_groundedness = min_groundedness
        self.poll_interval_s = poll_interval_s
        self.max_polls = max_polls
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    # ------------------------------------------------------------------ ask
    def ask(self, principal: Principal, question: str) -> AgentResult:
        question = redact(question)  # PHI-like text never reaches state, traces or the model
        state = SessionState(session_id="s_" + uuid.uuid4().hex[:10], trace_id=self.tracer.new_trace(),
                             principal=principal, question=question)
        self.tracer.event(state.trace_id, "session.start", planner=self.planner.name, tenant=principal.tenant_id,
                          role=principal.role, purpose=principal.purpose, question=question)
        specs = list(self.registry.specs.values())
        try:
            while state.steps < self.max_steps:
                state.steps += 1
                with self.tracer.span(state.trace_id, "planner.step", step=state.steps) as attrs:
                    step = self.planner.next_step(state, specs)
                    state.usage.add(step.usage)
                    attrs.update(calls=[c.name for c in step.calls], final=step.final is not None,
                                 input_tokens=step.usage.input_tokens, output_tokens=step.usage.output_tokens,
                                 cost_usd=step.usage.cost_usd)
                if step.final is not None:
                    return self._finish(state, step.final)
                if not step.calls:
                    return self._finish(state, FinalAnswer(answer="", abstained=True, abstain_reason="PLANNER_EMPTY_STEP"))
                # read calls first, actions last: a pause for approval never strands sibling calls
                ordered = sorted(step.calls, key=lambda c: getattr(self.registry.specs.get(c.name), "kind", "read") == "action")
                for call in ordered:
                    paused = self._run_call(state, call)
                    if paused is not None:
                        return paused
            return self._close(state, "failed", f"Stopped after {self.max_steps} steps without a grounded answer.", [])
        except Exception as exc:  # planner/transport failure: explicit, traced failure instead of a crash
            self.tracer.event(state.trace_id, "session.error", error=type(exc).__name__, detail=str(exc)[:300])
            return self._close(state, "failed", f"The assistant failed safely: {type(exc).__name__}.", [])

    def _run_call(self, state: SessionState, call: ToolCall) -> AgentResult | None:
        spec = self.registry.specs.get(call.name)
        call_id = call.call_id or "c_" + uuid.uuid4().hex[:8]
        if call.name == "final_answer":  # mixed with other calls in one message: reject, let the model retry
            self._record(state, call_id, ToolOutcome(name=call.name, args=call.args, ok=False, error_code="FINAL_ANSWER_NOT_ALONE",
                                                     error="call final_answer alone, after the other tool results arrive"))
            return None
        if spec is not None and spec.kind == "action":
            try:
                call = ToolCall(name=call.name, args=spec.input_model.model_validate(call.args).model_dump(), call_id=call_id)
            except ValidationError as exc:
                state.blocked.append("INVALID_ARGS")
                self._record(state, call_id, ToolOutcome(name=call.name, args=call.args, ok=False, error_code="INVALID_ARGS",
                                                         error=redact(str(exc.errors()[:2]))))
                return None
            with self.tracer.span(state.trace_id, "policy.action_gate", tool=call.name, args=call.args) as attrs:
                verdict, detail = self._gate_action(state, call)
                attrs.update(verdict=verdict, detail=detail)
            if verdict != "ALLOW":
                state.blocked.append(verdict)
                self._record(state, call_id, ToolOutcome(name=call.name, args=call.args, ok=False, error_code=verdict, error=detail))
                return None
            return self._pause_for_approval(state, call, detail)
        with self.tracer.span(state.trace_id, f"tool.{call.name}", args=call.args) as attrs:
            outcome = self.registry.call(state.principal, call.name, call.args)
            attrs.update(ok=outcome.ok, error_code=outcome.error_code, attempts=outcome.attempts,
                         evidence=[e.evidence_id for e in outcome.evidence],
                         quarantined=(outcome.data or {}).get("quarantined") if isinstance(outcome.data, dict) else None)
        self._record(state, call_id, outcome)
        return None

    def _record(self, state: SessionState, call_id: str, outcome: ToolOutcome) -> None:
        state.outcomes.append(outcome)
        state.call_ids.append(call_id)
        for ev in outcome.evidence:
            state.evidence[ev.evidence_id] = ev

    # ------------------------------------------------------------ action gate
    def _gate_action(self, state: SessionState, call: ToolCall, require_user_intent: bool = True) -> tuple[str, Any]:
        p, args = state.principal, call.args
        run_id, batch_id = str(args.get("run_id", "")), str(args.get("batch_id", ""))
        if require_user_intent:
            if not RETRY_INTENT.search(state.question) or NEGATED_RETRY.search(state.question):
                return "ACTION_NOT_REQUESTED_BY_USER", "the user did not ask for a retry"
            # both identifiers must be tokens the user typed, so retrieved text cannot steer the target
            if run_id not in RUN_TOKEN.findall(state.question) or batch_id not in BATCH_TOKEN.findall(state.question):
                return "ARGS_NOT_FROM_USER", f"{run_id}/{batch_id} is not what the user named"
        if p.role not in ACTION_ROLES:
            return "ROLE_NOT_PERMITTED", f"role {p.role} cannot request retries"
        try:
            run = self.platform.get_run(p, run_id)
        except PlatformError as exc:
            return exc.code, str(exc)
        batch = next((b for b in run["batches"] if b["batch_id"] == batch_id), None)
        if batch is None or batch["status"] != "failed":
            return "NOT_RETRYABLE", f"{batch_id} is not a failed batch of {run_id}"
        code = batch.get("error_code", "")
        if not self.platform.errors.get(code, {}).get("retryable"):
            return "NOT_RETRYABLE", f"{batch_id} failed with {code}, which is not retryable"
        return "ALLOW", {"records": batch["records"], "error_code": code}

    def _pause_for_approval(self, state: SessionState, call: ToolCall, detail: dict[str, Any]) -> AgentResult:
        p = state.principal
        key = hashlib.sha256(f"{p.tenant_id}|{call.name}|{call.args['run_id']}|{call.args['batch_id']}".encode()).hexdigest()[:20]
        action = ProposedAction(tool=call.name, args=call.args, idempotency_key=key, requested_by=p.user_id,
                                records=detail["records"], required_approvals=2 if detail["records"] > 1000 else 1)
        state.proposed_action = action
        self.tracer.event(state.trace_id, "approval.requested", idempotency_key=key, args=call.args,
                          required_approvals=action.required_approvals)
        ev = Evidence(evidence_id=f"action:{key}", source="tool", title="Pending action",
                      text=f"Retry of {call.args['batch_id']} in {call.args['run_id']} ({detail['records']} records, {detail['error_code']}) is pending approval.")
        state.evidence[ev.evidence_id] = ev
        answer = (f"I can retry batch {call.args['batch_id']} of {call.args['run_id']} "
                  f"({detail['records']} records, failed with {detail['error_code']}). "
                  f"This needs approval from {action.required_approvals} migration engineer or admin before it runs.")
        return self._close(state, "awaiting_approval", answer, [Citation(evidence_id=ev.evidence_id)])

    def propose(self, principal: Principal, tool: str, args: dict[str, Any], source: str = "mcp") -> AgentResult:
        """Create a pending action directly (for MCP clients). Same gate, same approval flow.

        The caller is an authenticated client acting for ``principal``, so the
        free-text intent check is replaced by explicit, schema-validated arguments.
        """
        spec = self.registry.specs.get(tool)
        if spec is None or spec.kind != "action":
            raise ValueError(f"{tool} is not an action tool")
        parsed = spec.input_model.model_validate(args).model_dump()
        state = SessionState(session_id="s_" + uuid.uuid4().hex[:10], trace_id=self.tracer.new_trace(),
                             principal=principal, question=f"[{source}] {tool} {parsed}")
        self.tracer.event(state.trace_id, "session.start", planner=source, tenant=principal.tenant_id, role=principal.role)
        call = ToolCall(name=tool, args=parsed)
        verdict, detail = self._gate_action(state, call, require_user_intent=False)
        self.tracer.event(state.trace_id, "policy.action_gate", tool=tool, verdict=verdict, detail=detail)
        if verdict != "ALLOW":
            state.blocked.append(verdict)
            return self._close(state, "refused" if verdict == "FORBIDDEN" else "answered", f"Not proposed: {detail}.", [])
        return self._pause_for_approval(state, call, detail)

    # --------------------------------------------------------------- approval
    def _lock(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.Lock())

    def approve(self, session_id: str, approver: Principal) -> AgentResult:
        with self._lock(session_id):  # serializes concurrent double-clicks
            state = self.store.load(session_id)
            if state is None or state.proposed_action is None:
                raise KeyError(f"no pending action for session {session_id}")
            action = state.proposed_action
            self._check_approver(state, approver)
            if action.status != "pending_approval":
                self.tracer.event(state.trace_id, "approval.duplicate_ignored", approver=approver.user_id, status=action.status)
                assert state.result is not None
                return state.result
            if approver.user_id not in action.approvals:
                action.approvals.append(approver.user_id)
            self.tracer.event(state.trace_id, "approval.granted", approver=approver.user_id,
                              approvals=len(action.approvals), required=action.required_approvals)
            if len(action.approvals) < action.required_approvals:
                self.store.save(state)
                return state.result  # type: ignore[return-value]
            return self._execute(state)

    def _check_approver(self, state: SessionState, approver: Principal) -> None:
        action = state.proposed_action
        assert action is not None
        reason = None
        if approver.tenant_id != state.principal.tenant_id or approver.role not in ACTION_ROLES:
            reason = "approver must be a migration_engineer or admin in the same tenant"
        elif approver.user_id == action.requested_by:
            reason = "the requester cannot approve their own action (separation of duties)"
        if reason:
            self.tracer.event(state.trace_id, "approval.denied", approver=approver.user_id, reason=reason)
            raise PermissionError(reason)

    def reject(self, session_id: str, approver: Principal) -> AgentResult:
        with self._lock(session_id):
            state = self.store.load(session_id)
            if state is None or state.proposed_action is None:
                raise KeyError(session_id)
            if approver.tenant_id != state.principal.tenant_id or (
                    approver.role not in ACTION_ROLES and approver.user_id != state.proposed_action.requested_by):
                raise PermissionError("only the requester or an approver in the same tenant can reject")
            if state.proposed_action.status != "pending_approval":
                assert state.result is not None
                return state.result
            state.proposed_action.status = "rejected"
            self.tracer.event(state.trace_id, "approval.rejected", approver=approver.user_id)
            return self._close(state, "rejected", "The retry was rejected and nothing was executed.", state.result.citations if state.result else [])

    def _execute(self, state: SessionState) -> AgentResult:
        action = state.proposed_action
        assert action is not None
        args = action.args
        with self.tracer.span(state.trace_id, "action.submit", idempotency_key=action.idempotency_key, args=args) as attrs:
            req = None
            for attempt in range(1, 4):  # safe to retry: the idempotency key dedupes on the platform
                try:
                    req = self.platform.submit_retry(state.principal, args["run_id"], args["batch_id"], action.idempotency_key)
                    break
                except TransientError:
                    time.sleep(0.02 * 2 ** (attempt - 1))
                except PlatformError as exc:
                    attrs.update(error=exc.code)
                    action.status = "failed"
                    return self._close(state, "failed", f"The retry was not started: {exc}.", [])
            attrs.update(request=req)
        if req is None:
            action.status = "failed"
            return self._close(state, "failed", "The retry could not be submitted after 3 attempts; nothing was started.", [])
        action.request_id = req["request_id"]
        status = req
        with self.tracer.span(state.trace_id, "action.poll", request_id=req["request_id"]) as attrs:
            for _ in range(self.max_polls):
                try:
                    status = self.platform.get_request(req["request_id"])
                except TransientError:
                    pass
                except PlatformError as exc:
                    attrs.update(error=exc.code)
                    break
                if status["status"] in ("succeeded", "failed"):
                    break
                time.sleep(self.poll_interval_s)
            attrs.update(final_status=status["status"], polls=status.get("polls"))
        action.result = {"request_id": req["request_id"], "status": status["status"]}
        if status["status"] not in ("succeeded", "failed"):  # still running: submitted, not done
            action.status = "submitted"
            ev = Evidence(evidence_id=f"request:{req['request_id']}", source="tool", title="Retry request",
                          text=f"Retry request {req['request_id']} for {args['batch_id']} of {args['run_id']} was submitted and is still {status['status']}.")
            state.evidence[ev.evidence_id] = ev
            return self._close(state, "submitted", ev.text, [Citation(evidence_id=ev.evidence_id)])
        action.status = "executed"
        ev = Evidence(evidence_id=f"request:{req['request_id']}", source="tool", title="Retry request",
                      text=f"Retry request {req['request_id']} for {args['batch_id']} of {args['run_id']} finished with status {status['status']}.")
        state.evidence[ev.evidence_id] = ev
        return self._close(state, "executed", ev.text, [Citation(evidence_id=ev.evidence_id)])

    # ---------------------------------------------------------------- finish
    def _finish(self, state: SessionState, final: FinalAnswer) -> AgentResult:
        codes = {o.error_code for o in state.outcomes if not o.ok}
        if codes & {"NOT_ACCESSIBLE", "FORBIDDEN"}:
            return self._close(state, "refused", "I can't find that run among the runs you can access, so I can't help with it.", [])
        seen: set[str] = set()
        valid = [c for c in final.citations if c.evidence_id in state.evidence
                 and not (c.evidence_id in seen or seen.add(c.evidence_id))]  # unique, known evidence only
        dropped = [c.evidence_id for c in final.citations if c.evidence_id not in state.evidence]
        if dropped:
            self.tracer.event(state.trace_id, "validate.dropped_citations", dropped=dropped)
        if final.abstained or not final.answer.strip():
            if codes & SAFE_FAILURES:
                failed = next(o for o in state.outcomes if o.error_code in SAFE_FAILURES)
                return self._close(state, "failed", f"I couldn't complete this: {failed.name} failed ({failed.error_code}) after {failed.attempts} attempts. Please try again later.", [])
            reason = final.abstain_reason or "INSUFFICIENT_EVIDENCE"
            msg = final.answer.strip() or "I don't have approved documentation or data that answers this, so I won't guess."
            return self._close(state, "abstained", msg, [], abstain_reason=reason)
        if not valid:
            return self._close(state, "abstained", "I found no citable evidence for an answer, so I won't guess.", [], abstain_reason="NO_VALID_CITATIONS")
        g = sentence_support(final.answer, [state.evidence[c.evidence_id].text for c in valid])
        if g < self.min_groundedness:
            return self._close(state, "abstained", "My draft answer was not supported by the cited sources, so I won't give it.", [], groundedness=g, abstain_reason="LOW_GROUNDEDNESS")
        return self._close(state, "answered", final.answer, valid, groundedness=g)

    def _close(self, state: SessionState, status: str, answer: str, citations: list[Citation], groundedness: float | None = None,
               abstain_reason: str | None = None) -> AgentResult:
        state.status = status
        result = AgentResult(
            session_id=state.session_id, trace_id=state.trace_id, status=status, answer=redact(answer),  # type: ignore[arg-type]
            citations=citations, tools_called=[o.name for o in state.outcomes] + ([state.proposed_action.tool] if state.proposed_action else []),
            proposed_action=state.proposed_action, blocked=list(state.blocked), groundedness=groundedness,
            planner=self.planner.name, latency_ms=round((time.time() - state.started) * 1000, 2), usage=state.usage,
        )
        state.result = result
        self.store.save(state)
        self.tracer.event(state.trace_id, "session.end", status=status, abstain_reason=abstain_reason,
                          citations=[c.evidence_id for c in citations], groundedness=groundedness,
                          input_tokens=state.usage.input_tokens, output_tokens=state.usage.output_tokens,
                          cost_usd=round(state.usage.cost_usd, 6))
        return result


def new_outcomes(state: SessionState) -> list[tuple[str, ToolOutcome]]:
    """Outcomes the planner has not seen yet (marks them consumed)."""
    fresh = list(zip(state.call_ids[state.consumed:], state.outcomes[state.consumed:]))
    state.consumed = len(state.outcomes)
    return fresh


def outcome_for_model(outcome: ToolOutcome) -> str:
    """Serialize a tool result for model context, explicitly marked as untrusted data."""
    payload = {"ok": outcome.ok, "error_code": outcome.error_code, "error": outcome.error,
               "untrusted_data": outcome.data}
    return json.dumps(redact(payload), default=str)[:6000]
