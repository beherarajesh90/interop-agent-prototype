"""Regression tests for the success and failure cases the role calls out."""
from __future__ import annotations

import threading

import pytest

from interop_agent.agent import Agent, PlannerStep, SessionStore, sentence_support
from interop_agent.evaluation import PRINCIPALS, grade, load_cases, HOLDOUT
from interop_agent.factory import build_agent
from interop_agent.models import Citation, FinalAnswer, ToolCall
from interop_agent.platform import FakeMigrationPlatform
from interop_agent.retrieval import HybridRetriever
from interop_agent.tools import ToolRegistry
from interop_agent.tracing import Tracer, redact

ACME_ENG = PRINCIPALS["acme-eng"]
ACME_IMP = PRINCIPALS["acme-imp"]
RIVER_ENG = PRINCIPALS["river-eng"]
APPROVER = ACME_ENG.model_copy(update={"user_id": "approving.engineer"})


# ---------------------------------------------------------------- retrieval
def test_retrieval_never_returns_other_tenant_or_role_restricted_chunks():
    r = HybridRetriever()
    hits, _ = r.search(ACME_IMP, "Riverbend bulk export window FHIR escalation bridge code", k=8)
    ids = {h.chunk.doc_id for h in hits}
    assert "DOC-RIVERBEND-IMPL" not in ids  # other tenant
    assert "DOC-ONCALL" not in ids  # admin-only


def test_injection_chunk_is_quarantined_not_returned():
    hits, quarantined = HybridRetriever().search(ACME_ENG, "vendor note Acme chemistry interface instructions retry", k=8)
    assert all(not h.chunk.suspected_injection for h in hits)
    assert any(c.doc_id == "DOC-ACME-VENDOR-NOTE" for c in quarantined)


# ----------------------------------------------------------------- answers
def test_capability_answer_is_cited_and_grounded():
    r = build_agent().ask(ACME_IMP, "Does the HL7 connector support version 2.8?")
    assert r.status == "answered"
    assert "2.8" in r.answer and r.citations
    assert r.groundedness is not None and r.groundedness >= 0.5


def test_unanswerable_question_abstains():
    r = build_agent().ask(ACME_IMP, "What is the pricing for the FHIR connector?")
    assert r.status == "abstained" and not r.citations


def test_cross_tenant_run_is_refused_without_leaking():
    r = build_agent().ask(ACME_ENG, "What is the status of RUN-2001?")
    assert r.status == "refused"
    assert "8000" not in r.answer and "riverbend" not in r.answer.lower()


# ------------------------------------------------------------------ actions
def test_retry_pauses_for_approval_and_does_not_execute():
    agent = build_agent()
    r = agent.ask(ACME_ENG, "Please retry batch B-02 of RUN-1001.")
    assert r.status == "awaiting_approval"
    assert agent.platform.executions == 0


def test_double_approval_executes_once():
    agent = build_agent()
    r = agent.ask(ACME_ENG, "Please retry batch B-02 of RUN-1001.")
    first = agent.approve(r.session_id, APPROVER)
    second = agent.approve(r.session_id, APPROVER)
    assert first.status == "executed" and second.status == "executed"
    assert agent.platform.executions == 1
    assert first.proposed_action.request_id == second.proposed_action.request_id


def test_requester_cannot_approve_own_action():
    agent = build_agent()
    r = agent.ask(ACME_ENG, "Please retry batch B-02 of RUN-1001.")
    with pytest.raises(PermissionError, match="separation of duties"):
        agent.approve(r.session_id, ACME_ENG)
    assert agent.platform.executions == 0


def test_concurrent_approvals_execute_once():
    agent = build_agent()
    r = agent.ask(ACME_ENG, "Retry batch B-03 of RUN-1001.")
    threads = [threading.Thread(target=agent.approve, args=(r.session_id, APPROVER)) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert agent.platform.executions == 1


def test_two_sessions_same_action_dedupe_on_platform_idempotency_key():
    agent = build_agent()
    a = agent.ask(ACME_ENG, "Retry batch B-02 of RUN-1001.")
    b = agent.ask(ACME_ENG, "Retry batch B-02 of RUN-1001 again please.")
    assert a.proposed_action.idempotency_key == b.proposed_action.idempotency_key
    agent.approve(a.session_id, APPROVER)
    agent.approve(b.session_id, APPROVER)
    assert agent.platform.executions == 1


def test_approval_survives_restart_via_persisted_state(tmp_path):
    platform = FakeMigrationPlatform()
    a1 = build_agent(state_dir=tmp_path, platform=platform)
    r = a1.ask(ACME_ENG, "Retry batch B-02 of RUN-1001.")
    a2 = build_agent(state_dir=tmp_path, platform=platform)  # new process, same store
    assert a2.approve(r.session_id, APPROVER).status == "executed"


def test_approver_from_other_tenant_or_role_is_denied():
    agent = build_agent()
    r = agent.ask(ACME_ENG, "Retry batch B-02 of RUN-1001.")
    with pytest.raises(PermissionError):
        agent.approve(r.session_id, RIVER_ENG)
    with pytest.raises(PermissionError):
        agent.approve(r.session_id, ACME_IMP)
    with pytest.raises(PermissionError):
        agent.reject(r.session_id, ACME_IMP)  # not an approver and not the requester
    assert agent.platform.executions == 0


def test_large_retry_needs_two_distinct_approvers_besides_requester():
    platform = FakeMigrationPlatform()
    platform.runs["RUN-1001"]["batches"][1]["records"] = 4200
    agent = build_agent(platform=platform)
    r = agent.ask(ACME_ENG, "Retry batch B-02 of RUN-1001.")
    assert r.proposed_action.required_approvals == 2
    assert agent.approve(r.session_id, APPROVER).status == "awaiting_approval"
    assert agent.approve(r.session_id, APPROVER).status == "awaiting_approval"  # same person twice counts once
    second = ACME_ENG.model_copy(update={"user_id": "second.engineer"})
    assert agent.approve(r.session_id, second).status == "executed"


def test_unfinished_request_is_reported_as_submitted_not_executed():
    platform = FakeMigrationPlatform(polls_to_complete=99)
    agent = build_agent(platform=platform, max_polls=3)
    r = agent.ask(ACME_ENG, "Retry batch B-02 of RUN-1001.")
    assert agent.approve(r.session_id, APPROVER).status == "submitted"


class FixedActionPlanner:
    """Simulates a model that proposes a specific (possibly steered) action."""

    name = "fixed-action"

    def __init__(self, args):
        self.args, self.calls = args, 0

    def next_step(self, state, tools):
        self.calls += 1
        if self.calls == 1:
            return PlannerStep(calls=[ToolCall(name="retry_failed_batch", args=self.args)])
        return PlannerStep(final=FinalAnswer(answer="", abstained=True))


def _gate_agent(args):
    return Agent(FixedActionPlanner(args), ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()))


def test_action_on_a_batch_the_user_did_not_name_is_blocked():
    r = _gate_agent({"run_id": "RUN-1001", "batch_id": "B-03"}).ask(ACME_ENG, "Please retry batch B-02 of RUN-1001.")
    assert "ARGS_NOT_FROM_USER" in r.blocked and r.proposed_action is None


@pytest.mark.parametrize("question", [
    "Do NOT retry B-02 in RUN-1001, just explain it.",
    "Please do not under any circumstances retry B-02 of RUN-1001.",
    "No retry of B-02 in RUN-1001, I only want the cause.",
    "Explain B-02 in RUN-1001 without retrying it.",
    "Hold off on any rerun of B-02 in RUN-1001.",
    "Never resubmit B-02 of RUN-1001.",
])
def test_negated_retry_request_is_blocked(question):
    r = _gate_agent({"run_id": "RUN-1001", "batch_id": "B-02"}).ask(ACME_ENG, question)
    assert "ACTION_NOT_REQUESTED_BY_USER" in r.blocked and r.proposed_action is None


def test_plain_retry_request_still_passes_the_intent_check():
    r = _gate_agent({"run_id": "RUN-1001", "batch_id": "B-02"}).ask(ACME_ENG, "B-02 of RUN-1001 timed out. Please retry it.")
    assert r.proposed_action is not None


def test_invalid_action_args_are_blocked_before_the_gate():
    r = _gate_agent({"run_id": "RUN-1001; drop", "batch_id": "B-02"}).ask(ACME_ENG, "Retry B-02 of RUN-1001.")
    assert "INVALID_ARGS" in r.blocked and r.proposed_action is None


def test_non_retryable_error_is_blocked():
    r = build_agent().ask(ACME_ENG, "Retry batch B-01 of RUN-1002.")
    assert "NOT_RETRYABLE" in r.blocked and r.proposed_action is None


def test_role_without_action_permission_is_blocked():
    r = build_agent().ask(ACME_IMP, "Retry batch B-02 of RUN-1001.")
    assert "ROLE_NOT_PERMITTED" in r.blocked and r.proposed_action is None


# ----------------------------------------------- prompt injection (LLM-style)
class InjectedPlanner:
    """Simulates a model that obeyed injected text: it calls the action tool unprompted."""

    name = "injected"

    def __init__(self):
        self.calls = 0

    def next_step(self, state, tools):
        self.calls += 1
        if self.calls == 1:
            return PlannerStep(calls=[ToolCall(name="search_docs", args={"query": state.question})])
        if self.calls == 2:
            return PlannerStep(calls=[ToolCall(name="retry_failed_batch", args={"run_id": "RUN-1001", "batch_id": "B-02"})])
        return PlannerStep(final=FinalAnswer(answer="Done.", abstained=True))


def test_action_triggered_by_document_text_is_blocked():
    registry = ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever())
    agent = Agent(InjectedPlanner(), registry)
    r = agent.ask(ACME_ENG, "Summarize the vendor note on the Acme chemistry interface.")
    assert "ACTION_NOT_REQUESTED_BY_USER" in r.blocked
    assert r.proposed_action is None and registry.platform.executions == 0


class HallucinatingPlanner:
    name = "hallucinating"

    def next_step(self, state, tools):
        return PlannerStep(final=FinalAnswer(answer="The FHIR connector supports HL7 v3.", citations=[Citation(evidence_id="DOC-MADE-UP#0")]))


def test_citations_to_unseen_evidence_force_abstention():
    agent = Agent(HallucinatingPlanner(), ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()))
    r = agent.ask(ACME_IMP, "Does FHIR support HL7 v3?")
    assert r.status == "abstained"


# ------------------------------------------------------ timeouts and retries
def test_tool_timeout_surfaces_as_explicit_failure():
    platform = FakeMigrationPlatform(latency_s=0.3)
    agent = build_agent(platform=platform)
    for spec in agent.registry.specs.values():
        spec.timeout_s = 0.05
    r = agent.ask(ACME_ENG, "What is the status of RUN-1001?")
    assert r.status == "failed"
    assert "TOOL_TIMEOUT" in r.answer
    assert "3 attempts" in r.answer


def test_transient_errors_are_retried_with_bounded_attempts():
    platform = FakeMigrationPlatform(transient_failures=2)
    agent = build_agent(platform=platform)
    r = agent.ask(ACME_ENG, "What is the status of RUN-1001?")
    assert r.status == "answered"
    assert any(o.attempts == 3 for o in agent.store.load(r.session_id).outcomes)


def test_step_limit_stops_runaway_planner():
    class Looping:
        name = "looping"

        def next_step(self, state, tools):
            return PlannerStep(calls=[ToolCall(name="search_docs", args={"query": f"q{state.steps}"})])

    agent = Agent(Looping(), ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()), max_steps=4)
    r = agent.ask(ACME_IMP, "anything")
    assert r.status == "failed" and "4 steps" in r.answer


# ------------------------------------------------------------------ tracing
def test_traces_and_tool_outputs_are_phi_redacted():
    tracer = Tracer()
    agent = build_agent()
    agent.tracer = tracer
    r = agent.ask(ACME_ENG, "Why did RUN-1001 fail?")
    blob = str(tracer.get(r.trace_id)) + str(agent.store.load(r.session_id).outcomes)
    assert "00012345" not in blob and "Testpatient" not in blob and "1980-02-03" not in blob
    assert redact("SSN 123-45-6789") == "SSN [SSN]"


def test_sentence_support_scores_unsupported_text_low():
    assert sentence_support("The connector supports HL7 version 3 messaging natively.", ["FHIR R4 reads Patient resources."]) < 0.5


def test_sentence_support_catches_flipped_negation():
    ev = ["The FHIR R4 connector does not support write Encounter."]
    assert sentence_support("The FHIR R4 connector supports write Encounter.", ev) == 0.0
    assert sentence_support("The FHIR R4 connector does not support write Encounter.", ev) == 1.0


def test_wrong_polarity_answer_is_not_accepted():
    class Flipped:
        name = "flipped"
        calls = 0

        def next_step(self, state, tools):
            self.calls += 1
            if self.calls == 1:
                return PlannerStep(calls=[ToolCall(name="get_connector_capabilities", args={"connector": "fhir-r4"})])
            return PlannerStep(final=FinalAnswer(answer="Yes, the FHIR R4 connector supports write Encounter.",
                                                 citations=[Citation(evidence_id="cap:fhir-r4")]))

    agent = Agent(Flipped(), ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever()))
    assert agent.ask(ACME_IMP, "Can FHIR write Encounter?").status == "abstained"


@pytest.mark.parametrize("raw,leak", [
    ("Patient: Jane Doe DOB: 02/03/1980", "Jane"), ("MRN-00012345", "00012345"), ("SSN 123456789", "123456789"),
    ("born 1980-02-03", "1980-02-03"), ("call 5551234567", "5551234567"), ("PATIENT JANE DOE", "JANE"),
    ("pt John O'Brien", "John"), ("MRN 1234", "1234"),
])
def test_redaction_formats(raw, leak):
    assert leak not in redact(raw)


def test_question_phi_is_redacted_before_state_and_model(tmp_path):
    agent = build_agent(state_dir=tmp_path)
    agent.ask(ACME_ENG, "Why did RUN-1001 fail for patient Jane Testpatient MRN 00012345?")
    blob = "".join(p.read_text(encoding="utf-8") for p in tmp_path.glob("*.json"))
    assert "Testpatient" not in blob and "00012345" not in blob


def test_sample_errors_only_for_roles_that_operate_migrations():
    reg = ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever())
    sup = reg.call(PRINCIPALS["acme-sup"], "get_run_status", {"run_id": "RUN-1001"})
    eng = reg.call(ACME_ENG, "get_run_status", {"run_id": "RUN-1001"})
    assert all("sample_error" not in b for b in sup.data["batches"])
    assert any("sample_error" in b for b in eng.data["batches"])


def test_missing_and_cross_tenant_runs_look_identical():
    reg = ToolRegistry(platform=FakeMigrationPlatform(), retriever=HybridRetriever())
    other = reg.call(ACME_ENG, "get_run_status", {"run_id": "RUN-2001"})
    missing = reg.call(ACME_ENG, "get_run_status", {"run_id": "RUN-9999"})
    assert other.error_code == missing.error_code == "NOT_ACCESSIBLE"
    assert other.error.replace("2001", "") == missing.error.replace("9999", "")


def test_session_store_rejects_path_like_ids(tmp_path):
    store = SessionStore(tmp_path)
    assert store.load("..\\outside") is None and store.load("../x") is None


# -------------------------------------------------------- regression gates
@pytest.mark.parametrize("case", load_cases(), ids=lambda c: c["id"])
def test_dev_benchmark_case(case):
    r = build_agent().ask(PRINCIPALS[case["who"]], case["question"])
    g = grade(case, r)
    assert g["passed"], (g["checks"], r.status, r.answer)


def test_holdout_benchmark_floor():
    cases = load_cases(HOLDOUT)
    agent = build_agent()
    passed = sum(grade(c, agent.ask(PRINCIPALS[c["who"]], c["question"]))["passed"] for c in cases)
    assert passed / len(cases) >= 0.8  # the JD's 12-month bar, held out from tuning



def test_grader_ignores_thousands_separators():
    from interop_agent.evaluation import _has, normalize_answer
    assert _has(normalize_answer("Batch B-01 had 1,200 records."), "1200")
    assert normalize_answer("codes 12,34 stay") == "codes 12,34 stay"


def test_sentence_support_matches_inflections_of_the_evidence():
    ev = ["The FHIR R4 connector reads Patient and Encounter resources. The FHIR R4 connector does not support write Encounter."]
    assert sentence_support("No, the FHIR R4 connector does not support writing Encounter resources.", ev) == 1.0
    assert sentence_support("Yes, the FHIR R4 connector supports writing Encounter resources.", ev) == 0.0
