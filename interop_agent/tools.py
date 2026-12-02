"""Tool contracts and a bounded executor (timeouts, retries, PHI redaction).

Each tool has a typed input model, a kind ("read" or "action"), and a handler.
The same registry is exposed to the agent loop, the LLM planner (as function
schemas) and the MCP server, so there is one contract per capability.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from .models import Evidence, Principal, ToolOutcome
from .platform import FakeMigrationPlatform, PlatformError, TransientError
from .retrieval import HybridRetriever
from .tracing import redact

ACTION_ROLES = {"migration_engineer", "admin"}


# ---- input contracts ---------------------------------------------------------
class SearchDocsIn(BaseModel):
    query: str = Field(description="Natural-language search over approved product docs, runbooks and tenant notes.")
    k: int = Field(default=4, ge=1, le=8)


class CapabilitiesIn(BaseModel):
    connector: Literal["hl7v2-oru", "fhir-r4", "ccda-import", "csv-demographics"]


class RunStatusIn(BaseModel):
    run_id: str = Field(pattern=r"^RUN-\d{4}$")


class ExplainErrorIn(BaseModel):
    code: str = Field(pattern=r"^E-[A-Z0-9]+-\d{3}$")


class RetryBatchIn(BaseModel):
    run_id: str = Field(pattern=r"^RUN-\d{4}$")
    batch_id: str = Field(pattern=r"^B-\d{2}$")


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    kind: Literal["read", "action"]
    handler: Callable[[Principal, Any], tuple[Any, list[Evidence]]]
    timeout_s: float = 2.0
    max_attempts: int = 3

    def json_schema(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        schema["additionalProperties"] = False
        return schema


class InlineExecutor:
    """Runs the handler on the calling thread. Used where threads cannot start (Pyodide in a browser).

    Retries, validation and redaction still apply; the per-call timeout cannot be enforced inline.
    """

    def submit(self, fn: Callable[..., Any], *args: Any) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args))
        except BaseException as exc:  # handed back through future.result(), like a pool would
            future.set_exception(exc)
        return future


def _default_pool() -> ThreadPoolExecutor | InlineExecutor:
    return InlineExecutor() if sys.platform == "emscripten" else ThreadPoolExecutor(max_workers=8)


@dataclass
class ToolRegistry:
    platform: FakeMigrationPlatform
    retriever: HybridRetriever
    specs: dict[str, ToolSpec] = field(default_factory=dict)
    backoff_s: float = 0.05
    _pool: ThreadPoolExecutor | InlineExecutor = field(default_factory=_default_pool)

    def __post_init__(self) -> None:
        for spec in (
            ToolSpec("search_docs", "Search approved documentation (connector capability sheets, error catalog, runbooks, tenant notes). Returns cited passages.", SearchDocsIn, "read", self._search_docs),
            ToolSpec("get_connector_capabilities", "Structured list of what a connector supports and does not support.", CapabilitiesIn, "read", self._capabilities),
            ToolSpec("get_run_status", "Status of a migration run and its batches, for the caller's tenant only.", RunStatusIn, "read", self._run_status),
            ToolSpec("explain_error", "Explain a platform error code, whether it is retryable, and the fix.", ExplainErrorIn, "read", self._explain_error),
            ToolSpec(
                "retry_failed_batch",
                "PROPOSE retrying one failed batch. Never executes directly: it creates a pending action that a human must approve.",
                RetryBatchIn,
                "action",
                self._noop_action,
            ),
        ):
            self.specs[spec.name] = spec

    # ---- execution with bounded retries + timeouts ----------------------------
    def call(self, principal: Principal, name: str, args: dict[str, Any]) -> ToolOutcome:
        spec = self.specs.get(name)
        if spec is None:
            return ToolOutcome(name=name, args=args, ok=False, error_code="UNKNOWN_TOOL", error=f"no tool named {name}")
        try:
            parsed = spec.input_model.model_validate(args)
        except ValidationError as exc:
            return ToolOutcome(name=name, args=args, ok=False, error_code="INVALID_ARGS", error=redact(str(exc.errors()[:2])))
        start = time.perf_counter()
        last_code, last_err = "UNKNOWN", ""
        for attempt in range(1, spec.max_attempts + 1):
            future = self._pool.submit(spec.handler, principal, parsed)
            try:
                data, evidence = future.result(timeout=spec.timeout_s)
                return ToolOutcome(
                    name=name, args=parsed.model_dump(), ok=True, data=redact(data), attempts=attempt,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                    evidence=[Evidence(**redact(e.model_dump())) for e in evidence],
                )
            except FutureTimeout:
                last_code, last_err = "TOOL_TIMEOUT", f"{name} exceeded {spec.timeout_s}s"
            except TransientError as exc:
                last_code, last_err = exc.code, str(exc)
            except PlatformError as exc:  # non-retryable business error
                return ToolOutcome(name=name, args=parsed.model_dump(), ok=False, error_code=exc.code, error=redact(str(exc)),
                                   attempts=attempt, latency_ms=round((time.perf_counter() - start) * 1000, 2))
            if attempt < spec.max_attempts:
                time.sleep(self.backoff_s * 2 ** (attempt - 1))
        return ToolOutcome(name=name, args=parsed.model_dump(), ok=False, error_code=last_code, error=last_err,
                           attempts=spec.max_attempts, latency_ms=round((time.perf_counter() - start) * 1000, 2))

    # ---- handlers ------------------------------------------------------------
    def _search_docs(self, principal: Principal, a: SearchDocsIn) -> tuple[Any, list[Evidence]]:
        hits, quarantined = self.retriever.search(principal, a.query, k=a.k)
        ev = [Evidence(evidence_id=h.chunk.chunk_id, source="doc", title=h.chunk.title, text=h.chunk.text) for h in hits]
        data = {
            "passages": [{"evidence_id": h.chunk.chunk_id, "title": h.chunk.title, "text": h.chunk.text, "score": round(h.score, 4), "bm25": round(h.bm25, 3)} for h in hits],
            "quarantined": [c.chunk_id for c in quarantined],
        }
        return data, ev

    def _capabilities(self, principal: Principal, a: CapabilitiesIn) -> tuple[Any, list[Evidence]]:
        self.platform._io()
        cap = self.platform.capabilities[a.connector]
        eid = f"cap:{a.connector}"
        text = " ".join([f"The {cap['name']} supports {s}." for s in cap["supported"]]
                        + [f"The {cap['name']} does not support {s}." for s in cap["not_supported"]])
        return {"evidence_id": eid, **cap}, [Evidence(evidence_id=eid, source="tool", title=cap["name"], text=text)]

    def _run_status(self, principal: Principal, a: RunStatusIn) -> tuple[Any, list[Evidence]]:
        run = self.platform.get_run(principal, a.run_id)
        eid = f"run:{a.run_id}"
        parts = [f"{b['batch_id']} {b['status']} ({b['records']} records{', ' + b['error_code'] if b.get('error_code') else ''})" for b in run["batches"]]
        text = f"Run {a.run_id} ({run['name']}) is {run['status']}. Batches: {'; '.join(parts)}."
        # minimum necessary: record-level error samples (may hold PHI) only for roles that operate migrations
        batches = [b if principal.role in ACTION_ROLES else {k: v for k, v in b.items() if k != "sample_error"} for b in run["batches"]]
        return {"evidence_id": eid, **run, "batches": batches}, [Evidence(evidence_id=eid, source="tool", title=run["name"], text=text)]

    def _explain_error(self, principal: Principal, a: ExplainErrorIn) -> tuple[Any, list[Evidence]]:
        self.platform._io()
        err = self.platform.errors.get(a.code)
        if err is None:
            raise PlatformError(f"unknown error code {a.code}", "NOT_FOUND")
        eid = f"err:{a.code}"
        text = f"{a.code} {err['title']}. Retryable: {'yes' if err['retryable'] else 'no'}. Fix: {err['fix']}"
        return {"evidence_id": eid, "code": a.code, **err}, [Evidence(evidence_id=eid, source="tool", title=f"Error {a.code}", text=text)]

    def _noop_action(self, principal: Principal, a: BaseModel) -> tuple[Any, list[Evidence]]:
        raise PlatformError("action tools are executed only through the approval flow", "APPROVAL_REQUIRED")
