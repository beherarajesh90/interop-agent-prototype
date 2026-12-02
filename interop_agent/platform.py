"""A fake migration platform standing in for real orchestration services.

It behaves like an async backend: actions return a request id that is polled,
calls can be slow or fail transiently, and every action is keyed for idempotency.
All data is synthetic (see corpus/platform.json).
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .models import Principal

CORPUS = Path(__file__).parent / "corpus" / "platform.json"


class PlatformError(Exception):
    code = "PLATFORM_ERROR"

    def __init__(self, message: str, code: str | None = None):
        super().__init__(message)
        if code:
            self.code = code


class Forbidden(PlatformError):
    code = "FORBIDDEN"


class NotFound(PlatformError):
    code = "NOT_FOUND"


class TransientError(PlatformError):
    code = "TRANSIENT"


class FakeMigrationPlatform:
    def __init__(self, data_path: Path = CORPUS, latency_s: float = 0.0, transient_failures: int = 0, polls_to_complete: int = 2):
        data = json.loads(data_path.read_text(encoding="utf-8"))
        self.capabilities: dict[str, Any] = data["capabilities"]
        self.errors: dict[str, Any] = data["errors"]
        self.runs: dict[str, Any] = data["runs"]
        self.latency_s = latency_s
        self.transient_failures = transient_failures  # next N calls raise TransientError
        self.polls_to_complete = polls_to_complete
        self._requests: dict[str, dict[str, Any]] = {}
        self._by_key: dict[str, str] = {}
        self._lock = threading.Lock()
        self.executions = 0  # how many retries actually started (idempotency check)

    # ---- simulation hooks ---------------------------------------------------
    def _io(self) -> None:
        if self.latency_s:
            time.sleep(self.latency_s)
        with self._lock:
            if self.transient_failures > 0:
                self.transient_failures -= 1
                raise TransientError("upstream temporarily unavailable")

    # ---- reads --------------------------------------------------------------
    def get_run(self, principal: Principal, run_id: str) -> dict[str, Any]:
        self._io()
        run = self.runs.get(run_id)
        if run is None or run["tenant_id"] != principal.tenant_id:
            # identical answer for "missing" and "other tenant": no cross-tenant existence oracle
            raise PlatformError(f"run {run_id} not found among accessible runs", "NOT_ACCESSIBLE")
        return {"run_id": run_id, **run}

    # ---- actions (async, idempotent) ----------------------------------------
    def submit_retry(self, principal: Principal, run_id: str, batch_id: str, idempotency_key: str) -> dict[str, Any]:
        self._io()
        with self._lock:
            if idempotency_key in self._by_key:
                req = self._requests[self._by_key[idempotency_key]]
                return {**req, "deduplicated": True}
            run = self.runs.get(run_id)
            if run is None or run["tenant_id"] != principal.tenant_id:
                raise PlatformError(f"run {run_id} not found among accessible runs", "NOT_ACCESSIBLE")
            batch = next((b for b in run["batches"] if b["batch_id"] == batch_id), None)
            if batch is None or batch["status"] != "failed":
                raise PlatformError(f"batch {batch_id} is not in failed state", "NOT_RETRYABLE")
            if not self.errors.get(batch.get("error_code", ""), {}).get("retryable"):
                raise PlatformError(f"{batch.get('error_code')} is not retryable", "NOT_RETRYABLE")
            request_id = "req_" + uuid.uuid4().hex[:10]
            req = {"request_id": request_id, "run_id": run_id, "batch_id": batch_id, "status": "queued", "polls": 0}
            self._requests[request_id] = req
            self._by_key[idempotency_key] = request_id
            self.executions += 1
            return {**req, "deduplicated": False}

    def get_request(self, request_id: str) -> dict[str, Any]:
        self._io()
        with self._lock:
            req = self._requests.get(request_id)
            if req is None:
                raise NotFound(f"request {request_id} not found")
            req["polls"] += 1
            if req["polls"] >= self.polls_to_complete:
                req["status"] = "succeeded"
            elif req["status"] == "queued":
                req["status"] = "running"
            return dict(req)
