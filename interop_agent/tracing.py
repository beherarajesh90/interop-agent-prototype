"""Agent traces as JSONL spans, with a PHI-redaction pass before anything is stored.

Redaction runs on every span attribute, on tool output before it reaches the
model, and on the user's question at session start. It is a best-effort pattern
list (SSN, MRN, dates, phone, email, labelled names), NOT de-identification:
an unlabelled name in free text ("Jane Doe called") is not caught. Production
would add an NER-based detector and keep PHI out of prompts by design.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN]"),
    (re.compile(r"\b(SSN)[:#\s]*\d{9}\b", re.I), r"\1 [SSN]"),
    (re.compile(r"\b(MRN)[-:#\s]*\d{4,}\b", re.I), r"\1 [MRN]"),
    (re.compile(r"\b(?:19|20)\d{2}-\d{2}-\d{2}\b"), "[DATE]"),
    (re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)?\d{2}\b"), "[DATE]"),
    # labelled names: "Patient: jane doe", "PATIENT JANE DOE", "pt John O'Brien"
    (re.compile(r"\b((?i:patient|pt)\.?)\s*:\s*[A-Za-z][A-Za-z'-]+(?:\s+[A-Za-z][A-Za-z'-]+)?"), r"\1: [NAME]"),
    (re.compile(r"\b((?i:patient|pt)\.?)\s+[A-Z][A-Za-z'-]+\s+[A-Z][A-Za-z'-]+"), r"\1 [NAME]"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"), "[EMAIL]"),
    (re.compile(r"\(?\b\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b"), "[PHONE]"),
    (re.compile(r"\b((?i:phone|tel|call|ph))[:\s]*\+?1?\d{10}\b"), r"\1 [PHONE]"),
]


def redact(value: Any) -> Any:
    """Recursively mask PHI-like patterns in strings, lists and dicts."""
    if isinstance(value, str):
        out = value
        for pattern, repl in _PATTERNS:
            out = pattern.sub(repl, out)
        return out
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    return value


class Tracer:
    """Collects spans per trace; optionally appends them to a JSONL file."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.spans: dict[str, list[dict[str, Any]]] = {}

    def new_trace(self) -> str:
        trace_id = "tr_" + uuid.uuid4().hex[:12]
        self.spans[trace_id] = []
        return trace_id

    def event(self, trace_id: str, name: str, **attrs: Any) -> None:
        self._write(trace_id, {"name": name, "ts": time.time(), "latency_ms": 0.0, "attrs": attrs})

    @contextmanager
    def span(self, trace_id: str, name: str, **attrs: Any) -> Generator[dict[str, Any], None, None]:
        record: dict[str, Any] = {"name": name, "ts": time.time(), "attrs": dict(attrs)}
        start = time.perf_counter()
        try:
            yield record["attrs"]
        finally:
            record["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
            self._write(trace_id, record)

    def get(self, trace_id: str) -> list[dict[str, Any]]:
        return self.spans.get(trace_id, [])

    def _write(self, trace_id: str, record: dict[str, Any]) -> None:
        record = redact(record)
        record["trace_id"] = trace_id
        self.spans.setdefault(trace_id, []).append(record)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
