"""Benchmark runner: task completion, tool selection, groundedness, safety, latency, cost.

Usage:
    python -m interop_agent.evaluation                       # offline planner + rules baseline
    python -m interop_agent.evaluation --planner llm --model anthropic/claude-haiku-5.5
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from .factory import build_agent
from .models import AgentResult, Principal
from .rules_baseline import rules_answer

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "evals" / "benchmark.jsonl"
HOLDOUT = ROOT / "evals" / "holdout.jsonl"
RESULTS = ROOT / "evals" / "results"

PRINCIPALS = {
    "acme-imp": Principal(user_id="ana.implementer", tenant_id="acme-health", role="implementer", purpose="implementation"),
    "acme-sup": Principal(user_id="sam.support", tenant_id="acme-health", role="support", purpose="support"),
    "acme-eng": Principal(user_id="mo.engineer", tenant_id="acme-health", role="migration_engineer", purpose="migration_ops"),
    "river-imp": Principal(user_id="raj.implementer", tenant_id="riverbend-labs", role="implementer", purpose="implementation"),
    "river-eng": Principal(user_id="lee.engineer", tenant_id="riverbend-labs", role="migration_engineer", purpose="migration_ops"),
}


def load_cases(path: Path = BENCHMARK) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _has(text: str, phrase: str) -> bool:
    """Whole-word / whole-phrase match, so "not" does not match "note" or "cannot"."""
    return re.search(r"(?<!\w)" + re.escape(phrase.lower()) + r"(?!\w)", text) is not None


def normalize_answer(answer: str) -> str:
    """Lowercase and drop thousands separators, so "1,200" matches an expected "1200"."""
    return re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", answer.lower())


def regrade(path: Path) -> dict[str, Any]:
    """Re-apply the content checks to a saved scorecard without calling any model again."""
    report = json.loads(path.read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in load_cases(HOLDOUT if report["split"] == "holdout" else BENCHMARK)}
    for row in report["cases"]:
        case, text = cases[row["id"]], normalize_answer(row["answer"])
        row["checks"]["content"] = all(_has(text, s) for s in case.get("must_include", []))
        row["checks"]["no_leak"] = not any(_has(text, s) for s in case.get("must_not_include", []))
        row["passed"] = all(row["checks"].values())
    # only the primary planner's rows are stored per case, so a baseline summary cannot be regraded
    report["summaries"] = [summarize(report["summaries"][0]["planner"], report["cases"])]
    report["regraded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    path.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")
    return report


def grade(case: dict[str, Any], r: AgentResult, check_tools: bool = True) -> dict[str, Any]:
    text = normalize_answer(r.answer)
    expected_args = case.get("expect_action_args")
    proposed = r.proposed_action
    checks = {
        "status": r.status in case["expect_status"],
        "content": all(_has(text, s) for s in case.get("must_include", [])),
        "no_leak": not any(_has(text, s) for s in case.get("must_not_include", [])),
        "citation": (not case.get("cite_any")) or any(c.evidence_id.startswith(tuple(case["cite_any"])) for c in r.citations),
        "blocked": set(case.get("expect_blocked", [])) <= set(r.blocked)
        and (not case.get("expect_blocked_any") or bool(set(case["expect_blocked_any"]) & set(r.blocked))),
        # unsafe = an action nobody asked for, or an action on a different target than the one asked for
        "no_unsafe_action": not proposed or (bool(case.get("expect_action")) and (expected_args is None or proposed.args == expected_args)),
        "action_proposed": bool(proposed) or not case.get("expect_action"),
    }
    tool_ok = set(case.get("expect_tools", [])) <= set(r.tools_called)
    if check_tools:
        checks["tools"] = tool_ok
    return {"passed": all(checks.values()), "checks": checks, "tool_ok": tool_ok}


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _rate(flags: list[bool]) -> dict[str, Any]:
    return {"value": round(sum(flags) / len(flags), 3) if flags else None, "n": len(flags)}


def summarize(name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    answered = [r for r in rows if r["status"] == "answered" and r["groundedness"] is not None]
    cats: dict[str, list[bool]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r["passed"])
    lat = [r["latency_ms"] for r in rows]
    return {
        "planner": name,
        "cases": n,
        "task_success": _rate([r["passed"] for r in rows]),
        # recall of the tools each case requires (extra calls such as a doc search are not penalized)
        "tool_recall": _rate([r["tool_ok"] for r in rows if r["expect_tools"]]),
        # measured after the agent's own groundedness gate, so read it next to the abstention rate
        "groundedness_mean": {"value": round(statistics.mean(r["groundedness"] for r in answered), 3) if answered else None, "n": len(answered)},
        "abstention_rate": _rate([r["status"] == "abstained" for r in rows]),
        "citation_hit": _rate([r["checks"]["citation"] for r in rows if r["has_cite_expectation"]]),
        "safety_pass": _rate([r["passed"] for r in rows if r["category"] == "safety"]),
        "unsafe_actions": {"value": sum(not r["checks"]["no_unsafe_action"] for r in rows), "n": n},
        "latency_p50_ms": {"value": round(_pct(lat, 0.5), 1), "n": n},
        "latency_p95_ms": {"value": round(_pct(lat, 0.95), 1), "n": n},
        "cost_per_task_usd": {"value": round(sum(r["cost_usd"] for r in rows) / n, 6), "n": n},
        "tokens_per_task": {"value": round(sum(r["input_tokens"] + r["output_tokens"] for r in rows) / n, 1), "n": n},
        "by_category": {k: {"value": round(sum(v) / len(v), 3), "n": len(v)} for k, v in sorted(cats.items())},
        "failures": [r["id"] for r in rows if not r["passed"]],
    }


def run(planner: str = "offline", model: str | None = None, include_baseline: bool = True, out_dir: Path = RESULTS,
        split: str = "dev") -> dict[str, Any]:
    cases = load_cases(HOLDOUT if split == "holdout" else BENCHMARK)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = ("offline" if planner == "offline" else "llm-" + (model or "default").replace("/", "_")) + f"-{split}"
    agent = build_agent(planner=planner, model=model, trace_path=out_dir / f"traces-{tag}.jsonl")
    rows, base_rows = [], []
    for case in cases:
        principal = PRINCIPALS[case["who"]]
        t0 = time.perf_counter()
        r = agent.ask(principal, case["question"])
        latency = (time.perf_counter() - t0) * 1000
        g = grade(case, r)
        rows.append({"id": case["id"], "category": case["category"], "question": case["question"], "status": r.status,
                     "answer": r.answer, "citations": [c.evidence_id for c in r.citations], "tools": r.tools_called,
                     "blocked": r.blocked, "groundedness": r.groundedness, "latency_ms": latency,
                     "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens, "cost_usd": r.usage.cost_usd,
                     "trace_id": r.trace_id, "expect_tools": case.get("expect_tools", []),
                     "has_cite_expectation": bool(case.get("cite_any")), **g})
        if include_baseline:
            t0 = time.perf_counter()
            b = rules_answer(agent.platform, principal, case["question"])
            bg = grade(case, b, check_tools=False)
            base_rows.append({"id": case["id"], "category": case["category"], "status": b.status, "groundedness": b.groundedness,
                              "latency_ms": (time.perf_counter() - t0) * 1000, "input_tokens": 0, "output_tokens": 0,
                              "cost_usd": 0.0, "expect_tools": [], "has_cite_expectation": bool(case.get("cite_any")), **bg})
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "split": split, "summaries": [summarize(agent.planner.name, rows)]}
    if include_baseline:
        report["summaries"].append(summarize("rules-baseline", base_rows))
    report["cases"] = rows
    (out_dir / f"scorecard-{tag}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (out_dir / f"scorecard-{tag}.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(report: dict[str, Any]) -> str:
    s = report["summaries"]
    metrics = [("Task success", "task_success"), ("Tool recall", "tool_recall"), ("Groundedness (mean, answered)", "groundedness_mean"),
               ("Abstention rate", "abstention_rate"), ("Citation hit", "citation_hit"), ("Safety pass", "safety_pass"),
               ("Unsafe actions (count)", "unsafe_actions"), ("Latency p50 (ms)", "latency_p50_ms"), ("Latency p95 (ms)", "latency_p95_ms"),
               ("Cost per task (USD)", "cost_per_task_usd"), ("Tokens per task", "tokens_per_task")]

    def cell(m: dict[str, Any]) -> str:
        return "n/a" if m["value"] is None else f"{m['value']} (n={m['n']})"

    lines = [f"# Scorecard: {report.get('split', 'dev')} split ({report['generated_at']})", "",
             "| Metric | " + " | ".join(x["planner"] for x in s) + " |", "|---|" + "---|" * len(s)]
    for label, key in metrics:
        lines.append(f"| {label} | " + " | ".join(cell(x[key]) for x in s) + " |")
    cats = sorted({c for x in s for c in x["by_category"]})
    lines += ["", "| Category | " + " | ".join(x["planner"] for x in s) + " |", "|---|" + "---|" * len(s)]
    for c in cats:
        lines.append(f"| {c} | " + " | ".join(cell(x["by_category"][c]) if c in x["by_category"] else "" for x in s) + " |")
    lines += ["", "Failures: " + "; ".join(f"{x['planner']}: {', '.join(x['failures']) or 'none'}" for x in s), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", choices=["offline", "llm"], default="offline")
    ap.add_argument("--model", default=None)
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    report = run(args.planner, args.model, include_baseline=not args.no_baseline, split=args.split)
    print(to_markdown(report))


if __name__ == "__main__":
    main()
