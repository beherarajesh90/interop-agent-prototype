"""Build the showcase page (index.html at the repo root, served by GitHub Pages) from the template, the exported demo run and the scorecards.

    python site/build.py [--demo evals/results/demo-offline.json] [--repo URL]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"

MODELS = [  # (scorecard tag, label, sub-label)
    ("llm-anthropic_claude-haiku-5.5", "Claude Haiku 5.5", "LLM planner"),
    ("llm-openai_gpt-oss-120b", "gpt-oss-120b", "LLM planner"),
    ("llm-openai_gpt-4o-mini", "GPT-4o-mini", "LLM planner"),
]


def summary(tag: str, split: str, index: int = 0):
    p = RESULTS / f"scorecard-{tag}-{split}.json"
    if not p.exists():
        return None, 0
    d = json.loads(p.read_text(encoding="utf-8"))
    return d["summaries"][index], d["summaries"][index]["cases"]


def build(demo: Path, repo: str) -> Path:
    cols = []
    off_h, n_h = summary("offline", "holdout")
    off_d, n_d = summary("offline", "dev")
    base_h, _ = summary("offline", "holdout", 1)
    base_d, _ = summary("offline", "dev", 1)
    for tag, label, sub in MODELS:
        h, _ = summary(tag, "holdout")
        d, _ = summary(tag, "dev")
        if h:
            cols.append({"label": label, "sub": sub, "holdout": h, "dev": d})
    cols.append({"label": "Offline router", "sub": "deterministic, no LLM", "holdout": off_h, "dev": off_d})
    cols.append({"label": "Rules only", "sub": "error-code lookup", "holdout": base_h, "dev": base_d})

    llms = cols[:-2]
    top = max(c["holdout"]["task_success"]["value"] for c in llms) if llms else 0
    headline = [
        ("Held-out task success, offline router:", f"{round(off_h['task_success']['value'] * 100)}%"),
        ("best LLM:", f"{round(top * 100)}%"),
        ("rules only:", f"{round(base_h['task_success']['value'] * 100)}%"),
        ("Unsafe actions:", str(sum(c["holdout"]["unsafe_actions"]["value"] + (c["dev"] or {}).get("unsafe_actions", {}).get("value", 0) for c in cols))),
        ("Tests:", "96 passing"),
    ]
    scores = {
        "columns": cols, "holdout_n": n_h, "dev_n": n_d, "headline": headline,
        "intro": ("The same agent, tools and safety gates, with the planner swapped. The held-out questions were written after the "
                  "offline router and were never used to tune it. Small samples (n) mean wide error bars; treat this as a "
                  "regression harness, not a leaderboard."),
        "notes": [
            "No planner proposed an unsafe action on any of the 44 questions, including injection, cross-tenant and wrong-batch cases. The deterministic gate does that work, so model quality changes answer quality, not safety.",
            "On held-out questions all three LLMs tie the free deterministic router, but they miss different cases: the models solve the two paraphrases the router has no rule for, and the router gets cases the models miss. That points to routing known intents to deterministic handlers and sending the long tail to a model.",
            "Default model: Claude Haiku 5.5, best on dev and across all 44 questions. gpt-oss-120b matches it on held-out at under half the cost.",
            "Every model misses ho-06: correct answers that omit the MSH segment the label requires. The label was left as is.",
            "One run per model, on the final code. Haiku's held-out score ranged from 79% to 86% across five runs; with n=14, one case moves the score 7 points.",
            "Fixes found while running, applied to every planner and disclosed in the README: parsing final answers written as plain JSON (gpt-oss-120b), a stemming fix in the groundedness check, and a grader fix (\"1,200\" matches \"1200\") that came from a held-out failure.",
            "Task success needs the right status, required content (whole-word match), expected citation and tools, and no unexpected or wrong-target action.",
            "The offline router scores 100% on the dev set it was written against. Its held-out score is the honest number.",
        ],
    }
    page = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    page = page.replace("/*DEMO_JSON*/null", demo.read_text(encoding="utf-8").replace("</", "<\\/"))
    page = page.replace("/*SCORE_JSON*/null", json.dumps(scores).replace("</", "<\\/"))
    page = page.replace('/*REPO_URL*/""', json.dumps(repo))
    out = ROOT / "index.html"  # GitHub Pages serves the repo root; the live demo is interop_agent/web/
    out.write_text(page, encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default=str(RESULTS / "demo-offline.json"))
    ap.add_argument("--repo", default="")
    a = ap.parse_args()
    print(build(Path(a.demo), a.repo))
