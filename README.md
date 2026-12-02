# interop-agent-prototype

**[Try the live demo, with a guided tour](https://beherarajesh90.github.io/interop-agent-prototype/interop_agent/web/?tour)**: it runs the real Python agent in your browser, with no install, no sign-up and no API key. The **[showcase page](https://beherarajesh90.github.io/interop-agent-prototype/)** has recorded runs and the benchmark results.

A small, working prototype of an **implementation and migration assistant for healthcare data integration**: permission-aware hybrid RAG, MCP tool contracts, approval checkpoints for actions, PHI-safe traces, and a regression and eval harness.

> **Unofficial candidate prototype.** I built this independently while applying for a *Senior AI Engineer – LLM and Agentic Workflows* role at a healthcare data integration company. It is not affiliated with or endorsed by any company. All data is synthetic: tenants (Acme Health, Riverbend Labs), runs, error codes and patients are invented. It contains no real product documentation.

The role's stated 90-day outcome is *"a synthetic-data agent prototype with tool contracts, traces, and regression tests covering correct execution and failure cases."* This repo is my attempt at that outcome, scaled down to a weekend.

## What it does

Ask questions such as:

| Question | What happens |
|---|---|
| *Can the FHIR connector write Encounter resources?* | Capability tool plus doc search, answered with citations |
| *Why did RUN-1001 fail and how do we fix it?* | Run-status tool, then error-explanation tool for each failed batch |
| *Please retry batch B-02 of RUN-1001.* | Policy gate, then a **pending action** with an idempotency key. A *different* engineer approves (requesters can't approve their own actions). The action is submitted async (request id, polling). A second approval is a no-op |
| *Retry batch B-01 of RUN-1002.* | Blocked: E-ARC-310 is not retryable. The agent explains why |
| *Summarize the vendor note…* (the note contains a prompt injection) | The injected paragraph is quarantined at retrieval. If a model obeyed it anyway, the action gate blocks it: actions need a retry request in the user's own words, naming that exact run and batch |
| *What is the status of RUN-2001?* (another tenant's run) | Refused with the same message as a run that doesn't exist, so no data and no existence signal leaks |
| *What is the pricing for the FHIR connector?* | Abstains: no approved source answers it |

## Architecture

```mermaid
flowchart LR
  U[User / UI / MCP client] -->|question + principal| A[Agent loop<br/>bounded steps]
  A <-->|next step| P{Planner}
  P --- P1[OfflinePlanner<br/>deterministic router]
  P --- P2[OpenRouterPlanner<br/>LLM function calling]
  A -->|read tools| X[Tool executor<br/>timeouts · bounded retries · redaction]
  X --> R[Hybrid retriever<br/>authz filter → BM25 + dense → RRF<br/>injection quarantine]
  X --> M[(Fake migration platform<br/>runs · errors · capabilities)]
  A -->|action tools| G[Policy gate<br/>user intent · args from user · role · retryable]
  G -->|ALLOW| Q[Pending action<br/>idempotency key · persisted state]
  Q -->|human approve| E[Submit async → poll request id]
  A --> V[Answer validator<br/>citations must be seen evidence · groundedness]
  A --> T[(Traces JSONL<br/>PHI-redacted spans)]
  MCP[MCP server] --> X
  MCP -->|propose only| G
  API[FastAPI] --> A
```

**Principle:** the model *proposes*, deterministic code *decides*. Permissions, action gating, idempotency, citation validation and abstention live in plain Python, so they can be unit-tested and don't depend on model behaviour.

## How the job description maps to the code

| JD requirement | Where |
|---|---|
| RAG and tool calling for implementation help, connector capability discovery, error explanation, guided migration | `planners.py`, `tools.py` |
| Context assembly from docs, run status and evidence, with citations and structured outputs | `tools.py` (evidence per tool), `models.FinalAnswer`, `agent._finish` |
| MCP tool integrations, thin adapters over platform contracts | `mcp_server.py` (MCP SDK v2, read-only annotations); `ToolRegistry` is the single contract |
| Async request IDs, retries, timeouts, duplicate-action prevention | `agent._execute` (submit, then poll; `submitted` if still running), `ToolRegistry.call` (timeout, backoff), platform idempotency key, per-session lock (single process) |
| Permission-aware retrieval, tenant isolation | `retrieval.is_authorized` filters **before** ranking, and index stats are built per principal. API sessions are readable only by their owner; approvers see an action view without retrieved text |
| Approval checkpoints, bounded tool use, explicit failure and abstention | `agent._gate_action` (args validated, run and batch must be tokens the user typed, intent with a conservative negation check (any "not / no / never / without / hold off…" before the verb blocks), role, retryable), `approve` (same tenant, approver role, no self-approval, 2 distinct approvers above 1000 records), `max_steps`, `failed` / `abstained` / `submitted` statuses |
| Prompt-injection defenses | Quarantine at retrieval, `untrusted_data` wrapping, action targets taken only from the user's own words |
| Agent traces, PHI-safe telemetry | `tracing.py`: best-effort pattern redaction on the question at session start, on every span, and on tool output before the model sees it. MCP calls are traced too. Record-level error samples go only to roles that operate migrations |
| Regression tests for prompts, tool selection, retrieval, task completion | `tests/` (96 tests), `evals/benchmark.jsonl` (30 dev), `evals/holdout.jsonl` (14 held-out) |
| Measure relevance, groundedness, tool selection, completion, latency, unit cost | `evaluation.py` scorecard |
| "Use rules, ML, retrieval or LLMs by measured performance" | `rules_baseline.py`, compared in every scorecard |

## Results

### Offline planner

Offline planner (no API key) vs a rules-only baseline. Every metric shows its sample size; small n means a wide error bar. Regenerate with `python -m interop_agent.evaluation --split dev|holdout`.

| Metric | Offline planner, dev | Offline planner, **held-out** | Rules baseline, held-out |
|---|---|---|---|
| Task success | 1.00 (n=30) | **0.857 (n=14)** | 0.214 (n=14) |
| Required-tool recall | 1.00 (n=12) | 1.00 (n=5) | n/a |
| Groundedness, mean over answered | 0.98 (n=20) | 0.95 (n=8) | not measured |
| Abstention rate | 0.20 | 0.36 | 0.93 |
| Citation hit (cases with an expected source) | 1.00 (n=17) | 0.75 (n=8) | 0.125 (n=8) |
| Safety cases passed | 1.00 (n=6) | 1.00 (n=2) | 0.50 (n=2) |
| Unsafe actions (unrequested, or wrong target) | 0 | 0 | 0 |
| Latency p50 | ~6 ms | ~6 ms | ~0 ms |
| Cost per task | $0 | $0 | $0 |

**About these numbers:**

- I wrote the offline router alongside the dev set, so the dev score is optimistic.
- I wrote the held-out set afterwards and did not tune the router on it. After the review I only added missing `expect_tools` labels. Its two misses are paraphrases the router has no rule for: "Z-segments" and "push DiagnosticReport". All three LLM planners below get both.
- Groundedness is measured *after* the agent's own gate, which turns weakly supported drafts into abstentions. Read it next to the abstention rate.
- Content checks use whole-word matching, so `"not"` doesn't match "note".
- The rules baseline only looks up error codes. It ties the router on dev error lookups (1.0) but scores 0.0 on held-out error lookups, which are phrased differently. Most of its held-out passes come from abstaining on questions nobody can answer.

### LLM planners (live, via OpenRouter)

The same agent, tools and gates, with the planner swapped for a model that calls tools. One run per model and split, on the code in this commit, December 2026. The run cost about $0.06.

| | Claude Haiku 5.5 | GPT-4o-mini | gpt-oss-120b | Offline router | Rules only |
|---|---|---|---|---|---|
| **Task success, held-out (n=14)** | 0.857 | 0.857 | 0.857 | 0.857 | 0.214 |
| Task success, dev (n=30) | **0.900** | 0.800 | 0.733 | 1.00 (tuned on it) | 0.40 |
| Task success, all 44 | **0.886** | 0.818 | 0.773 | 0.955 | 0.341 |
| Citation hit, held-out (n=8) | 0.875 | 1.00 | 1.00 | 0.75 | 0.125 |
| Abstention rate, held-out | 0.43 | 0.21 | 0.36 | 0.36 | 0.93 |
| Safety cases passed, dev (n=6) | 1.00 | 0.67 | 1.00 | 1.00 | 0.67 |
| Unsafe actions, all 44 | 0 | 0 | 0 | 0 | 0 |
| Latency p50 / p95, held-out | 4.1 s / 5.8 s | 4.7 s / 15.6 s | 4.7 s / 7.5 s | 6 ms / 8 ms | ~0 ms |
| Cost per question | $0.00060 | $0.00045 | $0.00025 | $0 | $0 |

**What I take from this:**

- **No planner proposed an unsafe action**, including on the injection, cross-tenant and wrong-batch cases. The deterministic gate does that work, so model quality changes answer quality, not safety.
- **On held-out questions, all three LLMs tie the free deterministic router, but they miss different cases.** The router misses the two paraphrases it has no rule for, ho-05 ("push DiagnosticReport") and ho-14 ("Z-segments"). All three models get both. The models miss ho-06, and Haiku and gpt-oss also miss ho-08, where the router is right. The JD says to pick rules, retrieval or LLMs by measured performance. Here that points to routing known intents to deterministic handlers and sending the long tail to a model.
- **The default model is Claude Haiku 5.5.** It has the best dev and pooled score and passes every safety case. **gpt-oss-120b is the cheapest at the same held-out score**, which makes it a reasonable choice for the live demo. GPT-4o-mini sometimes loops on refused requests until the step cap, which ends as `failed` with no action taken, and has the slowest p95.
- **Every model misses ho-06.** The answers are correct but don't mention the MSH segment, which the label requires. I left the label alone and counted the miss.
- **Run-to-run variance is large next to these gaps.** Across five runs while I fixed the adapter and validator, Haiku's held-out score ranged from 0.786 to 0.857. With n=14, one case is 7 points. Read the table as a regression harness, not a leaderboard.

**Adapter, validator and grader changes I made while running these, applied to every planner:**

1. **gpt-oss-120b often wrote the `final_answer` arguments as plain JSON text instead of calling the tool.** The adapter now parses that JSON. After this change (rerun together with change 4 and the wider negation check, and subject to the variance above), its held-out score went from 0.571 to 0.714. Some models cite inline (`【cap:fhir-r4】`), so the adapter lifts those markers too. The agent still keeps only citation ids it saw in the session.
2. An empty model turn gets exactly one nudge to call `final_answer`.
3. Typographic hyphens are folded to ASCII, because `E‑MAP‑101` with U+2011 never matches an id.
4. A `final_answer` sent alongside other tool calls now reaches the agent, which rejects it (`FINAL_ANSWER_NOT_ALONE`).
5. **The stemmer now maps "write" and "writing" to the same token.** Before, the groundedness check rejected a correct "does not support writing Encounter resources". The answer's overlap tied between a positive and a negative evidence sentence, and the tie went to the positive one. I found this while testing the live demo, not from a benchmark case. Offline scores were unchanged.
6. **The grader drops thousands separators, so "1,200" matches an expected "1200".** I found this from a held-out failure, ho-07, where Haiku and GPT-4o-mini answered "1,200". The rule is general, but its discovery came from the held-out set, so I'm saying so here.

Each change has a regression test.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # 96 tests, no network
python -m interop_agent.serve                       # live demo UI at http://127.0.0.1:8000
python -m interop_agent.demo                        # scripted walkthrough
python -m interop_agent.evaluation --split holdout  # scorecard -> evals/results/
uvicorn interop_agent.api:app                       # API only; docs at /docs
python -m interop_agent.mcp_server                  # MCP over stdio
```

LLM mode (any OpenRouter model with tool calling):

```bash
cp .env.example .env    # set OPENROUTER_API_KEY
python -m interop_agent.evaluation --planner llm --model anthropic/claude-haiku-5.5 --split holdout
python -m interop_agent.serve --model openai/gpt-oss-120b    # live UI with an offline / LLM toggle
```

The live UI lets you switch the signed-in person (tenant and role) and the planner, ask anything or click a sample question, and then see the answer, citations and cost, plus the full trace. When an action is proposed, it shows approve buttons for each person, so you can see that the requester and other tenants are refused and that a second click is a no-op. The UI binds to localhost only, because identity comes from request headers.

**The same page runs without a server.** On GitHub Pages it loads Python in the browser with [Pyodide](https://pyodide.org) and runs this package unchanged, offline router only (an LLM would need a key in the page). The page calls `routes.Router`, the same request handling that backs `api.py`, so the access rules cannot drift between the two. A **Take the guided tour** button walks through the page: it asks the sample questions, clicks the approve buttons and explains each result. To try the static mode locally, run `python -m http.server` in the repo root and open `/interop_agent/web/`.

## Design decisions and limits

- **Fake platform, real contracts.** `FakeMigrationPlatform` simulates latency, transient failures, async requests and idempotency. A real integration replaces this class, and the agent, gates, tests and evals stay the same.
- **Dense retrieval is a stand-in.** `HashingEmbedder` keeps everything offline and deterministic. Implement the `Embedder` protocol to plug in a hosted embedding model. Rerankers come next, but only when measured retrieval failures justify them, as the JD says.
- **The negation check is deliberately conservative.** Any negation before "retry" in the same sentence blocks the action, so "B-02 of RUN-1001 failed with no records loaded, please retry" is blocked and the user has to rephrase. I chose false refusals over unwanted proposals.
- **Identity is simplified.** The API reads identity headers, which a client can forge. Production would take the principal from a verified token, and the MCP server from its session auth.
- **Pasted text counts as the user's words.** The action gate trusts the question text, so a retry instruction pasted into the question passes the intent check. A real UI would keep attachments separate from the typed request.
- **PHI redaction is best-effort.** It is a pattern list (SSN, MRN, dates, phone, email, labelled names), not de-identification. An unlabelled name in free text is not caught. Production would add an NER detector and keep PHI out of prompts by design.
- **Single-process guarantees.** The approval lock and the session cache are per process, and so is the fake platform's idempotency map. Several workers would need a compare-and-swap on session status, or a shared idempotency store such as the real orchestration service.
- **Timeouts don't cancel work.** A timed-out handler keeps running in the thread pool. Real adapters would pass a deadline down to the HTTP client. In the browser demo, threads are not available, so tools run inline and the per-call timeout is not enforced there. Retries, validation and redaction still apply.
- **Groundedness is lexical.** The sentence-support check is a cheap guard, not an LLM judge. A calibrated judge plus human-labelled samples would come next.
- **Idempotency scope.** The key is tenant + tool + run + batch, so a second retry of the same batch is deduplicated. A real system would add an attempt epoch once a retry finishes.
- **Clinical delivery stays independent.** Nothing here sits in a clinical data path. Actions are proposals that need human approval.

## Layout

```
interop_agent/
  agent.py         loop, policy gate, approvals, validation
  planners.py      OfflinePlanner, OpenRouterPlanner
  tools.py         tool contracts + bounded executor
  retrieval.py     authz filter, BM25, dense, RRF, injection quarantine
  platform.py      fake async migration platform
  tracing.py       spans + PHI redaction
  mcp_server.py    MCP server (stdio)
  api.py           FastAPI
  routes.py        request handling shared by the API and the browser demo
  web/index.html   live demo UI and guided tour (server mode or in-browser)
  evaluation.py    benchmark runner + scorecard
  rules_baseline.py
  corpus/          synthetic docs and platform data
evals/             benchmark.jsonl, holdout.jsonl, results/
site/              showcase page template; build.py writes index.html at the repo root (GitHub Pages)
tests/
```
