"""Start the live demo: API plus web UI on http://127.0.0.1:8000.

    python -m interop_agent.serve            # offline router, plus the LLM planner if OPENROUTER_API_KEY is set
    python -m interop_agent.serve --model openai/gpt-oss-120b
    python -m interop_agent.serve --port 8080

Binds to localhost only: identity comes from request headers, so this must not face the internet.
"""
from __future__ import annotations

import argparse
import os
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--model", help="OpenRouter model for the LLM planner (overrides INTEROP_AGENT_MODEL in .env)")
    a = ap.parse_args()
    if a.model:
        os.environ["INTEROP_AGENT_MODEL"] = a.model
    if not a.no_browser:
        webbrowser.open(f"http://127.0.0.1:{a.port}/")
    uvicorn.run("interop_agent.api:app", host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
