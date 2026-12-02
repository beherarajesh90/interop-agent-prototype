"""Wire the default components together."""
from __future__ import annotations

import os
from pathlib import Path

from .agent import Agent, SessionStore
from .planners import OfflinePlanner, OpenRouterPlanner
from .platform import FakeMigrationPlatform
from .retrieval import HybridRetriever
from .tools import ToolRegistry
from .tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines). Never overrides variables already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_agent(planner: str = "offline", model: str | None = None, trace_path: str | Path | None = None,
                state_dir: str | Path | None = None, platform: FakeMigrationPlatform | None = None, **agent_kwargs) -> Agent:
    registry = ToolRegistry(platform=platform or FakeMigrationPlatform(), retriever=HybridRetriever())
    if planner == "offline":
        chosen = OfflinePlanner()
    else:
        load_dotenv()
        chosen = OpenRouterPlanner(model=model)
    return Agent(chosen, registry, tracer=Tracer(trace_path), store=SessionStore(state_dir), **agent_kwargs)
