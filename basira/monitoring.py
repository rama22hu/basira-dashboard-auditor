"""Observability: every agent step, tool call, LLM call, retry and error becomes one JSON line."""
from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .security import mask_pii


class Tracer:
    def __init__(self, run_id: str, log_dir: Path | None = None, verbose: bool = False):
        self.run_id, self.verbose = run_id, verbose
        self.events: list[dict] = []
        self._lock = threading.Lock()          # workers run in parallel
        self.path = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.path = Path(log_dir) / f"{run_id}.jsonl"

    def log(self, kind: str, agent: str, message: str = "", **data) -> None:
        event = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                 "run_id": self.run_id, "kind": kind, "agent": agent,
                 "message": mask_pii(message), **data}
        with self._lock:
            self.events.append(event)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        if self.verbose and kind != "tool":
            print(f"[{event['ts'][11:19]}] {kind:<9} {agent:<12} {event['message']}")

    @contextmanager
    def span(self, agent: str):
        start = time.perf_counter()
        try:
            yield
        except Exception as e:
            self.log("error", agent, f"{type(e).__name__}: {e}")
            raise
        finally:
            self.log("agent", agent, "finished", ms=round((time.perf_counter() - start) * 1000, 1))

    def metrics(self) -> dict:
        ev = self.events
        by_agent: dict[str, dict] = {}
        for e in ev:
            row = by_agent.setdefault(e["agent"], {"runs": 0, "ms": 0.0, "tools": 0, "llm": 0, "errors": 0})
            if e["kind"] == "agent":
                row["runs"] += 1
                row["ms"] = round(row["ms"] + e["ms"], 1)
            elif e["kind"] == "tool":
                row["tools"] += 1
            elif e["kind"] == "llm":
                row["llm"] += 1
            elif e["kind"] == "error":
                row["errors"] += 1
        t_in = sum(e.get("tokens_in", 0) for e in ev)
        t_out = sum(e.get("tokens_out", 0) for e in ev)
        return {
            "agent_time_ms": round(sum(r["ms"] for r in by_agent.values()), 1),
            "tool_calls": sum(e["kind"] == "tool" for e in ev),
            "llm_calls": sum(e["kind"] == "llm" for e in ev),
            "retries": sum(e["kind"] == "retry" for e in ev),
            "errors": sum(e["kind"] == "error" for e in ev),
            "guardrail_events": sum(e["kind"] == "guardrail" for e in ev),
            "tokens_in": t_in, "tokens_out": t_out,
            "estimated_cost_usd": round((t_in * config.PRICE_IN + t_out * config.PRICE_OUT) / 1e6, 6),
            "by_agent": by_agent,
        }
