"""The orchestrator: a LangGraph state machine with parallel workers, two loops and a human gate."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from . import agents, config, security
from .llm import LLM
from .monitoring import Tracer
from .schemas import AuditState

WORKERS = ("metrics", "visual", "statistics")


def load_data(source) -> pd.DataFrame | None:
    """Read a CSV (or take a DataFrame) and turn date-like text columns into dates."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    for col in df.columns:
        if "date" in str(col).lower() and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="raise")
    return df


# ---- decision points ------------------------------------------------------------
def after_gate(state) -> str:
    return "planner" if state["status"] == "ACCEPTED" else END


def delegate(state) -> list[Send]:
    """Hierarchical delegation: wake only the specialists that have work, in parallel."""
    team = {p["agent"] for p in state["plan"]}
    return [Send(w, state) for w in WORKERS if w in team]


def after_critic(state) -> str:
    if state.get("requested"):
        return "planner"
    if state["findings"]:
        return "builder"
    return "human_approval" if state.get("flags") else "reporter"


def after_verifier(state) -> str:
    return "builder" if state["open_issues"] and state["repairs"] < config.MAX_REPAIRS else "human_approval"


class AuditEngine:
    def __init__(self, llm: LLM | None = None, log_dir: str | Path | None = "runs", verbose: bool = False):
        self.llm = llm or LLM.from_env()
        self.log_dir, self.verbose = log_dir, verbose
        self._ctx: dict[str, SimpleNamespace] = {}
        self.graph = self._build()

    # ---- graph ---------------------------------------------------------------------
    def _node(self, name: str, make):
        def node(state):
            ctx = self._ctx[state["run_id"]]
            with ctx.tracer.span(name):
                return make(ctx).run(state)
        return node

    def _build(self):
        g = StateGraph(AuditState)
        g.add_node("gatekeeper", self._node("gatekeeper", agents.GatekeeperAgent))
        g.add_node("planner", self._node("planner", agents.PlannerAgent))
        for w in WORKERS:
            g.add_node(w, self._node(w, lambda ctx, w=w: agents.SpecialistAgent(ctx, w)))
        g.add_node("critic", self._node("critic", agents.CriticAgent))
        g.add_node("builder", self._node("builder", agents.BuilderAgent))
        g.add_node("verifier", self._node("verifier", agents.VerifierAgent))
        g.add_node("human_approval", self._human)
        g.add_node("reporter", self._node("reporter", agents.ReporterAgent))

        g.add_edge(START, "gatekeeper")
        g.add_conditional_edges("gatekeeper", after_gate, ["planner", END])
        g.add_conditional_edges("planner", delegate, list(WORKERS))
        for w in WORKERS:
            g.add_edge(w, "critic")
        g.add_conditional_edges("critic", after_critic, ["planner", "builder", "human_approval", "reporter"])
        g.add_edge("builder", "verifier")
        g.add_conditional_edges("verifier", after_verifier, ["builder", "human_approval"])
        g.add_edge("human_approval", "reporter")
        g.add_edge("reporter", END)
        return g.compile(checkpointer=InMemorySaver())

    def _human(self, state):
        decision = interrupt({"question": "Publish the corrected dashboard?" if state.get("repaired")
                              else "Accept this audit?", "scores": state["scores"], "flags": state.get("flags", [])})
        self._ctx[state["run_id"]].tracer.log(
            "human", "human", f"{'approved' if decision['approved'] else 'rejected'} by {decision['by']}")
        return {"decision": decision}

    # ---- public API -------------------------------------------------------------------
    def start(self, dashboard: dict | str | Path, data, user: dict, request: str = "Audit this dashboard",
              fail_next: int = 0) -> dict:
        """Run until the audit ends or a human decision is needed (status WAITING_APPROVAL)."""
        run_id = uuid.uuid4().hex[:10]
        tracer = Tracer(run_id, self.log_dir, self.verbose)
        ctx = self._ctx[run_id] = SimpleNamespace(tracer=tracer, llm=self.llm, tool=None, df=None, fail_next=fail_next)
        tracer.log("info", "engine", f"run started by {user.get('name', '?')} in {self.llm.mode} mode")
        try:
            if not isinstance(dashboard, dict):
                dashboard = json.loads(Path(dashboard).read_text(encoding="utf-8"))
            dashboard = json.loads(json.dumps(dashboard, default=float))     # NumPy numbers become plain ones
            ctx.df = load_data(data)
        except Exception as e:
            tracer.log("error", "engine", f"input could not be read: {type(e).__name__}")
            return {"run_id": run_id, "status": "INVALID", "reason": f"input could not be read: {e}"}
        return self._advance(run_id, {"run_id": run_id, "user": user, "request": request,
                                      "dashboard": dashboard, "results": []})

    def resume(self, run_id: str, approved: bool, user: dict) -> dict:
        """Human approval: needs the publisher role, and nobody approves their own request."""
        if run_id not in self._ctx:
            raise KeyError(f"unknown run '{run_id}'")
        state, tracer = self.state(run_id), self._ctx[run_id].tracer
        if state["status"] != "WAITING_APPROVAL":
            raise ValueError("this run is not waiting for a decision")
        ok, why = security.authorize(user, "approve")
        if ok and user.get("name") == state["user"].get("name"):
            ok, why = False, "the requester cannot approve their own dashboard"
        if not ok:
            tracer.log("guardrail", "human", f"approval refused: {why}")
            raise PermissionError(why)
        return self._advance(run_id, Command(resume={"approved": bool(approved), "by": user["name"]}))

    def _advance(self, run_id, payload) -> dict:
        try:
            self.graph.invoke(payload, {"configurable": {"thread_id": run_id}, "recursion_limit": 40})
        except Exception as e:
            self._ctx[run_id].tracer.log("error", "engine", f"run failed: {type(e).__name__}")
            return {**self.state(run_id), "status": "FAILED", "reason": f"{type(e).__name__}: {e}"}
        return self.state(run_id)

    def state(self, run_id: str) -> dict:
        snap = self.graph.get_state({"configurable": {"thread_id": run_id}})
        out = dict(snap.values)
        if snap.next == ("human_approval",):
            out["status"] = "WAITING_APPROVAL"
        return out

    def metrics(self, run_id: str) -> dict:
        return self._ctx[run_id].tracer.metrics()

    def events(self, run_id: str) -> list[dict]:
        return self._ctx[run_id].tracer.events
