"""Command line:  python main.py                     (built-in demo)
                 python main.py --dashboard my.json --data my.csv --name Noura --role analyst"""
import argparse
import json
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from basira import AuditEngine
from basira.report import render


def main():
    p = argparse.ArgumentParser(description="Audit a dashboard with Basira")
    p.add_argument("--dashboard", default="data/dashboard_misleading.json")
    p.add_argument("--data", default="data/orders.csv")
    p.add_argument("--name", default="Noura")
    p.add_argument("--role", default="analyst")
    p.add_argument("--out", default="outputs")
    a = p.parse_args()

    engine = AuditEngine(verbose=True)
    state = engine.start(a.dashboard, a.data, {"name": a.name, "role": a.role})
    if state["status"] == "WAITING_APPROVAL":
        print(f"\nTrust score {state['scores']['overall']} -> {state['scores'].get('after', {}).get('overall', '-')}")
        reviewer = input("Reviewer name (must differ from the requester): ").strip()
        answer = input("Publish the corrected dashboard? [y/N] ").strip().lower() == "y"
        try:      # this demo trusts the typed name; a real deployment would take identity from SSO
            state = engine.resume(state["run_id"], answer, {"name": reviewer, "role": "publisher"})
        except PermissionError as e:
            print("Refused:", e)

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    report = out / f"report_{state['run_id']}.html"
    report.write_text(render(state, engine.metrics(state["run_id"]), engine.llm.mode), encoding="utf-8")
    if state["status"] == "PUBLISHED":
        (out / f"dashboard_{state['run_id']}.json").write_text(
            json.dumps(state["repaired"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nStatus: {state['status']} {state.get('reason', '')}\nReport: {report}\nTrace : runs/{state['run_id']}.jsonl")


if __name__ == "__main__":
    main()
