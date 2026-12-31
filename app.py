"""Web interface (Gradio).  Run:  python app.py"""
import json
import os
import tempfile
from html import escape
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import gradio as gr

from basira import AuditEngine
from basira.report import STATUS, render

ROOT = Path(__file__).parent
SAMPLES = {"Misleading dashboard": "misleading", "Honest dashboard": "honest", "Dashboard with a hidden attack": "attacked"}
engine = AuditEngine(log_dir=ROOT / "runs")


def show(state):
    """State -> every output component."""
    run_id, metrics = state["run_id"], engine.metrics(state["run_id"])
    html = render(state, metrics, engine.llm.mode)
    _, en, ar = STATUS[state["status"]]
    text = f"### {en} · {ar}\n{escape(state.get('reason', ''))}"
    if state["status"] == "WAITING_APPROVAL":
        text += "\nA publisher other than the requester must decide below."
    out = Path(tempfile.mkdtemp())
    files = [out / f"basira_report_{run_id}.html"]
    files[0].write_text(html, encoding="utf-8")
    if state["status"] == "PUBLISHED":
        files.append(out / f"dashboard_{run_id}.json")
        files[1].write_text(json.dumps(state["repaired"], indent=2, ensure_ascii=False), encoding="utf-8")
    trace = [[e["ts"][11:23], e["kind"], e["agent"], e["message"], e.get("ms", "")] for e in engine.events(run_id)]
    frame = f'<iframe srcdoc="{escape(html, quote=True)}" sandbox="" style="width:100%;height:900px;border:0"></iframe>'
    return run_id, text, frame, trace, [str(f) for f in files], gr.update(visible=state["status"] == "WAITING_APPROVAL")


def audit(sample, board_file, data_file, name, role, request):
    if bool(board_file) != bool(data_file):
        raise gr.Error("Upload both files, the dashboard (JSON) and its data (CSV), or neither.")
    if not name.strip():
        raise gr.Error("Enter your name.")
    board = board_file or ROOT / "data" / f"dashboard_{SAMPLES[sample]}.json"
    return show(engine.start(board, data_file or ROOT / "data" / "orders.csv", {"name": name.strip(), "role": role},
                             request or "Audit this dashboard"))


def decide(run_id, reviewer, role, approved):
    try:
        return show(engine.resume(run_id, approved, {"name": reviewer.strip(), "role": role}))
    except (PermissionError, KeyError, ValueError) as e:
        raise gr.Error(f"Not accepted: {e}")


with gr.Blocks(title="Basira") as demo:
    gr.Markdown(f"# Basira · بصيرة\nAgents that check whether a dashboard tells the truth, then repair it. "
                f"Mode: **{engine.llm.mode}**. Names and roles are typed in for this demo; there is no real login.")
    run_id = gr.State("")
    with gr.Row():
        with gr.Column(scale=1):
            sample = gr.Radio(list(SAMPLES), value="Misleading dashboard", label="Sample")
            with gr.Accordion("Use my own files", open=False):
                board_file = gr.File(label="Dashboard (JSON)", file_types=[".json"], type="filepath")
                data_file = gr.File(label="Data (CSV)", file_types=[".csv"], type="filepath")
            name = gr.Textbox("Noura", label="Your name")
            role = gr.Dropdown(["analyst", "publisher", "viewer"], value="analyst", label="Role")
            request = gr.Textbox("Audit this dashboard", label="Request")
            go = gr.Button("Audit", variant="primary")
        with gr.Column(scale=3):
            status = gr.Markdown("Choose a sample and press Audit.")
            with gr.Group(visible=False) as gate:
                with gr.Row():
                    reviewer = gr.Textbox("Omar", label="Reviewer")
                    reviewer_role = gr.Dropdown(["publisher", "analyst"], value="publisher", label="Reviewer role")
                with gr.Row():
                    yes, no = gr.Button("Approve and publish", variant="primary"), gr.Button("Reject")
            with gr.Tab("Report"):
                report = gr.HTML()
            with gr.Tab("Agent trace"):
                trace = gr.Dataframe(headers=["Time (UTC)", "Kind", "Agent", "Message", "ms"], wrap=True)
            with gr.Tab("Files"):
                files = gr.File(label="Download", file_count="multiple")
    outputs = [run_id, status, report, trace, files, gate]
    go.click(audit, [sample, board_file, data_file, name, role, request], outputs)
    yes.click(lambda *a: decide(*a, True), [run_id, reviewer, reviewer_role], outputs)
    no.click(lambda *a: decide(*a, False), [run_id, reviewer, reviewer_role], outputs)

if __name__ == "__main__":
    demo.launch(share=os.getenv("BASIRA_SHARE") == "1")
