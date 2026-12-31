"""Bad inputs are refused with a reason; broken tools and models degrade safely."""
import pandas as pd
import pytest

from basira import config

from .conftest import ANALYST, PUBLISHER


@pytest.mark.parametrize("change, expected", [
    (lambda d: d.update(charts=[]), "charts"),
    (lambda d: d["charts"][0].update(type="hologram"), "type"),
    (lambda d: d["charts"][0]["query"].update(measure="profit"), "profit"),
    (lambda d: d["charts"][2]["query"].update(by="planet"), "planet"),
    (lambda d: d["charts"][0].update(displayed={}), "displayed"),
    (lambda d: d["charts"][1].update(id="total_revenue"), "unique"),
    (lambda d: d["charts"][0]["query"].update(sql="DROP TABLE data"), "sql"),
])
def test_invalid_dashboard(engine, boards, orders, change, expected):
    change(boards.good)
    s = engine.start(boards.good, orders, ANALYST)
    assert s["status"] == "INVALID" and expected in s["reason"]


def test_empty_data(engine, boards, orders):
    assert engine.start(boards.good, orders.head(0), ANALYST)["status"] == "INVALID"


def test_missing_and_corrupt_files(engine, boards, tmp_path):
    assert engine.start(boards.good, tmp_path / "nope.csv", ANALYST)["status"] == "INVALID"
    (tmp_path / "bad.json").write_text("{not json")
    assert engine.start(tmp_path / "bad.json", tmp_path / "nope.csv", ANALYST)["status"] == "INVALID"


def test_short_outage_is_retried(engine, boards, orders):
    s = engine.start(boards.good, orders, ANALYST, fail_next=1)
    assert s["status"] == "CERTIFIED" and engine.metrics(s["run_id"])["retries"] == 1


def test_failed_check_is_delegated_again_by_the_critic(engine, boards, orders, monkeypatch):
    monkeypatch.setattr(config, "TOOL_ATTEMPTS", 1)         # no tool-level retry, so a check really fails
    s = engine.start(boards.good, orders, ANALYST, fail_next=1)
    assert s["status"] == "CERTIFIED" and s["rechecks"] == 1


def test_long_outage_is_never_certified(engine, boards, orders):
    s = engine.start(boards.good, orders, ANALYST, fail_next=10_000)
    assert s["status"] == "WAITING_APPROVAL" and "could not be completed" in s["flags"][0]
    assert engine.resume(s["run_id"], True, PUBLISHER)["status"] == "ACCEPTED_WITH_NOTES"


def test_works_on_unrelated_data(engine):
    df = pd.DataFrame({"team": ["a", "b"] * 50, "score": range(100)})
    board = {"name": "Teams", "charts": [{"id": "t", "type": "bar", "title": "Average score by team", "metric_label": "Score",
             "query": {"agg": "avg", "measure": "score", "by": "team"}, "displayed": {"a": 49, "b": 50}}]}
    assert engine.start(board, df, ANALYST)["status"] == "CERTIFIED"


def test_model_outage_falls_back_to_rules(fake_engine, boards, orders):
    engine, _ = fake_engine({"InjectionVerdict": TimeoutError("down"), "PlanAnswer": TimeoutError("down")})
    s = engine.start(boards.good, orders, ANALYST)
    assert s["findings"] == []
    assert s["status"] == "WAITING_APPROVAL"          # the second injection check is missing, so a human decides


def test_malformed_model_json_is_retried_once(fake_engine, boards, orders):
    engine, _ = fake_engine({"SummaryAnswer": ["Sure! Here you go", {"english": "All clear.", "arabic": "كل شيء سليم."}]})
    s = engine.start(boards.good, orders, ANALYST)
    assert s["summary"]["english"] == "All clear."
    assert any(e["kind"] == "retry" for e in engine.events(s["run_id"]))
