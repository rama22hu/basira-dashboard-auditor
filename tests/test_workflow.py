"""Normal scenarios: the graph takes the right path and the result is right."""
import json

import pytest

from .conftest import ANALYST, PUBLISHER

EXPECTED = {
    ("total_revenue", "value_match"), ("revenue_trend", "date_window"), ("city_revenue", "axis_baseline"),
    ("partner_on_time", "simpson"), ("typical_order", "skewed_average"), ("city_rating", "small_sample"),
    ("category_share", "value_match"), ("category_share", "part_to_whole"),
}


def test_honest_dashboard_is_certified_without_a_human(engine, boards, orders):
    s = engine.start(boards.good, orders, ANALYST)
    assert s["status"] == "CERTIFIED" and s["findings"] == [] and s["scores"]["overall"] == 100


def test_every_planted_problem_is_found_and_nothing_else(engine, boards, orders):
    s = engine.start(boards.bad, orders, ANALYST)
    assert {(f["chart_id"], f["check"]) for f in s["findings"]} == EXPECTED


def test_critic_sends_the_work_back_for_a_deeper_check(engine, boards, orders):
    s = engine.start(boards.bad, orders, ANALYST)
    assert s["rechecks"] == 1
    assert any(e["kind"] == "reflection" and "simpson" in e["message"] for e in engine.events(s["run_id"]))


def test_second_repair_round_fixes_what_the_first_one_exposed(engine, boards, orders):
    s = engine.start(boards.bad, orders, ANALYST)
    assert s["repairs"] == 2 and s["open_issues"] == [] and s["scores"]["after"]["overall"] == 100
    trend = next(c for c in s["repaired"]["charts"] if c["id"] == "revenue_trend")
    assert "2026-12" not in trend["displayed"] and "down" in trend["title"]


def test_nothing_is_published_before_approval(engine, boards, orders):
    s = engine.start(boards.bad, orders, ANALYST)
    assert s["status"] == "WAITING_APPROVAL" and "summary" not in s
    assert engine.resume(s["run_id"], True, PUBLISHER)["status"] == "PUBLISHED"


def test_reviewer_can_reject(engine, boards, orders):
    s = engine.start(boards.bad, orders, ANALYST)
    assert engine.resume(s["run_id"], False, PUBLISHER)["status"] == "REJECTED"


def test_false_ranking_title_is_caught(engine, boards, orders):
    boards.good["charts"][2]["title"] = "Beauty has the most orders"
    s = engine.start(boards.good, orders, ANALYST)
    assert [f["check"] for f in s["findings"]] == ["claim_supported"]


def test_arabic_title_is_understood(engine, boards, orders):
    boards.good["charts"][1]["title"] = "ارتفاع الإيرادات خلال السنة"
    s = engine.start(boards.good, orders, ANALYST)
    assert [f["check"] for f in s["findings"]] == ["claim_supported"]


def test_trace_file_records_tools_agents_and_decision(engine, boards, orders, tmp_path):
    s = engine.start(boards.bad, orders, ANALYST)
    engine.resume(s["run_id"], True, PUBLISHER)
    events = [json.loads(l) for l in (tmp_path / f"{s['run_id']}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {"agent", "tool", "reflection", "human", "guardrail"} <= {e["kind"] for e in events}
    assert all("ms" in e and "sql" in e for e in events if e["kind"] == "tool")
    m = engine.metrics(s["run_id"])
    assert m["tool_calls"] > 0 and m["errors"] == 0


@pytest.mark.parametrize("board", ["good", "bad"])
def test_report_renders(engine, boards, orders, board):
    from basira.report import render
    s = engine.start(getattr(boards, board), orders, ANALYST)
    html = render(s, engine.metrics(s["run_id"]))
    assert html.startswith("<!DOCTYPE html>") and "{{" not in html
