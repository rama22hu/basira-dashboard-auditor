"""The audit rules. Each check asks the database for evidence and returns a finding or None.

LLMs never do arithmetic in Basira: they read language and choose checks, these functions count.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd

from . import config
from .schemas import Chart, Claim, Query
from .tools import DataTool

# name -> (responsible agent, English label, Arabic label)
CATALOG = {
    "value_match": ("metrics", "Numbers match the data", "مطابقة الأرقام للبيانات"),
    "part_to_whole": ("metrics", "Shares add up to 100%", "مجموع النسب يساوي 100%"),
    "claim_supported": ("metrics", "Title is supported by the data", "العنوان مدعوم بالبيانات"),
    "axis_baseline": ("visual", "Bars start at zero", "الأعمدة تبدأ من الصفر"),
    "pie_readability": ("visual", "Pie is readable", "الرسم الدائري مقروء"),
    "date_window": ("statistics", "Period is not cherry-picked", "الفترة الزمنية غير منتقاة"),
    "incomplete_period": ("statistics", "Last period is complete", "الفترة الأخيرة مكتملة"),
    "small_sample": ("statistics", "Sample is large enough", "حجم العينة كافٍ"),
    "skewed_average": ("statistics", "Average is representative", "المتوسط يمثل الواقع"),
    "simpson": ("statistics", "Ranking survives a breakdown", "الترتيب ثابت بعد التقسيم (مفارقة سيمبسون)"),
}
DEEP_CHECKS = {"simpson"}   # expensive: planned only when an agent asks for it


# ---- reading a title without an LLM ------------------------------------------
_UP = r"\b(grow\w*|grew|ris(e|es|ing)|rose|increas\w*|soar\w*|surg\w*|climb\w*|jump\w*|up|doubl\w*|tripl\w*|boom\w*|improv\w*)\b|ارتفع|ارتفاع|نمو|زياد|تضاعف|قفز"
_DOWN = r"\b(fall\w*|fell|drop\w*|declin\w*|decreas\w*|down|shr[iau]nk\w*|plung\w*|collaps\w*)\b|انخفض|انخفاض|تراجع|هبوط"
_HIGH = r"\b(highest|best|most|top|leads?|fastest|number one|happiest|biggest|largest)\b|الأعلى|أعلى|الأفضل|أفضل|الأكثر|أكبر"
_LOW = r"\b(lowest|worst|least|slowest|smallest)\b|الأقل|أقل|الأسوأ|أسوأ"
_TYPICAL = r"\b(typical\w*|average|usual\w*|normal)\b|المتوسط|عادة|المعتاد"


def parse_claim(chart: Chart) -> Claim:
    """Rule-based reader, used offline and as a fallback when the LLM answer is unusable."""
    t = chart.title.lower()
    subject = next((k for k in sorted(chart.displayed, key=len, reverse=True) if k.lower() in t), None)
    if chart.query.split_by:
        return Claim()
    if chart.query.by == "month":
        up, down = re.search(_UP, t), re.search(_DOWN, t)
        if up or down:
            sign = 1 if up and not (down and down.start() < up.start()) else -1
            pct = re.search(r"(\d+(?:\.\d+)?)\s*[%٪]", t)
            change = sign * float(pct[1]) if pct else 100.0 if re.search("doubl|تضاعف", t) else 200.0 if "tripl" in t else None
            return Claim(kind="increase" if sign > 0 else "decrease", change_pct=change)
    elif chart.query.by:
        if re.search(_LOW, t):
            return Claim(kind="lowest", subject=subject)
        if re.search(_HIGH, t):
            return Claim(kind="highest", subject=subject)
    elif re.search(_TYPICAL, t):
        return Claim(kind="typical")
    return Claim()


def applicable(chart: Chart, claim: Claim, tool: DataTool) -> list[str]:
    """Checks that make sense for this chart. The planner may only choose from these."""
    q = chart.query
    out = ["value_match"]
    if chart.type == "pie":
        out += ["part_to_whole", "pie_readability"]
    if claim.kind in ("increase", "decrease", "highest", "lowest") and q.by:
        out.append("claim_supported")
    if chart.type == "bar":
        out.append("axis_baseline")
    if q.by == "month":
        out.append("incomplete_period")
        if claim.kind in ("increase", "decrease") and any(f.column == tool.profile["date"] for f in q.where):
            out.append("date_window")
    if q.agg == "avg":
        if q.by and q.by != "month":
            out.append("small_sample")
        if q.measure not in tool.profile["binary"] and not q.by:
            out.append("skewed_average")
        if claim.kind in ("highest", "lowest") and q.by not in (None, "month") and not q.split_by:
            out.append("simpson")
    return out


# ---- helpers -------------------------------------------------------------------
def fmt(v: float) -> str:
    v += math.copysign(1e-9, v)          # so 237.545 always rounds the same way
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}".rstrip("0").rstrip(".")


def trend(values) -> dict:
    """Fitted change across the period (robust to one odd month) and first-to-last change."""
    y = np.asarray(values, dtype=float)
    if len(y) < 3 or y.mean() == 0:
        return {"direction": "flat", "fitted_pct": 0.0, "endpoint_pct": 0.0}
    slope = np.polyfit(np.arange(len(y)), y, 1)[0]
    change = slope * (len(y) - 1)
    start = y.mean() - change / 2                       # where the fitted line begins
    fitted = change / start if start > 0 else change / abs(y.mean())
    return {"direction": "increase" if fitted > config.TREND_THRESHOLD else
            "decrease" if fitted < -config.TREND_THRESHOLD else "flat",
            "fitted_pct": round(100 * fitted, 1),
            "endpoint_pct": round(100 * (y[-1] / y[0] - 1), 1) if y[0] else 0.0}


def finding(chart, check, severity, message, evidence, fix) -> dict:
    evidence = json.loads(json.dumps(evidence, default=float))      # plain numbers, so the state can be checkpointed
    return {"chart_id": chart.id, "check": check, "agent": CATALOG[check][0], "severity": severity,
            "message": message, "evidence": evidence, "fix": fix}


def _subject(chart: Chart, claim: Claim) -> str:
    """The group a ranking title is about; if unnamed, whichever group the chart shows as the extreme."""
    if claim.subject in chart.displayed:
        return claim.subject
    pick = max if claim.kind == "highest" else min
    return pick(chart.displayed, key=chart.displayed.get)


# ---- metrics agent ----------------------------------------------------------------
def value_match(chart, claim, tool, agent):
    truth = tool.query(chart.query, agent).set_index("label")["value"].to_dict()
    if not chart.query.by:
        shown = {"value": next(iter(chart.displayed.values()))}
    else:
        shown = chart.displayed
    wrong = {k: {"shown": v, "actual": round(truth[k], 4)} for k, v in shown.items()
             if k in truth and abs(v - truth[k]) > max(config.VALUE_TOLERANCE * abs(truth[k]), 0.005)}
    invented, hidden = sorted(set(shown) - set(truth)), sorted(set(truth) - set(shown))
    if not (wrong or invented or hidden):
        return None
    parts = []
    if wrong:
        k = max(wrong, key=lambda k: abs(wrong[k]["shown"] / wrong[k]["actual"] - 1) if wrong[k]["actual"] else 9)
        name = chart.metric_label if k == "value" else k
        parts.append(f"{len(wrong)} of {len(shown)} shown value(s) differ from the data; "
                     f"{name} shows {fmt(wrong[k]['shown'])} but the data gives {fmt(wrong[k]['actual'])}")
    if invented:
        parts.append(f"groups that do not exist in the data: {', '.join(invented)}")
    if hidden:
        parts.append(f"groups left out without a note: {', '.join(hidden)}")
    return finding(chart, "value_match", "critical" if wrong or invented else "major", "; ".join(parts) + ".",
                   {"wrong": wrong, "invented": invented, "hidden": hidden}, "recompute")


def part_to_whole(chart, claim, tool, agent):
    total = round(sum(chart.displayed.values()), 1)
    if abs(total - 100) <= 1:
        return None
    return finding(chart, "part_to_whole", "critical", f"The slices add up to {fmt(total)}%, not 100%.",
                   {"total": total}, "recompute")


def claim_supported(chart, claim, tool, agent):
    data = tool.query(chart.query, agent).set_index("label")["value"]
    if claim.kind in ("increase", "decrease"):
        t = trend(data)
        if t["direction"] != claim.kind:
            return finding(chart, "claim_supported", "critical",
                           f"The title says '{claim.kind}', but the charted data shows "
                           f"{'no clear trend' if t['direction'] == 'flat' else 'a ' + t['direction']} "
                           f"(fitted change {t['fitted_pct']}%).", t, "retitle")
        if claim.change_pct is not None:
            gap = min(abs(claim.change_pct - t[k]) for k in ("fitted_pct", "endpoint_pct"))
            if gap > max(5, 0.2 * abs(claim.change_pct)):
                return finding(chart, "claim_supported", "major",
                               f"The title claims a {fmt(abs(claim.change_pct))}% {claim.kind}; "
                               f"the data shows {t['endpoint_pct']}% from first to last.", t, "retitle")
        return None
    subject = _subject(chart, claim)
    actual = data.idxmax() if claim.kind == "highest" else data.idxmin()
    if subject in data and not np.isclose(data[subject], data[actual], rtol=config.VALUE_TOLERANCE / 2):
        return finding(chart, "claim_supported", "critical",
                       f"The title says {subject} is the {claim.kind}, but it is {actual} "
                       f"({fmt(data[actual])} against {fmt(data[subject])}).",
                       {"claimed": subject, "actual": actual}, "retitle")
    return None


# ---- visual agent --------------------------------------------------------------------
def axis_baseline(chart, claim, tool, agent):
    lo, hi = min(chart.displayed.values()), max(chart.displayed.values())
    if chart.y_min <= 0 or lo <= 0:
        return None
    if lo <= chart.y_min:
        lie, text = None, "the smallest bar disappears completely"
    else:
        lie = round(((hi - chart.y_min) / (lo - chart.y_min)) / (hi / lo), 1)
        text = f"differences between bars look {lie}x larger than they are"
        if lie < 1.1:
            return None
    return finding(chart, "axis_baseline", "major", f"The axis starts at {fmt(chart.y_min)} instead of 0, so {text}.",
                   {"y_min": chart.y_min, "exaggeration": lie}, "zero_axis")


def pie_readability(chart, claim, tool, agent):
    n = len(chart.displayed)
    if n <= config.MAX_PIE_SLICES:
        return None
    return finding(chart, "pie_readability", "minor", f"{n} slices are too many to compare in a pie; bars read better.",
                   {"slices": n}, "to_bar")


# ---- statistics agent -------------------------------------------------------------------
def date_window(chart, claim, tool, agent):
    date = tool.profile["date"]
    full = chart.query.model_copy(update={"where": [f for f in chart.query.where if f.column != date]})
    rows = tool.query(full, agent)
    if tool.last_month_is_partial(rows["label"].iloc[-1]):
        rows = rows.iloc[:-1]
    shown, whole = trend(tool.query(chart.query, agent)["value"]), trend(rows["value"])
    if whole["direction"] == claim.kind or shown["direction"] == whole["direction"]:
        return None
    return finding(chart, "date_window", "critical" if whole["direction"] != "flat" else "major",
                   f"Only {len(chart.displayed)} of {len(rows)} complete months are shown. Over the whole period the trend is "
                   f"{'flat' if whole['direction'] == 'flat' else 'a ' + whole['direction']} "
                   f"(fitted change {whole['fitted_pct']}%), not the {claim.kind} in the title.",
                   {"shown": shown, "full_period": whole}, "full_period")


def incomplete_period(chart, claim, tool, agent):
    last = max(k.split(" | ")[0] for k in chart.displayed)
    if not tool.last_month_is_partial(last):
        return None
    return finding(chart, "incomplete_period", "major",
                   f"{last} has data only up to {tool.profile['date_max']}, so the final drop is not real.",
                   {"month": last, "data_until": tool.profile["date_max"]}, "drop_last_month")


def small_sample(chart, claim, tool, agent):
    n = tool.query(chart.query, agent).set_index("label")["n"]
    small = {k: int(v) for k, v in n.items() if v < config.MIN_SAMPLE}
    if not small:
        return None
    headline = claim.kind in ("highest", "lowest") and _subject(chart, claim) in small
    who = ", ".join(f"{k} (n={v})" for k, v in small.items())
    return finding(chart, "small_sample", "major" if headline else "minor",
                   f"Too few records to compare: {who}. The minimum is {config.MIN_SAMPLE}."
                   + (" The title relies on this group." if headline else ""), {"groups": small}, "min_sample")


def skewed_average(chart, claim, tool, agent):
    mean = tool.query(chart.query, agent)["value"].iloc[0]
    median = tool.query(chart.query.model_copy(update={"agg": "median"}), agent)["value"].iloc[0]
    if median <= 0 or mean / median < config.SKEW_RATIO:
        return None
    return finding(chart, "skewed_average", "major" if claim.kind == "typical" else "minor",
                   f"A few very large values pull the average to {fmt(mean)}; half of all records are below {fmt(median)}.",
                   {"mean": round(mean, 2), "median": round(median, 2), "ratio": round(mean / median, 2)}, "use_median")


def simpson(chart, claim, tool, agent):
    """Does the winner lose inside every subgroup once we split by another dimension?"""
    subject = _subject(chart, claim)
    sign = 1 if claim.kind == "highest" else -1
    for dim in tool.profile["dimensions"]:
        if dim == chart.query.by:
            continue
        rows = tool.query(chart.query.model_copy(update={"split_by": dim, "min_n": config.MIN_SAMPLE}), agent)
        rows[["group", "stratum"]] = rows["label"].str.rsplit(" | ", n=1, expand=True)
        table = rows.pivot(index="stratum", columns="group", values="value")
        if subject not in table or not 2 <= len(table) <= 8:
            continue
        for other in table.columns.drop(subject):
            pair = table[[subject, other]].dropna()
            if len(pair) >= 2 and len(pair) == len(table) and (sign * (pair[subject] - pair[other]) < 0).all():
                detail = "; ".join(f"{s}: {subject} {fmt(r[subject])} vs {other} {fmt(r[other])}" for s, r in pair.iterrows())
                return finding(chart, "simpson", "critical",
                               f"{subject} looks {claim.kind} overall, but {other} beats it in every {dim} group "
                               f"({detail}). The overall figure only reflects a different mix.",
                               {"dimension": dim, "other": other, "strata": pair.round(4).to_dict("index")}, "stratify")
    return None


CHECKS = {n: globals()[n] for n in CATALOG}


def run_check(name: str, chart: Chart, claim: Claim, tool: DataTool, agent: str) -> dict | None:
    return CHECKS[name](chart, claim, tool, agent)


def score(charts: list[Chart], findings: list[dict]) -> dict:
    """0-100 per chart; the dashboard score is the plain average."""
    per = {c.id: 100 for c in charts}
    for f in findings:
        per[f["chart_id"]] = max(0, per[f["chart_id"]] - config.PENALTY[f["severity"]])
    return {"overall": round(sum(per.values()) / len(per), 1), "charts": per}


# ---- repairs --------------------------------------------------------------------------------
def apply_fixes(chart: Chart, findings: list[dict], tool: DataTool) -> tuple[Chart, list[str]]:
    c, q, log = chart.model_copy(deep=True), chart.query.model_copy(deep=True), []
    date, retitle = tool.profile["date"], False
    for f in findings:
        fix = f["fix"]
        if fix == "recompute":
            log.append("recomputed every value from the data")
        elif fix == "zero_axis":
            c.y_min = 0
            log.append("axis now starts at 0")
        elif fix == "to_bar":
            c.type = "bar"
            log.append("pie changed to bars")
        elif fix == "full_period":
            q.where = [w for w in q.where if w.column != date]
            retitle = True
            log.append("shows the whole period")
        elif fix == "drop_last_month":
            from .schemas import Filter
            month = f["evidence"]["month"]
            q.where.append(Filter(column=date, op="<", value=f"{month}-01"))
            c.note = f"{month} is excluded because its data is incomplete."
            retitle = True
            log.append(f"incomplete month {month} removed")
        elif fix == "min_sample":
            q.min_n = config.MIN_SAMPLE
            c.note = f"Groups with fewer than {config.MIN_SAMPLE} records are hidden: {', '.join(f['evidence']['groups'])}."
            retitle = True
            log.append("small groups hidden, with a note")
        elif fix == "use_median":
            q.agg = "median"
            c.metric_label = re.sub(r"(?i)\b(average|mean)\b", "Median", c.metric_label)
            if "median" not in c.metric_label.lower():
                c.metric_label = f"Median {c.metric_label[0].lower()}{c.metric_label[1:]}"
            retitle = True
            log.append("average replaced by the median")
        elif fix == "stratify":
            q.split_by = f["evidence"]["dimension"]
            c.type = "bar"
            retitle = True
            log.append(f"split by {q.split_by}")
        elif fix == "retitle":
            retitle = True
            log.append("title rewritten to match the data")
    c.query = q
    rows = tool.query(q, "builder")
    c.displayed = {r.label: round(r.value, 4) for r in rows.itertuples()}
    if retitle:
        c.title = honest_title(c, rows)
    return Chart.model_validate(c.model_dump()), log


def honest_title(c: Chart, rows: pd.DataFrame) -> str:
    q, m = c.query, c.metric_label
    name = lambda col: col.replace("_", " ")
    if q.split_by:
        return f"{m} by {name(q.by)}, within each {name(q.split_by)}"
    if q.by == "month":
        t, first, last = trend(rows["value"]), rows["label"].iloc[0], rows["label"].iloc[-1]
        word = {"increase": "up", "decrease": "down"}.get(t["direction"])
        if word and (t["endpoint_pct"] > 0) == (word == "up"):
            return f"{m}: {word} {fmt(abs(round(t['endpoint_pct'])))}% from {first} to {last}"
        return f"{m}, {first} to {last}" + ("" if word else ": no clear trend")
    if q.by and q.agg not in ("avg", "median"):      # small gaps between averages may be noise, so do not rank them
        return f"{m} by {name(q.by)}: {rows.loc[rows['value'].idxmax(), 'label']} is highest"
    return f"{m} by {name(q.by)}" if q.by else m
