"""Turns a finished run into one self-contained HTML page: verdict, before/after charts, evidence, trace."""
from __future__ import annotations

import math
from html import escape as esc

from .checks import CATALOG, fmt

STATUS = {
    "CERTIFIED": ("good", "Certified", "معتمد"),
    "PUBLISHED": ("good", "Repaired and published", "أُصلح ونُشر"),
    "ACCEPTED_WITH_NOTES": ("warn", "Accepted with notes", "مقبول بملاحظات"),
    "WAITING_APPROVAL": ("warn", "Waiting for human approval", "بانتظار الموافقة البشرية"),
    "REJECTED": ("bad", "Repair rejected by reviewer", "رفضه المراجع"),
    "BLOCKED": ("bad", "Blocked: attack detected", "محظور: محاولة هجوم"),
    "DENIED": ("bad", "Access denied", "لا توجد صلاحية"),
    "INVALID": ("bad", "Invalid input", "مدخلات غير صالحة"),
    "FAILED": ("bad", "Run failed", "تعذر التنفيذ"),
}
W, H, L, R, T, B = 460, 230, 58, 14, 18, 40


def _ticks(lo, hi):
    step = 10 ** math.floor(math.log10((hi - lo) / 3 or 1))
    step *= next(m for m in (1, 2, 2.5, 5, 10) if (hi - lo) / (step * m) <= 4)
    t, out = math.ceil(lo / step - 1e-9) * step, []
    while t <= hi + step * 1e-6:
        out.append(t)
        t += step
    return out


def _short(v):
    for size, unit in ((1e6, "M"), (1e3, "K")):
        if abs(v) >= size * (1 if unit == "M" else 10):
            return f"{v / size:.1f}".rstrip("0").rstrip(".") + unit
    return fmt(v)


def _svg(inner, label):
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label, quote=True)}">{inner}</svg>'


def _axes(lo, hi, y):
    out = ""
    for t in _ticks(lo, hi):
        out += (f'<line class="grid" x1="{L}" x2="{W - R}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                f'<text class="tick" x="{L - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{_short(t)}</text>')
    return out + f'<line class="axis" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>'


def _bar(x, y, w, h, cls, tip):
    if h < .5:
        return f'<rect class="hit" x="{x:.1f}" y="{T}" width="{w:.1f}" height="{H - B - T}"><title>{tip}</title></rect>'
    r = min(4, h, w / 2)
    return (f'<path class="{cls}" d="M{x:.1f},{y + h:.1f}v{-(h - r):.1f}q0,{-r} {r},{-r}h{w - 2 * r:.1f}q{r},0 {r},{r}v{h - r:.1f}z">'
            f'<title>{tip}</title></path>')


def draw(c: dict) -> str:
    data, kind = c["displayed"], c["type"]
    if kind == "kpi":
        return f'<p class="kpi">{fmt(next(iter(data.values())))}</p>'
    items = list(data.items())
    if kind == "pie":
        total, angle, out, legend = sum(data.values()), -math.pi / 2, "", ""
        for i, (k, v) in enumerate(items):
            a2 = angle + 2 * math.pi * v / total
            p = lambda a: f"{115 + 90 * math.cos(a):.1f},{115 + 90 * math.sin(a):.1f}"
            out += (f'<path class="s{i % 8 + 1} slice" d="M115,115L{p(angle)}A90,90 0 {int(a2 - angle > math.pi)} 1 {p(a2)}Z">'
                    f'<title>{esc(k)}: {fmt(round(v, 1))}%</title></path>')
            legend += (f'<rect class="s{i % 8 + 1}" x="240" y="{48 + i * 30}" width="12" height="12" rx="2"/>'
                       f'<text x="260" y="{59 + i * 30}">{esc(k)}</text>'
                       f'<text class="num" x="{W - R}" y="{59 + i * 30}" text-anchor="end">{fmt(round(v, 1))}%</text>')
            angle = a2
        return _svg(out + legend, c["title"])

    lo = c["y_min"] if kind == "bar" else min(0, *data.values())
    hi = max(data.values()) * (1.12 if max(data.values()) > 0 else .9)
    hi = hi if hi > lo else lo + 1
    y = lambda v: T + (H - B - T) * (1 - (v - lo) / (hi - lo))
    out = _axes(lo, hi, y)
    if kind == "line":
        x = lambda i: L + 14 + i * (W - L - R - 34) / max(1, len(items) - 1)
        out += '<path class="line" d="M' + "L".join(f"{x(i):.1f},{y(v):.1f}" for i, (_, v) in enumerate(items)) + '"/>'
        step = math.ceil(len(items) / 6)
        for i, (k, v) in enumerate(items):
            out += f'<circle class="dot" cx="{x(i):.1f}" cy="{y(v):.1f}" r="4"/>'
            out += f'<circle class="hit" cx="{x(i):.1f}" cy="{y(v):.1f}" r="14"><title>{esc(k)}: {fmt(v)}</title></circle>'
            if i % step == 0:
                out += f'<text class="tick" x="{x(i):.1f}" y="{H - B + 18}" text-anchor="middle">{esc(k)}</text>'
        return _svg(out, c["title"])

    if c["query"].get("split_by"):
        groups = list(dict.fromkeys(k.rsplit(" | ", 1)[0] for k in data))
        strata = list(dict.fromkeys(k.rsplit(" | ", 1)[1] for k in data))
    else:
        groups, strata = [""], list(data)
    slot = (W - L - R) / len(strata)
    bw = min(36, slot * .8 / len(groups) - 2)
    for i, s in enumerate(strata):
        x0 = L + slot * (i + .5) - (bw + 2) * len(groups) / 2 + 1
        for j, g in enumerate(groups):
            key = f"{g} | {s}" if g else s
            if key not in data:
                continue
            v = data[key]
            xx = x0 + j * (bw + 2)
            out += _bar(xx, y(v), bw, max(0, H - B - y(v)), f"s{j % 8 + 1}", f"{esc(key)}: {fmt(v)}")
            if len(data) <= 8:
                out += f'<text class="num" x="{xx + bw / 2:.1f}" y="{min(y(v), H - B) - 5:.1f}" text-anchor="middle">{_short(v)}</text>'
        out += f'<text class="tick" x="{L + slot * (i + .5):.1f}" y="{H - B + 18}" text-anchor="middle">{esc(s[:14])}</text>'
    legend = "" if len(groups) == 1 else '<p class="legend">' + "".join(
        f'<span><i class="s{j % 8 + 1}"></i>{esc(g)}</span>' for j, g in enumerate(groups)) + "</p>"
    return legend + _svg(out, c["title"])


def _card(c, tag="", cls=""):
    rows = "".join(f"<tr><td>{esc(k)}</td><td>{fmt(v)}</td></tr>" for k, v in c["displayed"].items())
    note = f'<p class="note">{esc(c["note"])}</p>' if c["note"] else ""
    return (f'<figure class="{cls}">{f"<b class=tag>{tag}</b>" if tag else ""}<h3>{esc(c["title"])}</h3>'
            f'<p class="unit">{esc(c["metric_label"])}</p>{draw(c)}{note}'
            f'<details><summary>Data table</summary><table>{rows}</table></details></figure>')


def render(state: dict, metrics: dict, mode: str = "") -> str:
    tone, en, ar = STATUS[state["status"]]
    body = ""
    scores = state.get("scores")
    if scores:
        after = scores.get("after", {}).get("overall")
        body += (f'<section class="score"><div><span>Trust score as submitted</span><strong>{fmt(scores["overall"])}</strong></div>'
                 + (f'<div><span>After repair and re-audit</span><strong>{fmt(after)}</strong></div>' if after is not None else "")
                 + f'<div><span>Problems found</span><strong>{len(state["findings"])}</strong></div></section>')
    if state.get("summary"):
        body += (f'<section class="summary"><p>{esc(state["summary"]["english"])}</p>'
                 f'<p dir="rtl" lang="ar">{esc(state["summary"]["arabic"])}</p></section>')
    elif state.get("reason"):
        body += f'<section class="summary"><p>{esc(state["reason"])}</p></section>'
    if state.get("flags"):
        body += '<section class="summary"><p>For the reviewer: ' + esc("; ".join(state["flags"])) + "</p></section>"

    if scores:
        fixed = {c["id"]: c for c in (state.get("repaired") or {}).get("charts", [])}
        clean = []
        for c in state["dashboard"]["charts"]:
            mine = [f for f in state["findings"] if f["chart_id"] == c["id"]]
            if not mine:
                clean.append(c)
                continue
            actions = [a for l in state.get("repair_log", []) if l["chart_id"] == c["id"] for a in l["actions"]]
            body += '<section class="case"><ul>' + "".join(
                f'<li><b class="sev {f["severity"]}">{f["severity"]}</b><div><h4>{esc(CATALOG[f["check"]][1])}: failed'
                f'<span dir="rtl" lang="ar">{CATALOG[f["check"]][2]}</span></h4><p>{esc(f["message"])}</p></div></li>'
                for f in mine) + "</ul>"
            body += '<div class="pair">' + _card(c, "As submitted", "before")
            if c["id"] in fixed:
                body += _card(fixed[c["id"]], "Corrected", "after")
            body += "</div>" + (f'<p class="fix">Repair: {esc("; ".join(actions))}.</p>' if actions else "") + "</section>"
        if clean:
            body += '<h2>Charts that passed every check</h2><section class="pair">' + "".join(_card(c) for c in clean) + "</section>"

    rows = "".join(f"<tr><td>{a}</td><td>{m['runs']}</td><td>{m['tools']}</td><td>{m['llm']}</td><td>{m['errors']}</td>"
                   f"<td>{m['ms']:,.0f}</td></tr>" for a, m in metrics["by_agent"].items() if m["runs"])
    body += (f'<h2>How the agents worked</h2><div class="scroll"><table class="trace"><tr><th>Agent</th><th>Runs</th><th>Tool calls</th>'
             f'<th>LLM calls</th><th>Errors</th><th>Time (ms)</th></tr>{rows}</table></div>'
             f'<p class="note">Mode: {esc(mode)}. Tokens: {metrics["tokens_in"] + metrics["tokens_out"]:,}. '
             f'Estimated cost: ${metrics["estimated_cost_usd"]:.4f}. Retries: {metrics["retries"]}. '
             f'Guardrail events: {metrics["guardrail_events"]}.</p>')
    name = esc((state.get("dashboard") or {}).get("name", "Dashboard")) if isinstance(state.get("dashboard"), dict) else "Dashboard"
    return _PAGE.replace("{{title}}", name).replace("{{tone}}", tone).replace("{{en}}", en).replace(
        "{{ar}}", ar).replace("{{run}}", esc(state["run_id"])).replace("{{body}}", body)


_PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Basira audit: {{title}}</title><style>
:root{--page:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--good:#006c10;--warn:#8a5a00;--bad:#b3261e;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;
--good:#53c556;--warn:#fbb315;--bad:#ff8a80;--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef;--s8:#eb6263}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 system-ui,"Segoe UI",Tahoma,sans-serif}
main{max-width:1040px;margin:auto;padding:40px 20px 64px}header{border-bottom:2px solid var(--ink);padding-bottom:20px}
h1{font-size:30px;line-height:1.2;margin:4px 0 14px;text-wrap:balance}h2{font-size:20px;margin:48px 0 14px}h3{font-size:16px;margin:0;line-height:1.35}
h4{font-size:15px;margin:0}h4 span{font-weight:400;color:var(--ink2);margin-left:10px;display:inline-block}
.brand,.unit,.note,.fix{color:var(--ink2);font-size:14px;margin:0}.note{margin-top:10px}.fix{margin-top:12px}
.verdict{display:inline-flex;flex-wrap:wrap;gap:4px 14px;font-weight:650;border:1.5px solid;border-radius:6px;padding:5px 12px}
.good{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
.score{display:flex;flex-wrap:wrap;gap:20px 56px;margin:28px 0 20px}.score span{display:block;font-size:14px;color:var(--ink2)}
.score strong{font-size:44px;line-height:1.1;font-weight:650}.summary p{max-width:70ch;margin:0 0 10px}.summary p[dir=rtl]{margin-inline:0 auto}
.case{border-top:1px solid var(--axis);margin-top:36px;padding-top:22px}.case ul{list-style:none;margin:0 0 16px;padding:0;display:grid;gap:12px}
.case li{display:flex;gap:12px;align-items:baseline}.case li p{margin:2px 0 0;max-width:80ch}
.sev{font-size:13px;min-width:58px}.sev.critical{color:var(--bad)}.sev.major{color:var(--warn)}.sev.minor{color:var(--ink2)}
.pair{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,340px),1fr));gap:16px}
figure{margin:0;background:var(--surface);border:1px solid var(--grid);border-radius:8px;padding:16px;min-width:0}
.tag{display:block;font-size:13px;font-weight:600;margin-bottom:6px}.before .tag{color:var(--bad)}.after .tag{color:var(--good)}
.kpi{font-size:40px;font-weight:650;margin:28px 0}svg{width:100%;height:auto;display:block;margin-top:8px;font-size:12px}
svg text{fill:var(--ink)}svg .tick{fill:var(--ink2);font-size:11px}.num,td{font-variant-numeric:tabular-nums}
.grid{stroke:var(--grid)}.axis{stroke:var(--axis)}.line{fill:none;stroke:var(--s1);stroke-width:2;stroke-linejoin:round}
.dot{fill:var(--s1);stroke:var(--surface);stroke-width:2}.hit{fill:transparent}.slice{stroke:var(--surface);stroke-width:2}
.s1{fill:var(--s1);background:var(--s1)}.s2{fill:var(--s2);background:var(--s2)}.s3{fill:var(--s3);background:var(--s3)}.s4{fill:var(--s4);background:var(--s4)}
.s5{fill:var(--s5);background:var(--s5)}.s6{fill:var(--s6);background:var(--s6)}.s7{fill:var(--s7);background:var(--s7)}.s8{fill:var(--s8);background:var(--s8)}
.legend{display:flex;gap:16px;font-size:13px;margin:10px 0 0}.legend i{display:inline-block;width:11px;height:11px;border-radius:2px;margin-inline-end:6px}
details{margin-top:10px;font-size:14px}summary{cursor:pointer;color:var(--ink2)}table{border-collapse:collapse;width:100%}
td,th{text-align:start;padding:6px 8px;border-bottom:1px solid var(--grid)}td:not(:first-child),th:not(:first-child){text-align:end}
.trace{background:var(--surface)}.scroll{overflow-x:auto}
</style></head><body><main><header><p class="brand">Basira · بصيرة · run {{run}}</p><h1>{{title}}</h1>
<div class="verdict {{tone}}"><span>{{en}}</span><span dir="rtl" lang="ar">{{ar}}</span></div></header>{{body}}</main></body></html>
"""
