# Basira · بصيرة

**A multi-agent system that audits dashboards, repairs misleading charts, and audits its own repairs.**

Final project for *Advanced Agentic AI Systems Engineering*, SDAIA Academy.

![Report: a chart as submitted and after correction](docs/report.png)

<div dir="rtl">

**ملخص بالعربية:** كثير من لوحات البيانات تبدو صحيحة لكنها تضلل القارئ: محور مقصوص، أو فترة منتقاة، أو متوسط لا يمثل أحدًا. «بصيرة» فريق من تسعة وكلاء يقارن اللوحة ببياناتها الأصلية، ويكشف المشكلات بالدليل، ويعيد بناء الرسوم، ثم يدقق إصلاحه من جديد، ولا ينشر شيئًا إلا بموافقة إنسان.

</div>

## Project Overview

**The problem.** Decisions are made from dashboards, but few people check them against the raw data. A chart can use correct numbers and still mislead. In the included sample, delivery partner *Saqr* has the better on-time rate overall (84% against 77%), yet *Rimal* is better on short trips **and** on long ones. Saqr simply gets the easy trips.

**Why agents.** Reading a title such as "Revenue is growing strongly" needs language understanding. Testing it needs database queries. Deciding whether the test was enough needs judgement, and fixing one problem can expose another. That calls for planning, tools, criticism and loops, not one prompt.

**Target users.** Data analysts and BI developers before they publish, managers who receive dashboards, and data governance teams.

**What makes it different.** Most BI agents *create* charts. Basira questions charts that already exist.

| It detects | Example title | What the data says |
|---|---|---|
| Wrong numbers | Total revenue 4,281,023 | 3,627,986 |
| Cherry-picked period | Revenue is growing strongly | Down 47% from January to November |
| Cut axis | Riyadh has the highest revenue | True, but differences look 8.1x larger |
| Simpson's paradox | Saqr is the best delivery partner | Rimal wins in every distance group |
| Unrepresentative average | What a typical customer spends: 403 | The median is 238 |
| Tiny sample | Najran has the happiest customers | Based on 9 orders |
| Shares that do not add up | Revenue share by category | Slices total 112% |

It also catches unsupported titles, incomplete final months, hidden groups and overloaded pies.

## Architecture Diagram

```mermaid
flowchart LR
    UI[Gradio app / CLI / Notebook] --> E[Audit Engine<br/>LangGraph + checkpointer]
    E --> A[9 agents]
    A -- language tasks --> L[Groq LLM<br/>gpt-oss-120b]
    L -. no key or outage .-> Q[Rule-based fallback]
    A -- evidence --> T[Data tool<br/>SQL guard + retries]
    T --> D[(DuckDB<br/>in memory, no file access)]
    A --> K[Security<br/>RBAC, injection, PII, grounding]
    A --> O[Tracer<br/>JSONL + metrics]
    E --> R[HTML report]
```

**Main design rule: the LLM reads, the database counts.** Language models interpret titles, add checks, challenge findings and write text. They never calculate, and every number they write is compared with the evidence before it is shown.

## Workflow Diagram

```mermaid
flowchart TD
    U([User: dashboard + data]) --> G[Gatekeeper Agent<br/>RBAC, validation, injection, PII]
    G -- denied, invalid or attack --> X([Stop with a reason])
    G -- accepted --> P[Planner Agent<br/>reads claims, delegates checks]
    P --> M[Metrics Agent]
    P --> V[Visual Agent]
    P --> S[Statistics Agent]
    M --> C{Critic Agent}
    V --> C
    S --> C
    C -- missing or deeper check --> P
    C -- no problems --> R[Reporter Agent]
    C -- no problems, but incomplete --> H
    C -- problems found --> B[Builder Agent]
    B --> F{Verifier Agent<br/>full re-audit}
    F -- problems remain --> B
    F -- clean --> H{Human approval}
    H -- approve or reject --> R
    R --> O([Bilingual report + trace])
```

| Pattern | Where |
|---|---|
| Plan-and-Execute | The planner turns titles into testable claims and a list of checks; specialists execute it |
| Hierarchical delegation | The planner wakes only the specialists that have work, and they run in parallel |
| Reflection | The critic reviews the team's work and can send it back up to 2 times |
| Repair loop | The verifier audits the repaired dashboard from scratch, up to 3 rounds |
| Conditional routing | Four decision points: after the gatekeeper, planner, critic and verifier |
| Human in the loop | LangGraph `interrupt` pauses the run until a publisher decides |

The sample shows both loops. In offline mode, the critic does not accept "Saqr is the best" until a breakdown is tested; in the saved live run, the language model let the planner request that test from the start. In both modes, restoring the full period exposes an incomplete December, so the verifier sends the chart back for a second repair.

## Agents and Their Roles

| Agent | Responsibility | Uses the LLM for |
|---|---|---|
| **Gatekeeper** | Permission, input validation, injection detection, removal of personal data | A second opinion on injection |
| **Planner** (lead) | Turns titles into claims, chooses checks, delegates | Reading titles, suggesting extra checks |
| **Metrics** | Recomputes every number, tests the title | – |
| **Visual** | Axis and chart-type problems | – |
| **Statistics** | Period, sample size, skew, Simpson's paradox | – |
| **Critic** | Completeness and quality of the audit | Disputing weak findings |
| **Builder** | Rebuilds faulty charts from the data | Clearer titles |
| **Verifier** | Audits the repaired dashboard from scratch, with every check | – |
| **Reporter** | English and Arabic summary | Writing the summary |

**Why not one agent?** The agent that repairs must not be the one that approves the repair. Separate roles also run in parallel, fail separately, and can be timed and tested separately.

## Security and Guardrails

| Guardrail | What it does |
|---|---|
| Prompt-injection detection | Scans the request, the dashboard text **and the data cells**, in English and Arabic, including look-alike digits, spaced letters, zero-width characters and Base64 |
| RBAC and separation of duties | Three roles; only a publisher approves, and never their own request |
| Input validation | Strict schema, column allowlist, size limits |
| PII protection | Personal columns are removed before any agent or model sees the data; text and logs are masked |
| SQL guard | One `SELECT` on one table, bound values, no file or network access |
| Output grounding | An LLM sentence containing a number that is not in the evidence is discarded |
| Limited LLM authority | The model can add checks and raise disputes, but cannot delete a check or a finding |
| Fail safe | An incomplete audit is never certified; it goes to a human |

## Monitoring and Logging

Each run writes `runs/<run id>.jsonl` with one line per agent step, SQL query, LLM call, retry, guardrail event, error and human decision, including times and token counts. The report ends with a per-agent table and an estimated cost.

## Testing and Results

```bash
python -m pytest                              # 61 tests
python -m evaluation.benchmark --rounds 40    # accuracy
```

The tests cover normal scenarios, invalid inputs, tool and model failures, and attacks. The benchmark builds 40 random dashboards (320 charts) with known planted problems:

| Measure | Result |
|---|---|
| Planted problems found (recall) | 165 of 165 |
| Precision | 99.4% (1 alarm outside the planted list) |
| Dashboards fully repaired | 40 of 40 |
| Median time per audit, offline mode | 0.59 s |
| One live run of the sample (saved in the notebook) | 6 LLM calls, 6,402 tokens, 6.5 s of agent time, about $0.002 |
| Injection phrases stopped by rules alone | 16 of 20, with 0 false alarms on 20 ordinary titles |

**How to read these numbers.** The planted problems follow the same definitions as the checks, so this shows that the implementation works, not how it would score on dashboards from the wild. The single extra alarm was a real flaw the generator had not labelled: a title claiming growth over a flat line. The 4 missed injection phrases are listed in `evaluation/results.json`; the LLM check in live mode is there for that kind, and its accuracy has not been measured.

## Technologies and AI Tools Used

| Area | Tool |
|---|---|
| Orchestration | LangGraph (parallel `Send`, conditional edges, checkpointer, `interrupt`) |
| LLM | Groq, `openai/gpt-oss-120b`, through LangChain |
| External tool | DuckDB, with SQLGlot checking every query |
| Validation | Pydantic |
| Interface | Gradio, command line, Jupyter / Colab |
| Data | pandas, NumPy |
| Testing | pytest |
| Development assistant | Claude (Anthropic) helped design, write and test the code |

## Installation and Setup

Python 3.11 or newer.

```bash
git clone https://github.com/rama22hu/basira-dashboard-auditor.git
cd basira-dashboard-auditor
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Put a free key from [console.groq.com](https://console.groq.com) in `.env` for **live mode**. Without a key Basira runs in **offline mode**: the same graph, checks and repairs, with rules in place of the language model.

## How to Run the Project

| Way | Command |
|---|---|
| Web app | `python app.py`, then open http://127.0.0.1:7860 |
| Command line | `python main.py` |
| Notebook | `notebooks/Basira_Final_Project.ipynb` (in Colab, the first cell downloads the project) |
| Your own dashboard | `python main.py --dashboard my.json --data my.csv` |

A dashboard file lists its charts. Use `data/dashboard_misleading.json` as a template:

```json
{
  "name": "My dashboard",
  "charts": [{
    "id": "orders", "type": "bar", "title": "Orders by category", "metric_label": "Number of orders",
    "query": {"agg": "count", "by": "category"},
    "displayed": {"Home": 2127, "Fashion": 2412}
  }]
}
```

`type`: bar, line, pie, kpi. `agg`: sum, avg, median, count, share. `by`: a text column or `month`; the date column's name must contain "date". Optional: `y_min`, `where`, `split_by`, `note`.

## Project Structure

```text
basira-dashboard-auditor/
├── app.py                  web interface
├── main.py                 command line
├── basira/
│   ├── engine.py           LangGraph graph, decision points, human approval
│   ├── agents.py           the agents
│   ├── checks.py           audit rules and repairs
│   ├── tools.py            DuckDB tool and SQL guard
│   ├── security.py         RBAC, injection, PII, grounding
│   ├── llm.py              Groq client, retries, call budget, fallback
│   ├── monitoring.py       trace and metrics
│   ├── report.py           HTML report
│   ├── schemas.py          data contracts and shared state
│   ├── sample_data.py      synthetic data generator
│   └── config.py           every threshold in one place
├── data/                   sample orders and three dashboards
├── notebooks/              executed notebook
├── evaluation/             benchmark and its results
├── tests/                  61 tests
└── docs/                   diagrams and screenshots
```

## Limitations

- Dashboards are described in JSON; there is no direct Power BI or Tableau connection yet.
- Names and roles are typed in for the demo. Real use needs a login system.
- Paused runs are kept in memory and are lost if the program restarts.
- All data is synthetic. The people and companies do not exist.

## Future Improvements

1. Import dashboards directly from Power BI and Tableau.
2. Read a chart from a screenshot with a vision model.
3. Test whether small differences between groups are statistically meaningful.
4. Store paused runs in PostgreSQL and add single sign-on.
5. Deploy as a container and audit every dashboard automatically before publishing.
6. Evaluate on real published charts labelled by independent reviewers.

## SDAIA Academy

[github.com/SDAIAAcademy](https://github.com/SDAIAAcademy)
