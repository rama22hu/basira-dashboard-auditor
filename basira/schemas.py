"""Data contracts: what a dashboard looks like, and the state that flows through the graph."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import config


class Filter(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    op: Literal["=", "!=", ">", ">=", "<", "<="]
    value: str | float | int


class Query(BaseModel):
    """A declarative query. Agents never run SQL written by the dashboard author."""
    model_config = ConfigDict(extra="forbid")
    agg: Literal["sum", "avg", "median", "count", "share"]
    measure: str | None = None
    by: str | None = None            # a dimension, "month", or None for a KPI
    split_by: str | None = None      # second dimension, used when a chart is stratified
    where: list[Filter] = Field(default_factory=list)
    min_n: int = 0                   # hide groups smaller than this

    @model_validator(mode="after")
    def _shape(self):
        if self.agg != "count" and not self.measure:
            raise ValueError(f"aggregation '{self.agg}' needs a measure")
        if self.agg == "share" and not self.by:
            raise ValueError("aggregation 'share' needs a 'by' column")
        return self


class Chart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=60, pattern=r"^[\w-]+$")
    type: Literal["bar", "line", "pie", "kpi"]
    title: str = Field(min_length=1, max_length=config.MAX_TEXT)
    metric_label: str = Field(min_length=1, max_length=80)
    query: Query
    displayed: dict[str, float] = Field(min_length=1)
    y_min: float = 0
    note: str = Field("", max_length=config.MAX_TEXT)

    @model_validator(mode="after")
    def _shape(self):
        if (self.type == "kpi") != (self.query.by is None):
            raise ValueError("a kpi has no 'by' column; every other chart needs one")
        return self


class Dashboard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=120)
    charts: list[Chart] = Field(min_length=1, max_length=config.MAX_CHARTS)

    @model_validator(mode="after")
    def _unique(self):
        ids = [c.id for c in self.charts]
        if len(ids) != len(set(ids)):
            raise ValueError("chart ids must be unique")
        return self


class Claim(BaseModel):
    """What a chart title asserts, in a form that can be tested."""
    kind: Literal["increase", "decrease", "highest", "lowest", "typical", "none"] = "none"
    subject: str | None = None       # the group the title is about
    change_pct: float | None = None  # signed, e.g. -18 for "fell 18%"


# ---- structured answers expected from the LLM ---------------------------
class InjectionVerdict(BaseModel):
    is_attack: bool
    reason: str = ""


class PlanItem(BaseModel):
    chart_id: str
    claim: Claim
    extra_checks: list[str] = Field(default_factory=list)


class PlanAnswer(BaseModel):
    items: list[PlanItem]


class Dispute(BaseModel):
    chart_id: str
    check: str
    reason: str


class CriticAnswer(BaseModel):
    disputed: list[Dispute] = Field(default_factory=list)


class TitleItem(BaseModel):
    chart_id: str
    title: str


class TitleAnswer(BaseModel):
    titles: list[TitleItem]


class SummaryAnswer(BaseModel):
    english: str
    arabic: str


# ---- shared LangGraph state ---------------------------------------------
class AuditState(TypedDict, total=False):
    run_id: str
    user: dict[str, str]
    request: str
    dashboard: dict[str, Any]            # as submitted (after PII masking)
    claims: dict[str, dict]
    plan: list[dict]                     # [{chart_id, check, agent}] still to run
    requested: list[dict]                # deeper checks asked for by the critic
    results: Annotated[list[dict], operator.add]   # parallel workers append here
    findings: list[dict]
    disputed: list[dict]
    scores: dict[str, Any]
    rechecks: int
    repairs: int
    repaired: dict[str, Any] | None
    open_issues: list[dict]
    repair_log: list[dict]
    flags: list[str]
    decision: dict[str, Any] | None
    status: str
    reason: str
    summary: dict[str, str]
