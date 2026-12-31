"""The external tool: a locked-down, read-only DuckDB database that agents call to get evidence."""
from __future__ import annotations

import calendar
import time

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from . import config
from .schemas import Query


class ToolError(RuntimeError):
    pass


def guard_sql(sql: str) -> None:
    """Allow one SELECT over the table 'data' and nothing else."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s]
    except sqlglot.errors.SqlglotError as e:
        raise PermissionError(f"SQL could not be parsed: {e}") from None
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise PermissionError("only a single SELECT statement is allowed")
    ctes = {c.alias for c in statements[0].find_all(exp.CTE)}
    for table in statements[0].find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier) or table.name not in ctes | {"data"} or table.db:
            raise PermissionError(f"table '{table.sql()}' is not allowed")


class DataTool:
    def __init__(self, df: pd.DataFrame, tracer):
        self.tracer = tracer
        self.fail_next = 0            # fault injection, used by the tests
        self.profile = self._profile(df)
        self._con = duckdb.connect(":memory:")
        self._con.register("incoming", df)
        self._con.execute("CREATE TABLE data AS SELECT * FROM incoming")
        self._con.unregister("incoming")
        self._con.execute("SET enable_external_access=false")   # no files, no network
        self._con.execute("SET lock_configuration=true")

    @staticmethod
    def _profile(df: pd.DataFrame) -> dict:
        """A small semantic layer inferred from the data, so any CSV works."""
        dates = [c for c in df if pd.api.types.is_datetime64_any_dtype(df[c])]
        numeric = [c for c in df if pd.api.types.is_numeric_dtype(df[c])]
        dims = [c for c in df if c not in dates + numeric and 2 <= df[c].nunique() <= 50]
        binary = [c for c in numeric if set(df[c].dropna().unique()) <= {0, 1}]
        date = dates[0] if dates else None
        return {"rows": len(df), "date": date, "measures": numeric, "dimensions": dims, "binary": binary,
                "date_min": str(df[date].min().date()) if date else None,
                "date_max": str(df[date].max().date()) if date else None}

    # ---- low-level call: guard, retry, log -----------------------------------
    def run(self, sql: str, params: list | None = None, agent: str = "tool") -> pd.DataFrame:
        guard_sql(sql)
        for attempt in range(1, config.TOOL_ATTEMPTS + 1):
            start = time.perf_counter()
            try:
                if self.fail_next > 0:
                    self.fail_next -= 1
                    raise duckdb.IOException("simulated outage")
                out = self._con.cursor().execute(sql, params or []).df()
                self.tracer.log("tool", agent, "duckdb.query", sql=sql, rows=len(out),
                                ms=round((time.perf_counter() - start) * 1000, 2))
                return out
            except duckdb.Error as e:
                transient = isinstance(e, (duckdb.IOException, duckdb.OperationalError))
                if not transient or attempt == config.TOOL_ATTEMPTS:
                    raise ToolError(f"query failed after {attempt} attempt(s): {e}") from e
                self.tracer.log("retry", agent, f"SQL attempt {attempt} failed, retrying")
                time.sleep(0.05 * 2 ** attempt)

    # ---- declarative query -> parameterised SQL --------------------------------
    def check_columns(self, q: Query) -> None:
        p = self.profile
        if q.measure and q.measure not in p["measures"]:
            raise ValueError(f"'{q.measure}' is not a numeric column")
        for col in (q.by, q.split_by):
            if col == "month" and not p["date"]:
                raise ValueError("the data has no date column")
            if col and col != "month" and col not in p["dimensions"]:
                raise ValueError(f"'{col}' is not an available dimension")
        for f in q.where:
            if f.column not in [*p["measures"], *p["dimensions"], p["date"]]:
                raise ValueError(f"filter column '{f.column}' is not available")
            if f.column == p["date"]:
                pd.Timestamp(f.value)

    def compile(self, q: Query) -> tuple[str, list]:
        self.check_columns(q)        # identifiers come from an allowlist; values are bound
        col = lambda c: f"strftime(\"{self.profile['date']}\", '%Y-%m')" if c == "month" else f'"{c}"'
        value = {"count": "COUNT(*)", "share": f'100.0 * SUM("{q.measure}") / SUM(SUM("{q.measure}")) OVER ()'}.get(
            q.agg, f'{q.agg.upper()}("{q.measure}")')
        label = f"CAST({col(q.by)} AS VARCHAR)" if q.by else "'value'"
        if q.split_by:
            label += f" || ' | ' || CAST({col(q.split_by)} AS VARCHAR)"
        sql = f"SELECT {label} AS label, CAST({value} AS DOUBLE) AS value, COUNT(*) AS n FROM data"
        params = []
        if q.where:
            cast = lambda c: "CAST(? AS TIMESTAMP)" if c == self.profile["date"] else "?"
            sql += " WHERE " + " AND ".join(f'"{f.column}" {f.op} {cast(f.column)}' for f in q.where)
            params = [f.value for f in q.where]
        if q.by:
            sql += " GROUP BY 1"
            if q.min_n:
                sql += f" HAVING COUNT(*) >= {int(q.min_n)}"
            sql += " ORDER BY 1"
        return sql, params

    def query(self, q: Query, agent: str = "tool") -> pd.DataFrame:
        out = self.run(*self.compile(q), agent=agent)
        out = out.dropna(subset=["value"])
        if out.empty:
            raise ToolError("the query returned no data")
        return out

    def last_month_is_partial(self, month: str) -> bool:
        last = pd.Timestamp(self.profile["date_max"])
        return month == last.strftime("%Y-%m") and last.day < calendar.monthrange(last.year, last.month)[1] - 1
