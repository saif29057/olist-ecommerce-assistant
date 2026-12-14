"""Read-only SQL execution and schema explanation over the Olist SQLite DB.

Safety is enforced in depth:
1. the connection is opened with ``mode=ro`` (SQLite refuses any write);
2. a SQLite *authorizer* only allows READ / SELECT / FUNCTION actions;
3. a lexical check accepts a single SELECT/WITH statement only;
4. a progress handler aborts queries exceeding ``SQL_TIMEOUT_S``;
5. results are capped at ``SQL_ROW_LIMIT`` rows.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from olist_assistant.config import settings
from olist_assistant.db.schema import RELATIONSHIPS, SQL_TIPS, TABLES

_ALLOWED_ACTIONS = {sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION}
# SQLITE_RECURSIVE (33) is needed for recursive CTEs; not exposed by all Python builds.
_ALLOWED_ACTIONS.add(getattr(sqlite3, "SQLITE_RECURSIVE", 33))
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|truncate)\b",
    re.IGNORECASE,
)


class SQLSafetyError(ValueError):
    """Raised when a query is not a single read-only SELECT."""


@dataclass
class SQLResult:
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    elapsed_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_markdown(self, max_rows: int = 20) -> str:
        if self.error:
            return f"SQL error: {self.error}"
        if not self.rows:
            return "(no rows)"
        head = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = [
            "| " + " | ".join(_fmt(v) for v in row) + " |" for row in self.rows[:max_rows]
        ]
        more = len(self.rows) - max_rows
        tail = [f"... {more} more rows"] if more > 0 else []
        if self.truncated:
            tail.append(f"(result truncated to {len(self.rows)} rows)")
        return "\n".join([head, sep, *body, *tail])

    def to_dict(self) -> dict[str, Any]:
        return {
            "sql": self.sql,
            "columns": self.columns,
            "rows": [list(r) for r in self.rows],
            "truncated": self.truncated,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 1),
        }


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}"
    return "NULL" if v is None else str(v)


def strip_sql(sql: str) -> str:
    """Remove markdown fences, comments and trailing semicolons."""
    sql = sql.strip()
    sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", sql, flags=re.IGNORECASE).strip()
    sql = re.sub(r"--[^\n]*", "", sql)
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    return sql.strip().rstrip(";").strip()


def validate_sql(sql: str) -> str:
    clean = strip_sql(sql)
    if not clean:
        raise SQLSafetyError("Empty query.")
    if ";" in clean:
        raise SQLSafetyError("Only a single statement is allowed.")
    if not re.match(r"^(select|with)\b", clean, re.IGNORECASE):
        raise SQLSafetyError("Only SELECT (or WITH ... SELECT) queries are allowed.")
    # Ignore string literals when looking for forbidden keywords.
    no_strings = re.sub(r"'(?:[^']|'')*'", "''", clean)
    m = _FORBIDDEN.search(no_strings)
    if m:
        raise SQLSafetyError(f"Forbidden keyword: {m.group(0).upper()}")
    return clean


def _authorizer(action, *_):
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


def connect_readonly(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or settings.db_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Database not found at {path}. Run `python scripts/download_data.py` "
            "then `python -m olist_assistant.db.loader`."
        )
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
    con.set_authorizer(_authorizer)
    return con


def run_sql(
    sql: str,
    db_path: Path | None = None,
    row_limit: int | None = None,
    timeout_s: float | None = None,
) -> SQLResult:
    """Execute a read-only query and return a :class:`SQLResult` (never raises)."""
    row_limit = row_limit or settings.sql_row_limit
    timeout_s = timeout_s or settings.sql_timeout_s
    try:
        clean = validate_sql(sql)
    except SQLSafetyError as exc:
        return SQLResult(sql=sql, error=str(exc))

    start = time.perf_counter()
    con = None
    try:
        con = connect_readonly(db_path)
        deadline = start + timeout_s
        con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
        cur = con.execute(clean)
        rows = cur.fetchmany(row_limit + 1)
        cols = [d[0] for d in cur.description or []]
        truncated = len(rows) > row_limit
        return SQLResult(
            sql=clean,
            columns=cols,
            rows=[tuple(r) for r in rows[:row_limit]],
            truncated=truncated,
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    except sqlite3.OperationalError as exc:
        msg = "Query timed out." if "interrupted" in str(exc) else str(exc)
        return SQLResult(sql=clean, error=msg, elapsed_ms=(time.perf_counter() - start) * 1000)
    except (sqlite3.DatabaseError, FileNotFoundError) as exc:
        return SQLResult(sql=clean, error=str(exc), elapsed_ms=(time.perf_counter() - start) * 1000)
    finally:
        if con is not None:
            con.close()


def explain_schema(table: str | None = None, with_samples: bool = False, db_path: Path | None = None) -> str:
    """Return a Markdown description of the schema (or of one table)."""
    if table:
        if table not in TABLES:
            return f"Unknown table '{table}'. Available: {', '.join(TABLES)}"
        names = [table]
    else:
        names = list(TABLES)
    parts: list[str] = []
    for name in names:
        meta = TABLES[name]
        parts.append(f"### {name}\n{meta['description']}")
        parts.extend(f"- `{c}`: {d}" for c, d in meta["columns"].items())
        if with_samples:
            res = run_sql(f'SELECT * FROM "{name}" LIMIT 3', db_path=db_path)
            if res.ok:
                parts.append("Sample rows:\n" + res.to_markdown())
        parts.append("")
    if not table:
        parts.append("### Relationships")
        parts.extend(f"- {r}" for r in RELATIONSHIPS)
        parts.append("\n### SQLite tips")
        parts.extend(f"- {t}" for t in SQL_TIPS)
    return "\n".join(parts).strip()
