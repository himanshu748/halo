"""Deterministic SQLite execution verifier and SQL extractor for ft-nemotron."""

from __future__ import annotations

import math
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ExecResult:
    ok: bool
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    error: str | None = None


def extract_sql(text: str) -> str:
    """Extract a single SQLite SELECT/WITH query from model output (stripping <think> blocks)."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text).strip()
    # Handle unclosed <think> if model truncated mid-thought
    if "<think>" in cleaned and "</think>" not in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()

    fences = _CODE_FENCE_RE.findall(cleaned)
    if fences:
        candidate = fences[-1].strip()
    else:
        # Look for WITH or SELECT statement
        m = re.search(r"\b(WITH|SELECT)\b.*", cleaned, flags=re.DOTALL | re.IGNORECASE)
        candidate = m.group(0).strip() if m else cleaned

    # Keep only the first statement if multiple semicolons exist
    candidate = candidate.strip()
    if ";" in candidate:
        parts = [p.strip() for p in candidate.split(";") if p.strip()]
        if parts:
            candidate = parts[0] + ";"
    return candidate


def execute_readonly_sql(
    schema_sql: str,
    seed_sql: str,
    query_sql: str,
    timeout_s: float = 2.0,
) -> ExecResult:
    """Execute a SQL query on a fresh in-memory SQLite DB with a strict timeout."""
    if not query_sql or not query_sql.strip():
        return ExecResult(ok=False, columns=(), rows=(), error="empty_sql")

    # Guard against non-SELECT statements
    head = re.sub(r"^\s*(--[^\n]*\n|/\*.*?\*/)*\s*", "", query_sql, flags=re.DOTALL).upper()
    if not (head.startswith("SELECT") or head.startswith("WITH")):
        return ExecResult(ok=False, columns=(), rows=(), error="non_select_statement")

    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_sql)
        conn.executescript(seed_sql)

        deadline = time.monotonic() + timeout_s

        def _progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress_handler, 10000)
        cur = conn.execute(query_sql)
        cols = tuple((d[0] or "").strip().lower() for d in (cur.description or []))
        rows = tuple(tuple(r) for r in cur.fetchall())
        return ExecResult(ok=True, columns=cols, rows=rows)
    except Exception as exc:
        return ExecResult(ok=False, columns=(), rows=(), error=f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()


def _cell_equal(a: Any, b: Any, float_tol: float = 1e-2) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(float(a) - float(b)) <= float_tol
    return str(a).strip() == str(b).strip()


def compare_results(pred: ExecResult, ref: ExecResult, float_tol: float = 1e-2) -> dict[str, Any]:
    """Compare predicted execution output against reference execution output."""
    if not pred.ok:
        return {
            "valid_sql": False,
            "schema_match": False,
            "exact_exec_match": False,
            "error": pred.error,
        }

    schema_match = pred.columns == ref.columns
    rows_match = len(pred.rows) == len(ref.rows) and all(
        len(pr) == len(rr) and all(_cell_equal(pa, ra, float_tol) for pa, ra in zip(pr, rr, strict=False))
        for pr, rr in zip(pred.rows, ref.rows, strict=False)
    )
    return {
        "valid_sql": True,
        "schema_match": schema_match,
        "exact_exec_match": schema_match and rows_match,
        "error": None if (schema_match and rows_match) else "result_mismatch",
    }
