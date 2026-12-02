"""Seed tool: run_sql — execute the agent's SQL against the task's real table.

Gives LifelongAgentBench db_bench online environment feedback. Without it the
agent writes SQL once and never runs it, so a wrong query looks identical to a
right one and there is nothing to correct against. This tool closes that
loop: it rebuilds the SAME per-case table the offline verifier uses (from the
structured ``table_info`` in ``Task.context``) in an in-memory SQLite database,
runs the agent's SQL, and returns the result rows OR the exact error message.
The agent sees that observation next turn and can self-correct before emitting
its FINAL ```sql fence.

Task-agnostic seam it rides on: the Executor injects ``Task.context`` into any
synthesized tool whose ``run()`` declares a ``task_context`` parameter (opt-in;
see Executor.set_task_context / _exec_synthesized). This tool opts in.

Scope / faithfulness notes:
- SELECT: executed in SQLite; result rows returned as a Python list-repr, the
  same shape the upstream MySQL container returns and the offline direct-type
  verifier compares against.
- INSERT/UPDATE/DELETE: executed in SQLite too, reporting affected row count and
  a post-mutation snapshot of the table. This is FEEDBACK only — the md5-graded
  mutation tasks are still scored offline against a real MariaDB replay, NOT
  here. SQLite ≈ MySQL for the vast majority of these statements; where dialects
  differ the agent still gets a real, actionable error to react to.
- This tool never sees / never returns the answer key (answer_info / md5). It
  only rebuilds the input table, so it cannot leak the grade.

Degrades gracefully: a missing/malformed table_info or an unrunnable statement
returns an explanatory error string (never raises), so the Judge attributes the
gap and the loop records the lesson.
"""

from __future__ import annotations

import sqlite3

__TOOL_META__ = {
    "name": "run_sql",
    "description": (
        "Execute a SQL statement against THIS task's actual table and return the "
        "result rows (for SELECT) or the affected-row count plus a table snapshot "
        "(for INSERT/UPDATE/DELETE), or the exact database error if it fails. Use "
        "this to TEST and DEBUG your SQL before committing to a final answer: run "
        "it, read the rows or the error, fix the query, and repeat. Only after the "
        "result looks correct should you emit your FINAL SQL in a ```sql fence."
    ),
    "source": "user",
    "provenance": "base",
    "native": False,
    "input_schema": {
        "sql": "str - the SQL statement to execute against this task's table",
    },
    "dependencies": [],
    "tags": ["base", "lifelong", "db_bench", "sql", "execute"],
}

# Cap the inline result echo so a huge SELECT cannot blow the tool-message
# budget (configs/default.yaml worker.executor.tool_message_chars, default
# 6000). We stay well under it and say how many rows were hidden. This is a
# display cap only — the query still ran in full.
_MAX_ROWS_ECHO = 50
_MAX_OUTPUT_CHARS = 4000


def _build_sqlite(table_info: dict) -> sqlite3.Connection:
    """Create an in-memory SQLite table from table_info and seed its rows.

    table_info shape (from the parquet row, parsed upstream):
      {"name": str, "column_info_list": [{"name","type"}, ...], "row_list": [[...], ...]}
    Mirrors the offline verifier's _build_sqlite so the agent tests against the
    same table the grader will use.
    """
    name = table_info["name"]
    cols = table_info["column_info_list"]
    conn = sqlite3.connect(":memory:")
    col_defs = ", ".join(f'"{c["name"]}" {c.get("type", "")}'.strip() for c in cols)
    conn.execute(f'CREATE TABLE "{name}" ({col_defs})')
    ph = ", ".join("?" for _ in cols)
    for row in table_info.get("row_list", []) or []:
        conn.execute(f'INSERT INTO "{name}" VALUES ({ph})', list(row))
    conn.commit()
    return conn


def _clip(text: str) -> str:
    """Keep the returned observation under the tool-message budget."""
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return text[:_MAX_OUTPUT_CHARS] + f"\n... [output truncated at {_MAX_OUTPUT_CHARS} chars]"


def _snapshot(conn: sqlite3.Connection, table_name: str) -> str:
    """Return a small snapshot of the table after a mutation, for feedback."""
    try:
        cur = conn.execute(f'SELECT * FROM "{table_name}"')
        rows = cur.fetchall()
    except Exception as e:  # noqa: BLE001
        return f"(could not read table snapshot: {e})"
    shown = [tuple(r) for r in rows[:_MAX_ROWS_ECHO]]
    more = "" if len(rows) <= _MAX_ROWS_ECHO else f"\n... ({len(rows) - _MAX_ROWS_ECHO} more rows)"
    return f"Table `{table_name}` now has {len(rows)} row(s):\n{shown}{more}"


def run(sql: str = "", task_context=None) -> str:
    stmt = (sql or "").strip()
    if not stmt:
        return "Error: 'sql' is required — pass the SQL statement to execute."

    ctx = task_context or {}
    table_info = ctx.get("table_info")
    if not isinstance(table_info, dict) or not table_info.get("column_info_list"):
        return (
            "Error: no table_info available for this task, so the table cannot be "
            "rebuilt to run your SQL (env_missing). This tool needs the "
            "loader to attach `table_info` to Task.context and the "
            "Executor must inject it (task_context) into this tool."
        )

    table_name = table_info.get("name", "")
    # Keep only the first statement — agents sometimes append commentary or a
    # trailing statement; the graded artifact is a single statement.
    first_stmt = stmt.rstrip(";").split(";")[0].strip()
    if not first_stmt:
        return "Error: no executable SQL statement found in the input."

    try:
        conn = _build_sqlite(table_info)
    except Exception as e:  # noqa: BLE001
        return f"Error: could not build the task table from table_info: {e} (env_missing)."

    verb = first_stmt.split(None, 1)[0].lower() if first_stmt else ""
    try:
        cur = conn.execute(first_stmt)
        if verb == "select":
            rows = [tuple(r) for r in cur.fetchall()]
            shown = rows[:_MAX_ROWS_ECHO]
            more = "" if len(rows) <= _MAX_ROWS_ECHO else (
                f"\n... ({len(rows) - _MAX_ROWS_ECHO} more rows hidden)"
            )
            body = (
                f"SELECT executed successfully. {len(rows)} row(s) returned.\n"
                f"Result rows:\n{shown}{more}\n\n"
                "If these rows answer the task, put this exact SELECT in your "
                "final ```sql fence."
            )
        else:
            conn.commit()
            affected = cur.rowcount if cur.rowcount is not None else 0
            body = (
                f"{verb.upper()} executed successfully. {affected} row(s) affected.\n"
                f"{_snapshot(conn, table_name)}\n\n"
                "Note: mutation tasks are graded on the final table state. If this "
                "matches the intended result, put this statement in your final "
                "```sql fence."
            )
        conn.close()
        return _clip(body)
    except Exception as e:  # noqa: BLE001 - surface the DB error verbatim for the agent
        conn.close()
        return _clip(
            f"SQL error: {e}\n\nYour statement was:\n{first_stmt}\n\n"
            "Fix the SQL based on this error and try run_sql again."
        )
