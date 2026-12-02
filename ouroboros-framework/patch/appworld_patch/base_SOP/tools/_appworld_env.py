"""HTTP client for one AppWorld environment server. Shared by tool and verifier.

WHY A SHARED HELPER AND NOT TWO CLIENTS
---------------------------------------
The seed tool and the verifier must agree on three things or the score is
meaningless: which server holds this task's world, the order of
``save`` -> ``evaluate`` -> ``close``, and what an HTTP failure means. Two
implementations of that would drift, and the drift would show up as a task the
agent solved being scored zero.

So the protocol lives here once. The tool executes, the verifier grades, and
neither reimplements the other's half.

WHY `save` BEFORE `evaluate`
----------------------------
Read off the upstream source (``appworld/environment.py``): ``close()`` does NOT
save — it clears caches, stops the time freezer and closes the API collection.
``save()`` is a separate call that writes the app databases to
``experiments/outputs/<experiment>/tasks/<id>/dbs``. Evaluation compares the
task's start state against that written state, so an unsaved world grades as
"nothing happened" no matter what the agent did.

The one saving grace, verified against a live server: once ``save`` has run,
``POST /evaluate`` with an explicit ``experiment_name`` grades from disk and no
longer needs the world to be open. That is what makes the verifier robust to a
world that was already closed or whose server was restarted.

ERRORS ARE RETURNED, NEVER RAISED
---------------------------------
A tool that raises turns a recoverable environment hiccup into a dead task, and
the agent sees a stack trace it cannot act on. Every function here returns a
result object carrying a human-readable message, and the callers decide whether
that is the agent's problem (a syntax error in its code) or the harness's (no
server).
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Optional

#: The experiment name every world for one run is created under. AppWorld writes
#: outputs to experiments/outputs/<experiment_name>/tasks/<task_id>/, and the
#: run_id keeps two runs of the same task from overwriting each other — the same
#: reason the env lease is keyed on (item_id, run_id).
EXPERIMENT_PREFIX = "ouroboros"

#: Per-request ceiling. AppWorld's own shell already bounds a single execute
#: (timeout_seconds default, plus a 2000-request cap that catches infinite
#: loops), so this only guards against a server that stopped answering at all.
DEFAULT_TIMEOUT = 300.0

#: /initialize loads 9 apps and the task's databases. Measured 4-5s on a warm
#: server, but a cold first call on this box took longer, so the ceiling is
#: generous — paying it once per task is cheaper than a spurious failure.
INIT_TIMEOUT = 600.0


def experiment_name(run_id: str) -> str:
    """The experiment name for one run. Stable across a run's tool calls."""
    run = str(run_id or "").strip()
    return f"{EXPERIMENT_PREFIX}_{run}" if run else EXPERIMENT_PREFIX


@dataclass
class Reply:
    """One HTTP call's outcome. ``ok`` False means the CALL failed, not the code."""

    ok: bool
    output: Any = None
    error: str = ""
    status: int = 0

    @property
    def text(self) -> str:
        """The output rendered as text, whatever shape the server returned."""
        if isinstance(self.output, str):
            return self.output
        if self.output is None:
            return ""
        try:
            return json.dumps(self.output, indent=1, default=str)
        except (TypeError, ValueError):
            return str(self.output)


def _post(url: str, route: str, payload: dict[str, Any], timeout: float) -> Reply:
    """POST JSON to one environment-server route. Never raises.

    The server's error DETAIL is preserved: a 400 from ``maybe_raise_exception``
    says which task the server actually holds, which is exactly what a caller
    needs to diagnose a lease that drifted from reality.
    """
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(  # noqa: S310 - fixed http scheme, local pool
        f"{url.rstrip('/')}/{route.lstrip('/')}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8", errors="replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = json.loads(exc.read().decode("utf-8", errors="replace")).get(
                "detail", ""
            )
        except Exception:  # noqa: BLE001 - the body may not be JSON
            pass
        return Reply(
            ok=False, status=exc.code,
            error=f"HTTP {exc.code} from /{route}" + (f": {detail}" if detail else ""),
        )
    except urllib.error.URLError as exc:
        return Reply(ok=False, error=f"cannot reach {url}/{route}: {exc.reason}")
    except (TimeoutError, OSError) as exc:
        return Reply(ok=False, error=f"{type(exc).__name__} calling /{route}: {exc}")

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return Reply(ok=False, status=status, error=f"non-JSON reply from /{route}")
    return Reply(ok=True, output=(data or {}).get("output"), status=status)


def initialize(url: str, task_id: str, run_id: str) -> Reply:
    """Point a server at one task's world, resetting whatever it held.

    ``raise_on_failure`` is False on purpose. With it on, an API returning 4xx
    (the agent passed a bad id) aborts the whole execute with a traceback; off,
    the failure comes back as a normal response the agent can read and correct.
    Upstream's own baselines run it off for the same reason.

    ``load_ground_truth`` is left at its default because the SERVER needs the
    task's evaluation module to score it later; it is never sent to the client.
    ``ground_truth_mode`` stays "minimal" — the mode upstream reserves "full" for
    validating its own reference solutions.
    """
    return _post(
        url, "initialize",
        {
            "task_id": str(task_id),
            "experiment_name": experiment_name(run_id),
            "raise_on_failure": False,
        },
        INIT_TIMEOUT,
    )


def execute(url: str, task_id: str, code: str, timeout: float = DEFAULT_TIMEOUT) -> Reply:
    """Run one block of Python in this task's live shell."""
    return _post(url, "execute", {"task_id": str(task_id), "code": str(code)}, timeout)


def task_completed(url: str, task_id: str) -> Reply:
    """Whether the agent has called ``complete_task`` from inside the shell."""
    return _post(url, "task_completed", {"task_id": str(task_id)}, 60.0)


def save(url: str, task_id: str) -> Reply:
    """Persist the world's databases and logs. REQUIRED before evaluating."""
    return _post(url, "save", {"task_id": str(task_id)}, DEFAULT_TIMEOUT)


def evaluate(
    url: str,
    task_id: str,
    run_id: str,
    *,
    from_disk: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
) -> Reply:
    """Grade one task with AppWorld's own database-state unit tests.

    ``from_disk`` sends the experiment name, which makes the server grade the
    SAVED state via ``evaluate_task`` instead of requiring its in-memory world to
    still be the right one. That is the robust path and the default: it survives a
    world that was already closed, and it is what the offline scorer replays.
    """
    payload: dict[str, Any] = {"task_id": str(task_id), "suppress_errors": True}
    if from_disk:
        payload["experiment_name"] = experiment_name(run_id)
    return _post(url, "evaluate", payload, timeout)


def close(url: str, task_id: str) -> Reply:
    """Release the server's world. Does NOT save — call :func:`save` first."""
    return _post(url, "close", {"task_id": str(task_id)}, DEFAULT_TIMEOUT)


def summarize_evaluation(output: Any) -> Optional[dict[str, Any]]:
    """Reduce an /evaluate reply to counts, DROPPING every test body.

    This is the answer-key boundary and it is enforced here rather than at each
    call site. Verified against a live server, ``/evaluate`` returns::

        {"success": bool, "difficulty": int, "num_tests": int,
         "passes": [{"requirement", "trace", "label"}, ...],
         "failures": [...]}

    ``requirement`` is a natural-language statement of what the task had to
    achieve and ``trace`` is the failing assertion — together they are a
    step-by-step description of the expected end state. Neither may reach the
    agent or the Judge, so only the four scalars below survive, and even the
    failed check LABELS are returned separately for the core to strip unless the
    dataset opted in.
    """
    if not isinstance(output, dict):
        return None
    try:
        total = int(output.get("num_tests", 0) or 0)
    except (TypeError, ValueError):
        return None
    passes = output.get("passes")
    failures = output.get("failures")
    passed = len(passes) if isinstance(passes, list) else None
    if passed is None and isinstance(failures, list):
        passed = max(0, total - len(failures))
    labels: list[str] = []
    if isinstance(failures, list):
        for item in failures:
            if isinstance(item, dict):
                label = str(item.get("label", "") or "").strip()
                if label:
                    labels.append(label)
    return {
        "success": bool(output.get("success", False)),
        "num_tests": total,
        "num_passed": passed,
        "difficulty": output.get("difficulty"),
        "failed_labels": tuple(labels),
    }
