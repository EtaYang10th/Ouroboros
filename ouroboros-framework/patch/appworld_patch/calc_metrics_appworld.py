"""Offline TGC / SGC for an AppWorld run. The authoritative number.

WHY OFFLINE SCORING EXISTS WHEN THE VERIFIER ALREADY SCORED
-----------------------------------------------------------
The in-loop verifier answers "how did THIS attempt do", one task at a time, so the
Judge has an anchor. It cannot produce the benchmark's second metric: Scenario
Goal Completion is defined over a GROUP of tasks (all variants of one scenario),
so it only exists once the whole run is done. This script is where the reportable
pair comes from.

It also re-grades from the saved databases rather than trusting the per-attempt
scores recorded in the trajectories. That is deliberate: a replan chain writes
several attempt files, and picking the right one per task is exactly the kind of
bookkeeping that silently reports the wrong number. The saved state under
``experiments/outputs/<experiment>/tasks/<id>/dbs`` is unambiguous — it is where
the run left the world.

THE METRIC DEFINITIONS ARE UPSTREAM'S, NOT REINVENTED
-----------------------------------------------------
Read off ``appworld/evaluator.py::Metric._compute_metrics``:

    TGC = 100 * mean(success over all tasks)
    SGC = 100 * mean(min(success) within each scenario)

A task's ``success`` is all-or-nothing (every one of its unit tests passed), and
the scenario of ``3d9a636_2`` is ``3d9a636``. Both are computed here the same way
so the number is comparable to the published leaderboard, and this module calls
upstream's ``evaluate_task`` rather than re-implementing the assertions.

Usage::

    python patch/appworld_patch/calc_metrics_appworld.py --run-id <id>
    python patch/appworld_patch/calc_metrics_appworld.py --experiment ouroboros_<id>
    python patch/appworld_patch/calc_metrics_appworld.py --traj results/appworld/trajectories
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

_HERE = Path(__file__).resolve().parent
_FRAMEWORK_ROOT = _HERE.parents[1]
# <repo>/ouroboros-framework -> <repo> (dataset/ lives at the repo root)
_REPO_ROOT = _FRAMEWORK_ROOT.parent
APPWORLD_ROOT = _REPO_ROOT / "dataset" / "appworld"

_RESULTS_DIR = _FRAMEWORK_ROOT / "results" / "appworld"
_DEFAULT_TRAJ = _RESULTS_DIR / "trajectories"


def _scenario_of(task_id: str) -> str:
    """Everything before the last underscore; the id itself when there is none."""
    head, sep, _tail = str(task_id).rpartition("_")
    return head if sep else str(task_id)


def _task_ids_from_trajectories(traj_dir: Path) -> list[str]:
    """Item ids this run actually attempted, read off the trajectory filenames.

    ``.attemptN.json`` files are collapsed into their base id: a replan chain is
    one task with one final world state, and the state is what gets graded.
    """
    if not traj_dir.is_dir():
        return []
    ids: set[str] = set()
    for path in traj_dir.glob("*.json"):
        stem = path.name[: -len(".json")]
        # "3d9a636_1.attempt2" -> "3d9a636_1"
        if ".attempt" in stem:
            stem = stem.split(".attempt", 1)[0]
        if stem:
            ids.add(stem)
    return sorted(ids)


def _task_ids_from_experiment(experiment: str) -> list[str]:
    """Item ids with a saved world under this experiment's output directory."""
    tasks_dir = APPWORLD_ROOT / "experiments" / "outputs" / experiment / "tasks"
    if not tasks_dir.is_dir():
        return []
    return sorted(p.name for p in tasks_dir.iterdir() if (p / "dbs").is_dir())


def _grade(experiment: str, task_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Re-run AppWorld's own evaluator over each task's saved state.

    Per task rather than via ``evaluate_tasks`` so one task that cannot be graded
    (never saved, corrupted state) is reported as such instead of aborting the
    whole report — the same missing-is-not-zero rule the in-loop verifier follows.
    Ungradeable tasks are EXCLUDED from the denominator below, not scored 0.
    """
    os.environ.setdefault("APPWORLD_ROOT", str(APPWORLD_ROOT))
    from appworld.apps.lib.models.db import CachedDBHandler  # noqa: PLC0415
    from appworld.evaluator import evaluate_task  # noqa: PLC0415 - needs the env var first

    results: dict[str, dict[str, Any]] = {}
    for task_id in task_ids:
        try:
            tracker = evaluate_task(
                task_id=task_id, experiment_name=experiment, suppress_errors=True
            )
            results[task_id] = {
                "success": bool(tracker.success),
                "num_tests": int(tracker.num_tests),
                "num_passed": int(tracker.pass_count),
                "difficulty": tracker.difficulty,
            }
        except Exception as exc:  # noqa: BLE001 - one bad task must not kill the report
            results[task_id] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            # Upstream's own evaluate_tasks resets this between tasks; skipping it
            # leaks database handles and eventually raises "cached DB handler is
            # not empty".
            try:
                CachedDBHandler.reset()
            except Exception:  # noqa: BLE001
                pass
    return results


def _metrics(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """TGC and SGC, computed exactly as upstream's Metric._compute_metrics does.

    Ungradeable tasks (an ``error`` key) are held OUT of both metrics and counted
    separately. Folding them in as failures would report a harness problem as an
    agent result, and the count is what tells a reader whether the number is
    trustworthy at all.
    """
    graded = {k: v for k, v in results.items() if "error" not in v}
    ungradeable = sorted(k for k, v in results.items() if "error" in v)

    by_scenario: dict[str, list[float]] = defaultdict(list)
    for task_id, row in graded.items():
        by_scenario[_scenario_of(task_id)].append(float(bool(row["success"])))

    flat = [s for scores in by_scenario.values() for s in scores]
    tgc = round(100 * (sum(flat) / len(flat)), 1) if flat else None
    # SGC: a scenario counts only if EVERY variant passed, hence min().
    sgc_scores = [min(scores) for scores in by_scenario.values()]
    sgc = round(100 * (sum(sgc_scores) / len(sgc_scores)), 1) if sgc_scores else None

    by_difficulty: dict[str, dict[str, Any]] = {}
    for level in (1, 2, 3):
        rows = {k: v for k, v in graded.items() if v.get("difficulty") == level}
        if not rows:
            continue
        sub: dict[str, list[float]] = defaultdict(list)
        for task_id, row in rows.items():
            sub[_scenario_of(task_id)].append(float(bool(row["success"])))
        sub_flat = [s for scores in sub.values() for s in scores]
        sub_min = [min(scores) for scores in sub.values()]
        by_difficulty[f"difficulty_{level}"] = {
            "task_goal_completion": round(100 * sum(sub_flat) / len(sub_flat), 1),
            "scenario_goal_completion": round(100 * sum(sub_min) / len(sub_min), 1),
            "num_tasks": len(sub_flat),
            "num_scenarios": len(sub_min),
        }

    return {
        "aggregate": {
            "task_goal_completion": tgc,
            "scenario_goal_completion": sgc,
            "num_tasks": len(flat),
            "num_scenarios": len(by_scenario),
        },
        "by_difficulty": by_difficulty,
        "ungradeable": ungradeable,
        "num_ungradeable": len(ungradeable),
    }


def _report(metrics: dict[str, Any], experiment: str) -> str:
    agg = metrics["aggregate"]
    lines = [
        "=" * 62,
        f"AppWorld offline metrics — experiment '{experiment}'",
        "=" * 62,
        f"{'type':<16}{'tgc':>8}{'sgc':>8}{'tasks':>9}{'scenarios':>12}",
        f"{'aggregate':<16}{_fmt(agg['task_goal_completion']):>8}"
        f"{_fmt(agg['scenario_goal_completion']):>8}"
        f"{agg['num_tasks']:>9}{agg['num_scenarios']:>12}",
    ]
    for name, row in sorted(metrics["by_difficulty"].items()):
        lines.append(
            f"{name:<16}{_fmt(row['task_goal_completion']):>8}"
            f"{_fmt(row['scenario_goal_completion']):>8}"
            f"{row['num_tasks']:>9}{row['num_scenarios']:>12}"
        )
    if metrics["num_ungradeable"]:
        lines += [
            "",
            f"EXCLUDED from both metrics: {metrics['num_ungradeable']} task(s) could "
            f"not be graded (no saved world, or the evaluator raised). They are NOT "
            f"counted as failures — a harness fault is not an agent result.",
            f"  {', '.join(metrics['ungradeable'][:12])}"
            + (" ..." if metrics["num_ungradeable"] > 12 else ""),
        ]
    return "\n".join(lines)


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.1f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default=None,
                    help="the run's OURO_APPWORLD_RUN_ID; becomes experiment "
                         "'ouroboros_<run-id>'")
    ap.add_argument("--experiment", default=None,
                    help="AppWorld experiment name directly (overrides --run-id)")
    ap.add_argument("--traj", default=None,
                    help="trajectory dir naming which items to grade (default: "
                         "every task with a saved world under the experiment)")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write the metrics as JSON here")
    args = ap.parse_args()

    if args.experiment:
        experiment = str(args.experiment)
    elif args.run_id:
        experiment = f"ouroboros_{args.run_id}"
    else:
        # One saved experiment is the common case; more than one is ambiguous and
        # guessing would silently report the wrong run.
        outputs = APPWORLD_ROOT / "experiments" / "outputs"
        candidates = sorted(
            p.name for p in outputs.iterdir()
            if p.is_dir() and (p / "tasks").is_dir()
        ) if outputs.is_dir() else []
        if len(candidates) != 1:
            print(
                f"Specify --experiment or --run-id. Found {len(candidates)} "
                f"experiment(s) under {outputs}: {candidates[:8]}",
                file=sys.stderr,
            )
            return 2
        experiment = candidates[0]

    if args.traj:
        task_ids = _task_ids_from_trajectories(Path(args.traj))
        source = f"trajectories in {args.traj}"
    else:
        task_ids = _task_ids_from_experiment(experiment)
        source = f"saved worlds under experiment '{experiment}'"
    if not task_ids:
        print(f"No tasks found from {source}.", file=sys.stderr)
        return 1
    print(f"Grading {len(task_ids)} task(s) from {source} ...", file=sys.stderr)

    results = _grade(experiment, task_ids)
    metrics = _metrics(results)
    metrics["experiment"] = experiment
    metrics["individual"] = results
    print(_report(metrics, experiment))

    out = Path(args.json_out) if args.json_out else (
        _RESULTS_DIR / f"metrics_{experiment}.json"
    )
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=1, default=str), encoding="utf-8")
        print(f"\nwrote {out}")
    except OSError as exc:
        print(f"\ncould not write {out}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
