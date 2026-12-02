#!/usr/bin/env python3
"""Offline verifier for SkillsBench (87 skill-use tasks), rootless backend.

Reproduces the official SkillsBench check without a docker daemon (unavailable on
this K8s pod). For each task it:

  1. reattaches the workspace the agent actually worked in — the writable rootfs
     ``run_task_bash`` created at
     ``<work_dir>/skills-sandbox-<run_id>/rootfs/``. THIS is the submission:
     SkillsBench grades the environment's final state, not the agent's written
     answer. The ``run_id`` is read from the trajectory this item came from (see
     ``traj_run_id``), so ``--traj <dir>`` selects that run's ARTIFACT and not
     merely its file list. Before scoping existed, the path was keyed on item_id
     alone: every run of a task shared one directory, the last writer won, and
     grading credited whichever label it happened to be pointed at. Measured on
     the 71-task baseline — 25 clean, 25 overwritten by another arm, 21 with no
     workspace — 7 of the 8 apparent passes were a different arm's artifact.
  2. clones it (so grading never mutates the agent's result), copies in the
     task's ``verifier/`` and ``oracle/`` — which were absent from the agent's
     environment by construction, since the Dockerfile never copies them;
  3. runs ``verifier/test.sh`` FROM THE TASK WORKDIR, under the task's OWN
     declared ``verifier.timeout_sec``, and reads the reward from
     ``/logs/verifier/reward.txt``.

Reward semantics: reward.txt is read VERBATIM and is the only scoring channel,
matching upstream's runner (``skillsbench_agentbeats/worker.py`` reads exactly
this file). 79 of the 87 verifiers write a literal 1 or 0 there and 8 write a
fraction, so a near-binary distribution in our results is the benchmark's
design, not a truncation bug on our side. ``ctrf.json`` is read too but only as a
DIAGNOSTIC (``tests=P/T`` in the note), because deriving a fraction from it for
the 79 binary tasks would award partial credit upstream does not award.

Reported metrics: binary pass rate AND mean reward, the latter both over the
tasks actually graded and over the fixed 87-task suite. Mean reward on the fixed
suite is the only figure comparable to a leaderboard row.

The cwd is part of the grading contract, not an implementation detail. Upstream's
own test.sh header states it: "It will be copied to /verifier/test.sh and run from
the working directory." 12 of the 87 verifiers resolve the agent's artifact
relatively (a bare filename, ``*.csv``, ``os.getcwd()``, or a one-argument
``os.path.join``), so running test.sh from /verifier makes a correct answer
invisible and scores it 0. Everything test.sh itself needs is referenced by
absolute path, so the workdir is safe for all 87.

The environment is BUILT ONCE by ``patch/skills_patch/base_SOP/tools/_taskenv.py``
and shared with the agent's tool, so the practised environment and the graded one
cannot drift. An earlier version of this script replayed the Dockerfile itself,
which is exactly the fork that lets them diverge.

CAVEAT — a few verifiers set their pass bar at GRADING time from a measurement of
this machine, so their verdict depends on how loaded the box is, not only on the
agent. paratransit-routing runs its own OR-Tools reference solve under a 300s
budget and requires ceil(reference * 0.95) served trips: under contention the
reference solves worse, the bar drops, and the same artifact can score 0 or 1
across runs (measured: 0 in the budget30 run, 7/7 PASS on a quiet re-run).
``LOAD_SENSITIVE_REASONS`` detects this shape and every affected task is flagged
``load-sensitive(<reason>)`` in the note and listed in the report footer. The
score is still reported as measured — a flagged 0 is NOT converted to a pass, and
no task id is special-cased — but such a row is not firm evidence about the agent
and should be re-graded on a quiet machine before being quoted.

Tasks whose agent workspace is missing are reported as ``no-workspace`` and, like
unsupported base images, EXCLUDED from the denominator: neither is evidence about
the agent. A task the agent ran but got wrong scores 0 and DOES count.

This scorer lives in the skills PATCH, not under ``results/``: it is entirely
SkillsBench-specific and it shares the task-environment builder with the agent's
tool next door. ``results/skills/`` holds only run OUTPUT.

Usage (from the framework root):
  python3 patch/skills_patch/verify_skills.py            # all with a trajectory
  python3 patch/skills_patch/verify_skills.py --item citation-check
  python3 patch/skills_patch/verify_skills.py --oracle   # positive control
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import tarfile
import uuid
from pathlib import Path, PurePosixPath

# <root>/code/ouroboros-framework/patch/skills_patch/ -> <root>
_HERE = Path(__file__).resolve().parent
_FRAMEWORK_ROOT = _HERE.parent.parent
_DATA_ROOT = _FRAMEWORK_ROOT.parents[1]
_TASKS_ROOT = _DATA_ROOT / "dataset" / "skillsbench" / "tasks"
_SEA_CACHE = Path(os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache"))
# Run output stays under results/, which is where --traj defaults point.
_RESULTS_DIR = _FRAMEWORK_ROOT / "results" / "skills"

_TOOLS_DIR = _HERE / "base_SOP" / "tools"
_TASKENV_PATH = _TOOLS_DIR / "_taskenv.py"
_TOOL_PATH = _TOOLS_DIR / "run_task_bash.py"

# Fallback only. The operative value is the task's OWN `verifier.timeout_sec`
# (120-1800 s across the 87), read per task by `verifier_timeout()`. Upstream
# runs those values unmodified (override_timeout_sec / max_timeout_sec are null
# in every reference config), so a flat 1800 s here was not equivalent — it was
# 15x the budget on the tightest tasks, which can turn a verifier that upstream
# would have killed into one that eventually answers.
_DEFAULT_VERIFIER_TIMEOUT = 120
_ORACLE_TIMEOUT = 1800

# A verifier that derives its own pass bar from a live measurement of THIS machine
# (a solver run under a wall-clock budget, or an assertion on elapsed time) grades
# the box as much as the agent. Detected by source shape rather than by task id, so
# a newly added task of the same shape is caught too.
_SOLVER_CALL = re.compile(
    r"\b(ortools|pywrapcp|pywraplp|cvxpy|pulp|gurobipy|milp|linprog)\b")
_SOLVER_BUDGET = re.compile(
    r"(time_limit|TimeLimit|SetTimeLimit|max_time_in_seconds|maxSeconds|mip_rel_gap)")
_CLOCK_READ = re.compile(r"time\.(?:perf_counter|time|monotonic)\(\)")
_CLOCK_ASSERT = re.compile(
    r"assert[^\n]*\b(elapsed|duration|speedup|seq_time|para_time|runtime|wall)\b")


def _load(path: Path, name: str):
    """Load a module by path (these scripts run as standalone CLIs)."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. The verifier shares the agent-side task-environment "
            f"builder so the graded environment cannot drift from the practised "
            f"one; the skills patch must be present."
        )
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TASKENV_CACHE = None


def taskenv():
    """The shared task-environment module (loaded by path, cached per process)."""
    global _TASKENV_CACHE
    if _TASKENV_CACHE is None:
        _TASKENV_CACHE = _load(_TASKENV_PATH, "_ouro_skills_taskenv_shared")
    return _TASKENV_CACHE


def build_env(ws) -> dict[str, str]:
    """The ENV the task's Dockerfile ended on, as the build itself saw it.

    Read from the rootfs the grading clone inherited, so the graded shell starts
    where the built one did. Without it a task whose image installs a venv and
    puts it on PATH is graded with the sandbox's default PATH: the verifier's own
    ``python`` then resolves to the system one and the task's packages are gone,
    which reads as a wrong answer rather than as a missing environment.
    """
    return taskenv().read_env_marker(getattr(ws, "root", ""))


def traj_run_id(traj_dir: Path, item_id: str) -> str:
    """The ``run_id`` recorded in this item's trajectory, or "" if there is none.

    ``run_eval`` saves ``Task.context`` verbatim into the trajectory JSON, so the
    run that produced an answer is on disk next to the answer. Reading it here is
    what makes ``--traj <dir>`` select the right WORKSPACE and not just the right
    file list: recomputing the path from item_id alone is exactly the bug that
    let one run be graded under another's label.

    Trajectories written before run scoping existed carry no run_id; "" then means
    "the legacy unscoped directory", which is where their artifact actually is.
    """
    fp = Path(traj_dir) / f"{item_id}.json"
    if not fp.is_file():
        return ""
    try:
        with fp.open("r", encoding="utf-8", errors="replace") as handle:
            ctx = json.load(handle).get("context") or {}
    except (OSError, ValueError):
        return ""
    return str(ctx.get("run_id") or "").strip() if isinstance(ctx, dict) else ""


def reconcile_missing_workspace(result: dict, traj_dir: Path, item_id: str,
                                run_id: str, task_dir: Path) -> dict:
    """Reuse a recorded in-loop score only when the matching environment ran.

    The rootfs is still lost in this case; the trajectory score is reported with
    its provenance instead of being presented as an offline re-grade.
    """
    if not str(result.get("skip") or "").startswith("no-workspace"):
        return result

    path = Path(traj_dir) / f"{item_id}.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result.update(workspace_status="unknown", score_source="none")
        return result

    context = record.get("context") or {}
    if (record.get("item_id") != item_id
            or str(context.get("item_id") or "") != item_id
            or str(context.get("run_id") or "") != run_id):
        result.update(
            skip="artifact-lost:trajectory-identity-mismatch",
            workspace_status="lost",
            score_source="none",
        )
        return result

    delivery = record.get("delivery_check") or {}
    verifier = record.get("verifier_score") or {}
    if delivery.get("environment_verified") is True and not delivery.get("environment_missing"):
        result["workspace_status"] = "lost"
        if (verifier.get("status") == "scored"
                and verifier.get("verifier_id") == "skillsbench"):
            try:
                score = float(verifier["score"])
                maximum = float(verifier["max_score"])
                normalized = float(verifier["normalized"])
            except (KeyError, TypeError, ValueError):
                pass
            else:
                consistent = (
                    math.isfinite(score)
                    and math.isfinite(maximum)
                    and math.isfinite(normalized)
                    and maximum > 0
                    and 0 <= score <= maximum
                    and 0 <= normalized <= 1
                    and math.isclose(score / maximum, normalized, rel_tol=1e-9, abs_tol=1e-9)
                )
                if consistent:
                    detail = str(verifier.get("detail") or "").strip()
                    note = "workspace lost; reused recorded in-loop verifier score"
                    if detail:
                        note += f" ({detail})"
                    for reason in load_sensitive_reasons(task_dir):
                        marker = f"load-sensitive({reason})"
                        if marker not in note:
                            note += f" {marker}"
                    result.update(
                        reward=normalized,
                        skip=None,
                        failed_checks=list(verifier.get("recorded_failed_checks") or []),
                        run_id=run_id,
                        note=note,
                        workspace_status="lost",
                        score_source="trajectory_verifier_score",
                    )
                    return result

        status = str(verifier.get("status") or "no-recorded-score")
        result.update(
            skip=f"artifact-lost:recorded-verifier-{status}",
            score_source="none",
        )
        return result

    if delivery.get("environment_missing") is True:
        reason = str(verifier.get("reason") or "container-never-built")
        result.update(
            skip=f"unbuilt-environment:{reason}",
            workspace_status="never_built",
            score_source="none",
        )
        return result

    result.update(workspace_status="unknown", score_source="none")
    return result


def agent_rootfs(te, tool, item_id: str, run_id: str = "") -> Path | None:
    """The writable rootfs THIS RUN's agent left behind, or None if there is none.

    Two routes, in order:

    1. the per-run MANIFEST the tool published (``skills-runs/<run>/<item>.json``).
       A lookup, so grading does not have to reconstruct a path from the same
       inputs the runtime used — re-derivation is what let one run be graded on
       another's bytes, and it also breaks whenever the run's ``work_dir`` was not
       the default the verifier assumes.
    2. re-derivation through the tool's own ``workspace_dir``, for a run whose
       manifest is missing (pruned, or written before manifests existed). Kept so
       the trajectories already on disk stay gradable.
    3. a durable task-end archive, accepted only when its run, item, and ready
       workspace state all agree with the trajectory.
    """
    recorded = manifest_rootfs(te, tool, item_id, run_id)
    if recorded is not None:
        return recorded
    ctx = {"item_id": item_id, "work_dir": str(_SEA_CACHE / te.slug(item_id)),
           "run_id": run_id}
    root = tool.workspace_dir(te, item_id, ctx) / "rootfs"
    if (root / "bin").exists():
        return root
    return archived_rootfs(te, tool, item_id, run_id)


def archived_rootfs(te, tool, item_id: str, run_id: str) -> Path | None:
    """Resolve a complete durable archive for this exact item and run."""
    if not item_id or not run_id:
        return None
    base = tool.archive_root(te, item_id, run_id)
    try:
        pointer = json.loads((base / "current.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(pointer, dict)
            or pointer.get("item_id") != item_id
            or pointer.get("run_id") != run_id):
        return None
    snapshot = str(pointer.get("snapshot") or "")
    if not re.fullmatch(r"[0-9a-f]{32}", snapshot):
        return None
    snapshot_dir = base / "snapshots" / snapshot
    payload = snapshot_dir / "rootfs.tar"
    try:
        archive_meta = json.loads((snapshot_dir / "archive.json").read_text(encoding="utf-8"))
        state = json.loads((snapshot_dir / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(archive_meta, dict)
            or archive_meta.get("item_id") != item_id
            or archive_meta.get("run_id") != run_id
            or archive_meta.get("snapshot") != snapshot
            or not isinstance(state, dict)
            or state.get("status") != "ready"
            or state.get("item_id") != item_id
            or state.get("run_id") != run_id):
        return None
    if not payload.is_file():
        return None

    cache = (
        _SEA_CACHE / "_skills_archive_cache"
        / tool.te_slug_safe(run_id) / te.slug(item_id) / snapshot
    )
    root = cache / "rootfs"
    try:
        materialized_state = json.loads((cache / "state.json").read_text(encoding="utf-8"))
        if ((root / "bin").exists()
                and materialized_state.get("status") == "ready"
                and materialized_state.get("item_id") == item_id
                and materialized_state.get("run_id") == run_id):
            return root
    except (OSError, ValueError, AttributeError):
        pass

    if cache.exists():
        shutil.rmtree(cache, ignore_errors=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    staging = cache.parent / f".{snapshot}.partial-{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        symlinks: set[PurePosixPath] = set()
        with tarfile.open(payload, mode="r:") as archive:
            for member in archive:
                member_path = PurePosixPath(member.name)
                if (member_path.is_absolute()
                        or ".." in member_path.parts
                        or not member_path.parts
                        or member_path.parts[0] != "rootfs"
                        or any(parent in symlinks for parent in member_path.parents)):
                    raise ValueError("unsafe member path in archived rootfs")
                if member.islnk():
                    target_path = PurePosixPath(member.linkname)
                    if (target_path.is_absolute()
                            or ".." in target_path.parts
                            or not target_path.parts
                            or target_path.parts[0] != "rootfs"
                            or any(parent in symlinks for parent in target_path.parents)):
                        raise ValueError("unsafe hardlink target in archived rootfs")
                if not (member.isdir() or member.isreg() or member.issym() or member.islnk()):
                    continue
                if member.issym():
                    symlinks.add(member_path)
                options = ({"filter": "fully_trusted"}
                           if hasattr(tarfile, "fully_trusted_filter") else {})
                archive.extract(member, path=staging, **options)
        shutil.copy2(snapshot_dir / "state.json", staging / "state.json")
        extracted = staging / "rootfs"
        if not (extracted / "bin").exists():
            raise ValueError("archived rootfs is incomplete")
        try:
            staging.rename(cache)
        except FileExistsError:
            shutil.rmtree(staging, ignore_errors=True)
        return root if (root / "bin").exists() else None
    except (OSError, ValueError, tarfile.TarError):
        shutil.rmtree(staging, ignore_errors=True)
        return None


def manifest_rootfs(te, tool, item_id: str, run_id: str) -> Path | None:
    """The rootfs this run RECORDED for this item, if the record is still valid."""
    try:
        fp = tool.manifest_path(te, run_id, item_id)
        entry = json.loads(Path(fp).read_text(encoding="utf-8"))
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(entry, dict) or entry.get("item_id") != item_id:
        return None
    root = Path(str(entry.get("rootfs") or ""))
    return root if root.name and (root / "bin").exists() else None


def workspace_owner(rootfs: Path) -> dict:
    """The ``state.json`` ``run_task_bash`` published beside this rootfs.

    Empty for a legacy workspace (state v1 recorded no run_id). Used only to
    CONFIRM ownership after resolving the path, so a mismatch is reported rather
    than silently graded.
    """
    fp = Path(rootfs).parent / "state.json"
    try:
        value = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_reward(ws) -> float | None:
    """Read /logs/verifier/reward.txt from inside the rootfs. THE score.

    Deliberately verbatim, with NO ctrf.json fallback. reward.txt is the single
    authoritative channel: upstream's own runner reads exactly this file and
    nothing else (``skillsbench_agentbeats/worker.py`` ->
    ``_reward_from_rollout_dir``, a bare ``float(reward_path.read_text())``).

    Partial credit therefore exists only where a task's own verifier CHOSE to
    write a fraction, which is 8 of the 87: dialogue-parser, lab-unit-harmonization
    and setup-fuzzing-py write passed/total; debug-trl-grpo, civ6-adjacency-optimizer,
    crystallographic-wyckoff-position-analysis, drone-planning-control and
    tictoc-unnecessary-abort-detection compute a domain-specific score. The other
    79 write a literal 1 or 0. Deriving a fraction from ctrf.json for those 79
    would award partial credit upstream does NOT award, i.e. it would inflate our
    number against the leaderboard rather than align it.
    """
    f = ws.root / "logs" / "verifier" / "reward.txt"
    if not f.exists():
        return None
    try:
        return float(f.read_text().strip())
    except (ValueError, OSError):
        return None


def _read_ctrf(ws) -> tuple[int, int] | None:
    """(passed, total) from /logs/verifier/ctrf.json — DIAGNOSTIC ONLY.

    Never feeds the score (see ``_read_reward``). It answers a different question
    that a binary reward.txt cannot: did a 0 mean "the verifier never ran" or
    "7 of 9 assertions passed"? The grading clone is discarded at the end of
    ``verify_task``, so this has to be read here or not at all.

    79 of the 87 verifiers pass ``--ctrf`` to pytest, so the file is usually
    present; a task whose test.sh dies before pytest leaves none, which is itself
    the signal.
    """
    f = ws.root / "logs" / "verifier" / "ctrf.json"
    if not f.exists():
        return None
    try:
        summary = json.loads(f.read_text())["results"]["summary"]
        return int(summary["passed"]), int(summary["tests"])
    except (ValueError, OSError, KeyError, TypeError):
        return None


def _read_failed_check_names(ws) -> tuple[str, ...]:
    """Names of the checks that did NOT pass, from ctrf.json ``results.tests[]``.

    The same file :func:`_read_ctrf` reads, but the per-test array rather than the
    two summary counters. Those names were on disk for every graded task all
    along and nothing read them, so "which assertion failed" could not be answered
    offline: a 0 with 14/15 named no cause, and the Judge's tip for the retry was
    therefore a GUESS ("likely a float-formatting issue"). Diagnosing four items
    by hand cost a re-grade per item; this makes it a field.

    NAMES ONLY, never a message or an expected value — pytest puts the assertion
    diff in ``message``, and that is the answer key. Whether even the names reach
    the agent stays the core's decision (``verifier.expose_failed_check_names``,
    off for this dataset); this function only makes them available so the core has
    something to gate. With the flag off they still land in the trajectory, which
    is what offline case study needs.
    """
    f = ws.root / "logs" / "verifier" / "ctrf.json"
    if not f.exists():
        return ()
    try:
        tests = json.loads(f.read_text())["results"]["tests"]
    except (ValueError, OSError, KeyError, TypeError):
        return ()
    if not isinstance(tests, list):
        return ()
    out: list[str] = []
    for t in tests:
        if not isinstance(t, dict):
            continue
        # Anything not explicitly passed is worth naming: "failed", "error" and
        # "skipped" are all reasons the item did not score, and collapsing them
        # would hide a verifier that never ran its own assertion.
        if str(t.get("status") or "").lower() != "passed":
            name = str(t.get("name") or "").strip()
            if name:
                out.append(name)
    return tuple(out)


def verifier_timeout(task_dir: Path) -> int:
    """This task's declared ``verifier.timeout_sec``, or the fallback.

    Read straight from ``task.md`` frontmatter rather than through the loader:
    this script is a standalone CLI that grades whatever task dirs it is pointed
    at, including ones no run ever loaded.
    """
    md = Path(task_dir) / "task.md"
    if not md.is_file():
        return _DEFAULT_VERIFIER_TIMEOUT
    try:
        import yaml
        text = md.read_text(encoding="utf-8", errors="replace")
        parts = text.split("---", 2)
        fm = yaml.safe_load(parts[1]) if len(parts) >= 3 else None
        value = float((fm or {}).get("verifier", {}).get("timeout_sec"))
    except Exception:  # noqa: BLE001 — a malformed task must still be gradable
        return _DEFAULT_VERIFIER_TIMEOUT
    return int(value) if value > 0 else _DEFAULT_VERIFIER_TIMEOUT


def load_sensitive_reasons(task_dir: Path) -> list[str]:
    """Why this task's pass bar could move with machine load; [] if it cannot."""
    verifier_dir = Path(task_dir) / "verifier"
    if not verifier_dir.is_dir():
        return []
    src = "\n".join(
        f.read_text(encoding="utf-8", errors="replace")
        for f in sorted(verifier_dir.rglob("*.py"))
    )
    reasons = []
    if _SOLVER_CALL.search(src) and _SOLVER_BUDGET.search(src):
        reasons.append("reference-solve-under-wall-clock-budget")
    if _CLOCK_READ.search(src) and _CLOCK_ASSERT.search(src):
        reasons.append("wall-clock-assertion")
    return reasons


def run_verifier(ws, task_dir: Path, workdir: str,
                 host_pid_view: bool = False,
                 ) -> tuple[float | None, str, tuple[str, ...]]:
    """Copy verifier/ (+oracle/) in, run test.sh, return (reward, note, failed).

    ``failed`` is the NAMES of the checks that did not pass, read from the same
    ctrf.json the note's ``tests=P/T`` comes from. It must be collected HERE
    because ``verify_task`` discards the grading clone on exit, and it is the only
    thing that answers "which assertion" without re-grading the item by hand.

    ``host_pid_view`` must match what the BUILD and the agent's shell used, or
    the grader runs the task's toolchain under a pid view it cannot work in and
    a correct answer scores 0 for an environment reason.
    """
    verifier_dir = task_dir / "verifier"
    if not verifier_dir.is_dir():
        return None, "no-verifier"
    ws.copy_into(str(verifier_dir), "/verifier")
    oracle_dir = task_dir / "oracle"
    if oracle_dir.is_dir():
        ws.copy_into(str(oracle_dir), "/oracle")
    ws.run("mkdir -p /logs/verifier", timeout=60, cwd="/")
    # By absolute path so cwd stays the task workdir: that is the documented
    # contract and the only cwd under which relative-path verifiers can see the
    # agent's files. `cd /verifier` here silently zeroed correct answers.
    timeout = verifier_timeout(task_dir)
    r = ws.run("bash /verifier/test.sh", timeout=timeout, cwd=workdir,
               env_extra=build_env(ws), host_pid_view=host_pid_view)
    reward = _read_reward(ws)
    note = f"test.sh-exit={r.exit_code}"
    if r.timed_out:
        note += f" TIMED-OUT(>{timeout}s)"
    if reward is None:
        note += " no-reward-file"
    # Diagnostic, not scoring: distinguishes "verifier never ran" from
    # "most assertions passed but the reward is binary".
    ctrf = _read_ctrf(ws)
    if ctrf is not None:
        note += f" tests={ctrf[0]}/{ctrf[1]}"
    else:
        note += " no-ctrf"
    for reason in load_sensitive_reasons(task_dir):
        note += f" load-sensitive({reason})"
    return reward, note, _read_failed_check_names(ws)


def verify_task(te, tool, task_dir: Path, item_id: str, use_oracle: bool,
                run_id: str = "") -> dict:
    """Grade one task. Returns {item_id, reward, skip, note}.

    ``use_oracle`` replaces the agent's workspace with a freshly built one and
    runs ``oracle/solve.sh`` in it — the positive control that tells a broken
    verifier apart from a wrong agent.

    ``run_id`` selects WHICH run's workspace to grade; it comes from the
    trajectory this item was read from, so the artifact graded belongs to the run
    whose answer is being scored.
    """
    sb = te.load_sandbox()
    note_suffix = ""

    if use_oracle:
        base, workdir, err = te.ensure_task_rootfs(task_dir, item_id)
        if base is None:
            return {"item_id": item_id, "reward": None, "skip": err}
        source, note_prefix = base, "oracle "
    else:
        source = agent_rootfs(te, tool, item_id, run_id)
        if source is None:
            return {"item_id": item_id, "reward": None,
                    "skip": "no-workspace" + (f":run={run_id}" if run_id else "")}
        # Ownership is CONFIRMED, not assumed: the resolved path is only as good
        # as the run_id it was built from, and a legacy workspace carries none.
        owner = str(workspace_owner(source).get("run_id") or "")
        if owner != run_id:
            note_suffix = (
                f" run-id-mismatch(traj={run_id or '-'},workspace={owner or '-'})"
            )
        # The tool recorded the WORKDIR when it built the environment; the built
        # rootfs carries the marker, and the clone inherits it.
        marker = source / te.WORKDIR_MARKER
        workdir = (
            marker.read_text(encoding="utf-8").strip() if marker.exists()
            else te.DEFAULT_WORKDIR
        ) or te.DEFAULT_WORKDIR
        note_prefix = ""

    # Clone before grading: test.sh installs packages and writes logs, and the
    # agent's workspace must stay inspectable afterwards for case study.
    host_pid_view = item_id in te._HOST_PID_VIEW_ITEMS
    with sb.Workspace(source) as ws:
        if use_oracle:
            # solve.sh reads its own bundled data from /oracle, so stage it first.
            ws.copy_into(str(task_dir / "oracle"), "/oracle")
            r = ws.run("bash /oracle/solve.sh", timeout=_ORACLE_TIMEOUT, cwd=workdir,
                       env_extra=build_env(ws), host_pid_view=host_pid_view)
            note_prefix += f"solve-exit={r.exit_code} "
        reward, note, failed_checks = run_verifier(
            ws, task_dir, workdir, host_pid_view
        )
    return {"item_id": item_id, "reward": reward, "skip": None,
            "failed_checks": list(failed_checks),
            "run_id": run_id, "workspace": str(source),
            "note": note_prefix + note + note_suffix,
            "workspace_status": "available",
            "score_source": "offline_verifier"}


def _resolve_traj_dir(arg_traj: str | None) -> Path:
    # run_eval's default output, used directly. The previous "prefer
    # trajectories_test/ if it has JSONs" fallback silently graded a NEW run
    # against an OLD directory. Historical dirs (and the paired arms' own
    # --traj-dirname folders) are gradeable by naming them explicitly.
    if arg_traj:
        return Path(arg_traj)
    return _RESULTS_DIR / "trajectories"


def _pred_item_ids(traj_dir: Path) -> list[str]:
    """item_ids with a final (non-attempt) trajectory on disk."""
    return [
        fp.stem for fp in sorted(traj_dir.glob("*.json"))
        if ".attempt" not in fp.name
    ]


#: The v1.1 leaderboard's fixed denominator. Its stated rule is "still-missing
#: slots counted as 0 against the fixed 87x3 denominator"
#: (website/src/data/leaderboard-data.ts, `leaderboardDataset.provenance`), so a
#: number quoted on our own smaller denominator is not comparable to a board row.
SUITE_SIZE = 87


def _report(results: list[dict], out_path: Path | None) -> None:
    scored = [r for r in results if not r.get("skip") and r.get("reward") is not None]
    skipped = [r for r in results if r.get("skip") or r.get("reward") is None]
    n_pass = sum(1 for r in scored if (r["reward"] or 0) >= 1.0)
    denom = len(scored)
    acc = (n_pass / denom) if denom else 0.0
    # MEAN REWARD is the leaderboard's metric, not binary pass rate: "Point
    # estimates are task-macro means of per-task mean rewards (x100)"
    # (leaderboard-data.ts). The two differ wherever a verifier awards partial
    # credit, so both are printed and neither is presented as the other.
    total_reward = sum(float(r["reward"] or 0) for r in scored)
    mean_reward = (total_reward / denom) if denom else 0.0
    suite_mean = total_reward / SUITE_SIZE
    score_sources: dict[str, int] = {}
    workspace_statuses: dict[str, int] = {}
    for result in results:
        source = str(result.get("score_source") or "none")
        score_sources[source] = score_sources.get(source, 0) + 1
        status = str(result.get("workspace_status") or "unknown")
        workspace_statuses[status] = workspace_statuses.get(status, 0) + 1

    print(f"\n{'=' * 72}")
    print(f"  SkillsBench: {n_pass}/{denom} passed = {acc:.1%}  "
          f"(excluded: {len(skipped)})")
    print(f"  mean reward: {mean_reward:.4f} = {mean_reward:.2%} over the "
          f"{denom} graded")
    print(f"  leaderboard-comparable: {suite_mean:.2%} "
          f"(mean reward over the fixed {SUITE_SIZE}-task suite, ungraded=0)")
    print(f"{'=' * 72}")
    for r in results:
        if r.get("skip") or r.get("reward") is None:
            print(f"    [SKIP] {r['item_id']:<30} {r.get('skip') or r.get('note')}")
        else:
            mark = "PASS" if (r["reward"] or 0) >= 1.0 else "fail"
            print(f"    [{mark}] {r['item_id']:<30} reward={r['reward']} "
                  f"{r.get('note', '')}")

    # A row whose workspace was published by a DIFFERENT run than the trajectory
    # is the contamination this scoping exists to prevent. It is still reported as
    # measured, but it is not evidence about the run being graded, so it is called
    # out rather than folded silently into the headline.
    mismatched = [r for r in scored if "run-id-mismatch" in (r.get("note") or "")]
    if mismatched:
        print(f"\n  WARNING: {len(mismatched)} graded workspace(s) were published "
              f"by a different run than the trajectory naming them. The artifact "
              f"belongs to the OTHER run, so these rows are not evidence about "
              f"this one:")
        for r in mismatched:
            print(f"    - {r['item_id']}: {r['note']}")

    shaky = [r for r in scored
             if "load-sensitive" in (r.get("note") or "") and (r["reward"] or 0) < 1.0]
    if shaky:
        print(f"\n  NOTE: {len(shaky)} scored 0 with a load-sensitive verifier — its "
              f"pass bar is computed from a live measurement of this machine, so "
              f"the verdict is not firm evidence about the agent. Re-grade on a "
              f"quiet box before quoting:")
        for r in shaky:
            print(f"    - {r['item_id']}: {r['note']}")

    if out_path:
        out_path.write_text(json.dumps(
            {"passed": n_pass, "scored": denom, "accuracy": acc,
             "mean_reward": mean_reward, "suite_mean_reward": suite_mean,
             "suite_size": SUITE_SIZE,
             "score_sources": score_sources,
             "workspace_statuses": workspace_statuses,
             "load_sensitive_zeros": [r["item_id"] for r in shaky],
             "run_id_mismatches": [r["item_id"] for r in mismatched],
             "results": results}, indent=2), encoding="utf-8")
        print(f"\n  wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traj", default=None,
                    help="trajectories dir (default: trajectories/; name an arm's "
                         "own --traj-dirname folder to grade that arm)")
    ap.add_argument("--tasks-root", default=str(_TASKS_ROOT))
    ap.add_argument("--item", default=None,
                    help="comma/space-separated item_ids (default: all with a "
                         "trajectory)")
    ap.add_argument("--oracle", action="store_true",
                    help="POSITIVE CONTROL: build a fresh environment and run "
                         "oracle/solve.sh instead of grading the agent. A task "
                         "that fails here has a verifier/environment problem, "
                         "not an agent problem.")
    ap.add_argument("--out", default=None, help="also write a JSON summary here")
    ap.add_argument("--release-file-cache", action="store_true",
                    help="release completed source workspace cache after each grading task")
    ap.add_argument("--run-id", default=None,
                    help="grade this run's workspaces instead of the run_id "
                         "recorded in each trajectory. Only needed when the "
                         "trajectories are missing or were moved; normally the "
                         "trajectory is the authority on which run to grade. Pass "
                         "'' to force the legacy unscoped path.")
    args = ap.parse_args()
    if args.oracle and args.release_file_cache:
        ap.error('--release-file-cache applies only to completed agent submissions')

    tasks_root = Path(args.tasks_root)
    traj_dir = _resolve_traj_dir(args.traj)
    item_ids = (
        [x for x in re.split(r"[,\s]+", args.item) if x] if args.item
        else _pred_item_ids(traj_dir)
    )

    print("=" * 72)
    print(f"  tasks_root: {tasks_root}")
    print(f"  traj_dir  : {traj_dir}")
    print(f"  mode      : {'ORACLE (positive control)' if args.oracle else 'agent'}")
    print(f"  items     : {len(item_ids)}")
    print("=" * 72)
    if not item_ids:
        print("\n  no items to verify (no trajectories found).")
        return

    te = _load(_TASKENV_PATH, "_ouro_skills_taskenv")
    tool = _load(_TOOL_PATH, "_ouro_skills_tool")
    if not te.load_sandbox().sandbox_available():
        print("\n  [fatal] userns+chroot sandbox unavailable -> cannot verify.")
        return

    results = []
    cache_release = (
        _load(_HERE / 'release_file_cache.py', '_skills_verify_cache_release')
        if args.release_file_cache else None
    )
    for iid in item_ids:
        task_dir = tasks_root / iid
        if not task_dir.is_dir():
            results.append({"item_id": iid, "reward": None,
                            "skip": "task-dir-missing"})
            continue
        # The trajectory is the authority on which run's workspace to grade; an
        # explicit --run-id (including an empty one) overrides it.
        rid = args.run_id if args.run_id is not None else traj_run_id(traj_dir, iid)
        print(f"  verifying {iid} (run={rid or 'legacy-unscoped'}) ...", flush=True)
        try:
            result = verify_task(te, tool, task_dir, iid, args.oracle, rid)
            if not args.oracle:
                result = reconcile_missing_workspace(result, traj_dir, iid, rid, task_dir)
            results.append(result)
        except Exception as e:  # noqa: BLE001
            results.append({"item_id": iid, "reward": None,
                            "skip": f"error:{type(e).__name__}:{e}",
                            "workspace_status": "unknown",
                            "score_source": "none"})
        if cache_release is not None:
            # The grading clone and its timed verifier have exited at this point.
            roots = [root for root in cache_release.final_roots(traj_dir, _SEA_CACHE, rid)
                     if str(root) == results[-1].get('workspace')]
            if roots:
                before = cache_release.read_memory()
                advice = cache_release.release(roots)
                after = cache_release.read_memory()
                print(json.dumps({'file_cache_item': iid, 'errors': advice['errors'],
                                  'memory_before_bytes': before.total_bytes,
                                  'memory_after_bytes': after.total_bytes}), flush=True)
    _report(results, Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
