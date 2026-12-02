"""Online/offline scorer parity without an LLM, live graph, or sandbox."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("pyarrow")
import pyarrow as pa
import pyarrow.parquet as pq

from ouroboros.core.schemas import Task
from ouroboros.core.task_view import prompt_visible_context
from ouroboros.core.verifier import VerifierPolicy, VerifierStatus, render_for_judge
from patch.lifelong_patch import calc_metrics_lab as scorer
from patch.lifelong_patch.dataloader.lifelong_loader import LifelongAgentBenchLoader
from patch.lifelong_patch.verifier_adapter import LifelongVerifier


def _task(root, subset, row):
    source = root / subset / scorer._PARQUET_NAME
    source.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist([{"sample_index": 0, **row}]), source)
    return Task(query="task", context={
        "item_id": f"{subset}:0", "subset": subset,
        "lifelong_data_root": str(root),
    })


def _db_row():
    return {
        "answer_info": repr({"direct": [[2]], "sql": "SELECT x FROM t WHERE x=2"}),
        "table_info": repr({
            "name": "t", "column_info_list": [{"name": "x", "type": "INT"}],
            "row_list": [[1], [2]],
        }),
    }


def _os_row(eval_script="test -f /answer"):
    return {
        "initialization_command_item": repr({"script": "mkdir -p /input"}),
        "evaluation_info": repr({"evaluation_command_item": {"script": eval_script}}),
        "skill_list": "[]",
    }


def test_loader_locator_uses_real_source_and_stays_out_of_prompts(tmp_path):
    _task(tmp_path, "db_bench", _db_row())
    loaded = LifelongAgentBenchLoader({"data_path": str(tmp_path)}).load()[0]
    assert loaded.context["lifelong_data_root"] == str(tmp_path.resolve())
    assert "lifelong_data_root" not in prompt_visible_context(loaded.context)
    assert loaded.ground_truth is None
    assert "answer_info" not in loaded.context
    assert LifelongVerifier().score(loaded, "```sql\nSELECT x FROM t WHERE x=2\n```").score == 1


def test_source_path_keeps_same_item_ids_from_different_datasets_separate(tmp_path):
    first = _task(tmp_path / "a", "knowledge_graph", {"answer_list": "['m.first']"})
    second = _task(tmp_path / "b", "knowledge_graph", {"answer_list": "['m.second']"})
    verifier = LifelongVerifier()
    answer = "```answer\nm.first\n```"
    assert verifier.score(first, answer).score == 1
    assert verifier.score(second, answer).score == 0
    # Empty reference sets are valid; missing keys are tested separately.
    empty = _task(tmp_path / "empty", "knowledge_graph", {"answer_list": "[]"})
    assert verifier.score(empty, "```answer\n\n```").score == 1


def test_kg_uses_exact_match_as_main_score_and_keeps_f1_as_diagnostic(tmp_path):
    row = {"answer_list": "['m.first', 'm.second']"}
    task = _task(tmp_path, "knowledge_graph", row)
    answer = "```answer\nm.first\n```"
    em, f1, _ = scorer.score_kg(row, answer)
    result = LifelongVerifier().score(task, answer)
    assert result.status is VerifierStatus.SCORED
    assert result.score == float(em) == 0
    assert f"f1={f1:.4f}" in result.detail
    assert "m.second" not in render_for_judge(result)


@pytest.mark.parametrize(("subset", "row"), [
    ("knowledge_graph", {}),
    ("knowledge_graph", {"answer_list": "None"}),
    ("db_bench", {"table_info": _db_row()["table_info"], "answer_info": "{}"}),
    ("db_bench", {**_db_row(), "answer_info": "{'md5': ''}"}),
    ("os_interaction", {}),
    ("os_interaction", _os_row("")),
])
def test_missing_ground_truth_never_becomes_a_pass(tmp_path, subset, row):
    task = _task(tmp_path, subset, row)
    result = LifelongVerifier().score(task, "```answer\n\n```")
    assert result.status is VerifierStatus.UNJUDGEABLE
    assert result.score is None


@pytest.mark.parametrize("sql", ["SELECT x FROM t WHERE x=2", "SELECT x FROM t"])
def test_db_direct_matches_existing_offline_scorer(tmp_path, sql):
    row = _db_row()
    task = _task(tmp_path, "db_bench", row)
    answer = f"```sql\n{sql}\n```"
    correct, executable = scorer.score_db_direct(row, answer)
    result = LifelongVerifier().score(task, answer)
    assert result.score == float(correct)
    assert f"executable={executable}" in result.detail


def test_ambiguous_limit_stays_unjudgeable(tmp_path):
    row = _db_row()
    row["answer_info"] = repr({"direct": [[9]], "sql": "SELECT x FROM t LIMIT 1"})
    task = _task(tmp_path, "db_bench", row)
    result = LifelongVerifier().score(task, "```sql\nSELECT x FROM t LIMIT 1\n```")
    assert result.status is VerifierStatus.UNJUDGEABLE
    assert result.reason == "gt-unordered-limit"


def test_sqlite_query_deadline_interrupts_recursive_cte_and_closes_connection(tmp_path, monkeypatch):
    row = _db_row()
    answer = "```sql\nWITH RECURSIVE forever(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM forever) SELECT sum(x) FROM forever\n```"
    connections = []
    build = scorer._build_sqlite

    def tracked_build(table):
        connection = build(table)
        connections.append(connection)
        return connection

    monkeypatch.setattr(scorer, "_build_sqlite", tracked_build)
    start = time.monotonic()
    assert scorer.score_db_direct(row, answer, timeout_sec=0.02) == (None, False)
    assert time.monotonic() - start < 2
    import sqlite3
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connections[0].execute("SELECT 1")

    task = _task(tmp_path, "db_bench", row)
    verifier = LifelongVerifier()
    monkeypatch.setattr(verifier, "SQL_TIMEOUT_SEC", 0.02)
    result = verifier.score(task, answer)
    assert result.status is VerifierStatus.ERROR
    assert result.reason == "query-timeout" and result.score is None


def test_online_sqlite_deadline_fits_inside_outer_verifier_budget(tmp_path, monkeypatch):
    from ouroboros.core.config import get_settings

    task = _task(tmp_path, "db_bench", _db_row())
    monkeypatch.setattr(get_settings().verifier, "timeout_sec", 0.1)
    calls = []

    def score(row, answer, timeout_sec=None):
        calls.append(timeout_sec)
        return True, True

    monkeypatch.setattr(scorer, "score_db_direct", score)
    assert LifelongVerifier().score(task, "```sql\nSELECT 2\n```").score == 1
    assert 0 < calls[0] < 0.1


def test_md5_dispatch_reuses_existing_scorer(tmp_path, monkeypatch):
    task = _task(tmp_path, "db_bench", {**_db_row(), "answer_info": "{'md5': 'reference-hash'}"})
    verifier = LifelongVerifier()
    backend = object()
    monkeypatch.setattr(verifier, "_backend", lambda kind: (backend, Path("/unused")))
    calls = []

    def score(row, answer, rootfs, sandbox):
        calls.append((row, answer, rootfs, sandbox))
        return True, True, "md5=actual-hash"

    monkeypatch.setattr(scorer, "score_db_md5", score)
    result = verifier.score(task, "```sql\nUPDATE t SET x=2\n```")
    assert result.score == 1
    assert calls[0][3] is backend
    assert calls[0][2] == Path("/unused")
    assert "reference-hash" not in render_for_judge(result)
    assert "actual-hash" not in result.detail


def _os_backend(results, calls):
    class Workspace:
        def __init__(self, rootfs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def run(self, script, timeout):
            calls.append(script)
            return results.pop(0)

    return SimpleNamespace(Workspace=Workspace), Path("/unused")


def _run_result(exit_code=0, timed_out=False):
    return SimpleNamespace(exit_code=exit_code, timed_out=timed_out)


@pytest.mark.parametrize("eval_exit", [0, 1])
def test_os_replays_init_final_script_and_eval_with_existing_scorer(tmp_path, monkeypatch, eval_exit):
    task = _task(tmp_path, "os_interaction", _os_row())
    calls = []
    backend = _os_backend([_run_result(), _run_result(), _run_result(eval_exit)], calls)
    verifier = LifelongVerifier()
    monkeypatch.setattr(verifier, "_backend", lambda kind: backend)
    result = verifier.score(task, "```bash\ntouch /answer\n```")
    assert result.score == float(eval_exit == 0)
    assert calls == ["mkdir -p /input", "touch /answer", "test -f /answer"]


@pytest.mark.parametrize(("results", "reason", "call_count"), [
    ([_run_result(124, True)], "init-timeout", 1),
    ([_run_result(1)], "init-failed(exit=1)", 1),
    ([_run_result(), _run_result(), _run_result(124, True)], "eval-timeout", 3),
])
def test_os_environment_failures_are_errors_without_a_zero_score(tmp_path, monkeypatch, results, reason, call_count):
    task = _task(tmp_path, "os_interaction", _os_row())
    calls = []
    backend = _os_backend(list(results), calls)
    verifier = LifelongVerifier()
    monkeypatch.setattr(verifier, "_backend", lambda kind: backend)
    result = verifier.score(task, "```bash\ntouch /answer\n```")
    assert result.status is VerifierStatus.ERROR
    assert result.reason == reason
    assert result.score is None
    assert len(calls) == call_count


def test_environment_missing_and_unscorable_process_eval_are_distinct(tmp_path, monkeypatch):
    verifier = LifelongVerifier()
    monkeypatch.setattr(verifier, "_backend", lambda kind: (None, None))
    task = _task(tmp_path, "os_interaction", _os_row())
    assert verifier.score(task, "```bash\ntrue\n```").status is VerifierStatus.ERROR
    task = _task(tmp_path / "process", "os_interaction", _os_row("pgrep -f worker"))
    # The existing scorer checks backend availability before task limitations.
    monkeypatch.setattr(verifier, "_backend", lambda kind: (object(), Path("/unused")))
    result = verifier.score(task, "```bash\ntrue\n```")
    assert result.status is VerifierStatus.UNJUDGEABLE
    assert result.reason == "eval-needs-process-state"


def test_missing_fence_is_a_real_failure_without_provisioning(tmp_path, monkeypatch):
    task = _task(tmp_path, "os_interaction", _os_row())
    verifier = LifelongVerifier()

    def unexpected_backend(kind):
        raise AssertionError("missing submission needs no rootfs")

    monkeypatch.setattr(verifier, "_backend", unexpected_backend)
    result = verifier.score(task, "I would create /answer")
    assert result.status is VerifierStatus.SCORED and result.score == 0


def test_maria_rootfs_build_is_serialized_across_online_calls(tmp_path, monkeypatch):
    cache = tmp_path / "maria"
    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(scorer, "_MARIA_ROOTFS_CACHE", str(cache))
    lock = threading.Lock()
    events = []

    @contextmanager
    def file_lock(path):
        with lock:
            events.append("lock")
            yield

    class Workspace:
        def __init__(self, root, clone):
            self.root = root

        def run(self, script, timeout):
            assert lock.locked()
            events.append("build")
            marker = self.root / "usr/sbin/mariadbd"
            marker.parent.mkdir(parents=True)
            marker.touch()
            return _run_result()

    sandbox = SimpleNamespace(file_lock=file_lock, ensure_rootfs=lambda image: base, Workspace=Workspace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda _: scorer.ensure_maria_rootfs(sandbox), range(2)))
    assert paths == [cache, cache]
    assert events.count("lock") == 2 and events.count("build") == 1


def test_patch_enables_terminal_feedback_and_frozen_runs_withhold_the_score():
    from ouroboros.core.config import VerifierConfig
    from ouroboros.core.patch import load_patch_config

    config = load_patch_config(str(Path(__file__).parents[1] / "__init__.py"))["config_overrides"]
    assert config["manager"]["evolution"]["asset_feedback_mode"] == "task_end"
    verifier_config = VerifierConfig(**config["verifier"])
    verifier = LifelongVerifier()
    assert VerifierPolicy.resolve(verifier_config, frozen=False, verifier=verifier).in_loop
    policy = VerifierPolicy.resolve(verifier_config, frozen=True, verifier=verifier)
    assert not policy.in_loop and policy.blocked_reason == "frozen-run-excluded"
