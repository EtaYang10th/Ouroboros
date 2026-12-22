"""Hermetic tests for the AppWorld dataloader.

The dataset is built in ``tmp_path``, so these run without the 198MB download and
without an environment server. ``_resolve_path`` is overridden to point at the
fixture, which is the same seam the lifelong / skills loader tests use.

The test that matters most is the leakage one. AppWorld ships
``ground_truth/answer.json`` and ``ground_truth/evaluation.py`` next to EVERY
task, including ``test_normal`` — verified in the real dataset. Context is
rendered into the prompt, so a loader that read any of it would anchor the agent
invisibly. That is what ``test_ground_truth_never_reaches_the_task`` pins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

_FW = str(Path(__file__).resolve().parents[3])
if _FW not in sys.path:
    sys.path.insert(0, _FW)

from ouroboros.core.task_view import prompt_visible_context  # noqa: E402
from patch.appworld_patch.dataloader.appworld_loader import (  # noqa: E402
    AppWorldLoader,
    _scenario_of,
)


def _mk_task(root: Path, task_id: str, instruction: str, *, with_gt: bool = True):
    """One task package, shaped like the real data/tasks/<id>/."""
    d = root / "data" / "tasks" / task_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "specs.json").write_text(json.dumps({
        "instruction": instruction,
        "supervisor": {
            "first_name": "Ada", "last_name": "Lovelace",
            "email": "ada@example.com", "phone_number": "5550001111",
        },
        "datetime": "2023-05-18T12:00:00",
        "db_version": "0.2.0",
        "canary_string": "appworld:test:canary",
    }), encoding="utf-8")
    (d / "dbs").mkdir(exist_ok=True)
    if with_gt:
        # The answer key, exactly as upstream ships it for every split.
        gt = d / "ground_truth"
        gt.mkdir(exist_ok=True)
        (gt / "answer.json").write_text('"THE-SECRET-ANSWER"', encoding="utf-8")
        (gt / "evaluation.py").write_text(
            "def evaluate(): assert False, 'SECRET-ASSERTION'\n", encoding="utf-8"
        )
        (gt / "metadata.json").write_text(
            json.dumps({"difficulty": 3, "mode": "minimal"}), encoding="utf-8"
        )


def _mk_split(root: Path, split: str, task_ids: list[str]) -> None:
    d = root / "data" / "datasets"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{split}.txt").write_text("\n".join(task_ids) + "\n", encoding="utf-8")


def _loader_for(root: Path, splits: list[str] | None = None) -> AppWorldLoader:
    loader = AppWorldLoader({
        "data_path": "appworld",
        "id_field": "item_id",
        "appworld_splits": splits or ["test_normal"],
    })
    loader._resolve_path = lambda rel: root  # type: ignore[assignment]
    return loader


def test_scenario_is_the_id_without_its_variant_suffix():
    """SGC groups variants, and upstream encodes the group in the id itself.

    Getting this wrong does not fail loudly — it silently turns SGC into TGC,
    because every task would be its own scenario.
    """
    assert _scenario_of("3d9a636_1") == "3d9a636"
    assert _scenario_of("3d9a636_12") == "3d9a636"
    # No underscore: its own scenario, which keeps the metric defined rather
    # than raising on an id shape upstream may add later.
    assert _scenario_of("solo") == "solo"


def test_loads_a_split_and_namespaces_ids(tmp_path):
    _mk_task(tmp_path, "aaa111_1", "Do the first thing.")
    _mk_task(tmp_path, "aaa111_2", "Do the second thing.")
    _mk_task(tmp_path, "bbb222_1", "Do another thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1", "aaa111_2", "bbb222_1"])

    tasks = _loader_for(tmp_path).load()

    assert [t.context["item_id"] for t in tasks] == ["aaa111_1", "aaa111_2", "bbb222_1"]
    assert [t.context["scenario_id"] for t in tasks] == ["aaa111", "aaa111", "bbb222"]
    assert all(t.context["split"] == "test_normal" for t in tasks)
    # The instruction leads the query: the task's own words stay authoritative,
    # and everything the loader adds is appended after it.
    assert tasks[0].query.startswith("Do the first thing.")


def test_ground_truth_never_reaches_the_task(tmp_path):
    """THE test. answer.json / evaluation.py ship with every split upstream.

    Task.context is rendered into the prompt, so any read of that directory would
    hand the agent the answer with nothing in the trajectory to show it happened.
    Asserted on the CONTENT of the fixture's answer key rather than on field
    names, so a future loader that copies the value under some other key still
    fails this.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.", with_gt=True)
    _mk_split(tmp_path, "test_normal", ["aaa111_1"])

    task = _loader_for(tmp_path).load()[0]

    blob = repr(task.context) + task.query
    for secret in ("THE-SECRET-ANSWER", "SECRET-ASSERTION", "answer.json",
                   "evaluation.py", "ground_truth"):
        assert secret not in blob, f"answer key leaked into the task: {secret}"
    # Difficulty lives in metadata.json INSIDE that directory. Tempting for
    # analysis, deliberately not read — the offline scorer gets it from the
    # evaluator's output instead.
    assert "difficulty" not in task.context
    # No ground_truth on the Task either: the anchor is the verifier's score.
    assert task.ground_truth is None


def test_plumbing_is_tool_visible_but_not_prompt_visible(tmp_path):
    """run_id keys the environment lease; it is not something to reason about.

    Both halves are asserted: dropping it from the prompt is worthless if the
    tool also loses it, since the tool cannot find the task's world without it.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1"])

    task = _loader_for(tmp_path).load()[0]
    visible = prompt_visible_context(task.context)

    assert "run_id" not in visible
    assert "appworld_datetime" not in visible
    assert task.context["run_id"], "the tool needs run_id to find its world"
    assert task.context["appworld_datetime"] == "2023-05-18T12:00:00"
    # The supervisor IS prompt-visible: nearly every task needs the identity to
    # log in, and it is four short fields.
    assert visible["supervisor"]["email"] == "ada@example.com"


def test_the_prompt_states_how_the_task_is_delivered(tmp_path):
    """Three things an agent cannot infer, and each one silently scores zero.

    Grading reads database state, the docs must be discovered from inside the
    environment, and the episode must end with complete_task. None of that is in
    the one-line instruction upstream ships.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1"])

    query = _loader_for(tmp_path).load()[0].query

    assert "run_appworld_code" in query
    assert "complete_task" in query
    assert "without currency symbols" in query
    assert "omit the answer" in query
    assert "Simulated date for this task: 2023-05-18." in query
    assert "group membership" in query and "avoid duplicate writes" in query
    assert "api_docs" in query
    contract = _loader_for(tmp_path).load()[0].context["delivery_contract"]
    assert contract["sandbox_tools"] == ["run_appworld_code"]
    # No fence_language / required_paths: there is no artifact to replay and no
    # filesystem path to inspect, so declaring either would make the framework's
    # delivery check look for something that cannot exist.
    assert "fence_language" not in contract
    assert "required_paths" not in contract


def test_the_prompt_carries_no_api_catalogue(tmp_path):
    """457 APIs would be re-billed on every tool-calling turn.

    The Executor resends the whole start_input each turn, so anything in the
    prompt is paid for ~once per turn. Upstream's own ReAct baseline discovers the
    docs from inside the environment for the same reason.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1"])

    task = _loader_for(tmp_path).load()[0]

    # A generous ceiling: the instruction plus two short guidance blocks. A
    # rendered API catalogue would be orders of magnitude past it.
    assert len(task.query) < 4000, "the prompt grew a catalogue"
    assert "response_schemas" not in task.query


def test_a_missing_split_file_is_a_warning_not_a_crash(tmp_path):
    """A partially downloaded dataset should still run what it has.

    test_challenge is the biggest split and the likeliest to be absent; aborting
    the run over it would waste a working test_normal.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1"])

    tasks = _loader_for(tmp_path, ["test_normal", "test_challenge"]).load()

    assert [t.context["item_id"] for t in tasks] == ["aaa111_1"]


def test_an_id_listed_without_a_task_package_is_skipped(tmp_path):
    """A dangling id must not become a Task with no instruction.

    It would run, produce nothing, and be scored — which reads as an agent
    failure instead of a data problem.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "test_normal", ["aaa111_1", "ghost_9"])

    tasks = _loader_for(tmp_path).load()

    assert [t.context["item_id"] for t in tasks] == ["aaa111_1"]


def test_an_id_in_two_configured_splits_yields_one_task(tmp_path):
    """A duplicate would collide on BOTH the trajectory file and the env lease.

    Two Tasks with the same item_id would fight over one world, so the second
    would reset the first's environment mid-run.
    """
    _mk_task(tmp_path, "aaa111_1", "Do the thing.")
    _mk_split(tmp_path, "train", ["aaa111_1"])
    _mk_split(tmp_path, "dev", ["aaa111_1"])

    tasks = _loader_for(tmp_path, ["train", "dev"]).load()

    assert len(tasks) == 1
    assert tasks[0].context["split"] == "train"


def test_a_missing_data_root_raises(tmp_path):
    """Loud, with the command that fixes it: silence here means an empty run."""
    loader = _loader_for(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="appworld download data"):
        loader.load()


def test_item_retrieval_and_reproducible_sampling(tmp_path):
    """--item works off the upstream id, and --random --seed is reproducible."""
    ids = [f"s{i}_1" for i in range(6)]
    for tid in ids:
        _mk_task(tmp_path, tid, f"Task {tid}.")
    _mk_split(tmp_path, "test_normal", ids)

    loader = _loader_for(tmp_path)
    tasks = loader.load()
    assert loader.supports_item_retrieval(tasks) == "item_id"
    picked, missing = loader.filter_by_items(tasks, ["s3_1", "s0_1", "nope_1"])
    assert [t.context["item_id"] for t in picked] == ["s3_1", "s0_1"]
    assert missing == ["nope_1"]

    loader.set_sample_seed(42)
    first = [t.context["item_id"] for t in loader.load(limit=3, random=True)]
    second = [t.context["item_id"] for t in loader.load(limit=3, random=True)]
    assert first == second


def test_the_loader_declares_the_tool_it_cannot_work_without():
    """run_eval's preflight reads this and refuses to start with a dead pool.

    Without the declaration a dead server pool is a warning, and all 168 tasks
    fail one by one while writing "the environment is broken" into the memory
    pool.
    """
    assert AppWorldLoader.required_tools == ("run_appworld_code",)

