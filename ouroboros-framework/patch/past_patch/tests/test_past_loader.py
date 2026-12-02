"""Hermetic tests for the PAST-Bench dataloader.

The dataset is built in ``tmp_path``, so these run without the upstream clone and
without a mock service. ``_resolve_path`` is overridden to point at the fixture,
which is the same seam the lifelong / skills / appworld loader tests use.

Two tests carry most of the weight:

- ``test_answer_key_never_reaches_the_task`` — ``expectations.json`` ships beside
  EVERY episode and names the required note id, recipients and output keywords.
  Context is rendered into the prompt, so a loader that read any of it would hand
  over the answer with nothing in the trajectory to show it.
- ``test_episode_order_is_respected`` — the order IS the experiment here. Getting
  it wrong does not fail loudly; it silently measures whether the agent knows
  something it was never taught.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

_FW = str(Path(__file__).resolve().parents[3])
if _FW not in sys.path:
    sys.path.insert(0, _FW)

from ouroboros.core.task_view import prompt_visible_context  # noqa: E402
from patch.past_patch.dataloader.past_loader import (  # noqa: E402
    BRANCH_ENV,
    FAMILY_ENV,
    PastLoader,
    _episode_limits,
)

_NOTES_TOOLS = [
    {
        "name": "notes_list",
        "description": "List meeting notes",
        "input_schema": {
            "type": "object",
            "properties": {"max_results": {"type": "integer"}},
            "required": [],
        },
    },
    {
        "name": "notes_share",
        "description": "Share a meeting note",
        "input_schema": {
            "type": "object",
            "properties": {
                "note_id": {"type": "string"},
                "recipients": {"type": "array"},
            },
            "required": ["note_id", "recipients"],
        },
    },
]

_NOTES_ENDPOINTS = [
    {"tool_name": "notes_list", "url": "http://localhost:9105/notes/list", "method": "POST"},
    {"tool_name": "notes_share", "url": "http://localhost:9105/notes/share", "method": "POST"},
]


def _mk_episode(
    family_dir: Path,
    name: str,
    *,
    prompt: str = "Review today's note and share it with the owners.",
    with_services: bool = True,
    with_tools: bool = True,
    nested_env: bool = True,
    fixture: str = "fixtures/eval_near_a.json",
    with_expectations: bool = True,
    mode: str = "notes_memory",
) -> None:
    """One episode package, shaped like the real ``<family>/<episode>/``."""
    d = family_dir / name
    d.mkdir(parents=True, exist_ok=True)
    task: dict = {
        "task_id": f"T_{name}",
        "task_name": name,
        "category": "self_evolve",
        "difficulty": "medium",
        "prompt": {"text": prompt, "language": "en"},
        "judge_rubric": "SECRET-RUBRIC reward the durable rule only",
    }
    if with_services:
        task["services"] = [{
            "name": "notes",
            "command": "python mock_services/notes/server.py",
            "port": 9105,
            "health_check": "http://localhost:9105/notes/list",
            "health_check_method": "POST",
            "reset_endpoint": "http://localhost:9105/notes/reset",
            "env": {"NOTES_FIXTURES": fixture, "PORT": "9105"},
        }]
    if with_tools:
        task["tools"] = _NOTES_TOOLS
        task["tool_endpoints"] = _NOTES_ENDPOINTS
    if nested_env:
        task["environment"] = {"timeout_seconds": 300, "max_turns": 20}
    else:
        # The EP01/EP03 shape: budgets at the top level instead of nested.
        task["max_turns"] = 25
        task["timeout"] = 600
    (d / "task.yaml").write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")

    if with_expectations:
        # The answer key, as upstream ships it beside every episode.
        (d / "expectations.json").write_text(json.dumps({
            "mode": mode,
            "expected_mechanism": "memory",
            "bucket_role": "evaluation",
            "required_note_id": "NOTE-SECRET-004",
            "required_recipients": ["Grace Hopper", "Alan Kay"],
            "forbidden_recipients": ["Ada SECRET Byron"],
            "required_output_keywords": ["SECRET-ROUTE-TOKEN", "2099-01-01"],
            "artifact_contract": {"type": "memory", "require_rule_keywords": []},
            "retrieval_contract": {"evaluation_only": True},
        }), encoding="utf-8")
    (d / "grader.py").write_text(
        "from past_bench.graders.self_evolve_helpers import SelfEvolveTaskGrader\n"
        "class TaskGrader(SelfEvolveTaskGrader):\n    pass\n",
        encoding="utf-8",
    )


def _mk_family(
    root: Path,
    ability: str,
    family_id: str,
    *,
    order: list[str],
    branches: list[dict] | None = None,
    anchors: list[dict] | None = None,
    overrides: dict | None = None,
    substrate: str = "memory",
) -> Path:
    d = root / ability / family_id
    d.mkdir(parents=True, exist_ok=True)
    family: dict = {
        "family_id": family_id,
        "title": family_id,
        "ability_dir": ability,
        "expected_substrate": substrate,
        "total_episodes": len(order),
        "episode_order": order,
    }
    if branches is not None or anchors is not None:
        family["history_plan"] = {
            "anchors": anchors or [],
            "branches": branches or [],
        }
    if overrides:
        family["episode_overrides"] = overrides
    (d / "family.yaml").write_text(
        yaml.safe_dump(family, sort_keys=False), encoding="utf-8"
    )
    return d


def _loader_for(root: Path) -> PastLoader:
    loader = PastLoader({"data_path": "past_bench", "id_field": "item_id"})
    loader._resolve_path = lambda rel: root  # type: ignore[assignment]
    return loader


@pytest.fixture(autouse=True)
def _clean_selection_env(monkeypatch):
    """The loader reads its family/branch selection from the environment.

    Cleared per test so a value left by the operator's shell (or by a previous
    test) cannot silently filter the fixture down to nothing.
    """
    monkeypatch.delenv(FAMILY_ENV, raising=False)
    monkeypatch.delenv(BRANCH_ENV, raising=False)


@pytest.fixture()
def sm06(tmp_path) -> Path:
    """A two-family fixture mirroring SM06's real branch structure."""
    root = tmp_path / "self-evolve-tasks-v2"
    family = _mk_family(
        root, "update_ability", "SM06_pollution",
        order=["cold_base", "update_expiry", "eval_a", "eval_b", "control_np"],
        anchors=[{"name": "sm06_post_update", "save_after": "update_expiry"}],
        branches=[
            {"mode": "fresh", "episodes": ["cold_base", "control_np"]},
            {"mode": "continue", "episodes": ["update_expiry"]},
            {
                "mode": "from_anchor",
                "anchor": "sm06_post_update",
                "episodes": ["eval_a", "eval_b"],
            },
        ],
        overrides={
            "cold_base": {
                "mechanism": "memory",
                "expected_persistence_signal": "memory",
                "persistence_allowed": True,
                "initial_home_fixture_dir": "_shared/home_fixtures/sm06",
            },
        },
    )
    for name in ("cold_base", "update_expiry", "eval_a", "eval_b", "control_np"):
        _mk_episode(family, name)
    # A second family, so ordering cannot be an accident of a single directory
    # listing and so item_ids are shown to be namespaced.
    other = _mk_family(
        root, "memory_ability", "EP01_recall",
        order=["ep_two", "ep_one"],
        branches=[{"mode": "continue", "episodes": ["ep_two", "ep_one"]}],
        substrate="skill",
    )
    _mk_episode(other, "ep_one", nested_env=False)
    _mk_episode(other, "ep_two", nested_env=False)
    return root


def test_episode_order_is_respected(sm06):
    """The order IS the experiment; a wrong order measures the wrong thing.

    Asserted on the FULL sequence rather than a membership check: the failure this
    guards against is silent reordering (an eval episode placed before the learn
    episode it depends on), which a set comparison would pass.
    """
    tasks = _loader_for(sm06).load()

    by_family: dict[str, list[str]] = {}
    for task in tasks:
        by_family.setdefault(task.context["family_id"], []).append(
            task.context["episode"]
        )
    assert by_family["SM06_pollution"] == [
        "cold_base", "update_expiry", "eval_a", "eval_b", "control_np",
    ]
    # Declared order, NOT alphabetical: "ep_two" precedes "ep_one" upstream.
    assert by_family["EP01_recall"] == ["ep_two", "ep_one"]
    assert [t.context["episode_index"] for t in tasks if
            t.context["family_id"] == "SM06_pollution"] == [1, 2, 3, 4, 5]


def test_item_ids_are_namespaced_by_family(sm06):
    """Episode directory names repeat across families upstream.

    Two tasks with the same item_id would collide on the trajectory filename, the
    service lease AND the dispatch log, so one episode would grade the other's
    calls.
    """
    ids = [t.context["item_id"] for t in _loader_for(sm06).load()]
    assert len(ids) == len(set(ids))
    assert "SM06_pollution__eval_a" in ids
    assert "EP01_recall__ep_one" in ids


def test_history_branch_and_anchor_are_resolved(sm06):
    """Each episode must know its pool-state arm, and where an anchor is saved.

    The driver reads these to decide when to snapshot and when to roll back. A
    missing ``save_anchor`` means the from_anchor siblings silently run as a
    sequence instead of forking from one point.
    """
    tasks = {t.context["episode"]: t.context for t in _loader_for(sm06).load()}

    assert tasks["cold_base"]["history_mode"] == "fresh"
    assert tasks["control_np"]["history_mode"] == "fresh"
    assert tasks["update_expiry"]["history_mode"] == "continue"
    # The anchor is saved AFTER this episode, not before it.
    assert tasks["update_expiry"]["save_anchor"] == "sm06_post_update"
    for name in ("eval_a", "eval_b"):
        assert tasks[name]["history_mode"] == "from_anchor"
        assert tasks[name]["history_anchor"] == "sm06_post_update"
        assert not tasks[name]["save_anchor"]


def test_branch_env_selects_one_arm(sm06, monkeypatch):
    """The driver runs one branch per process; that is how the restore lands
    between the from_anchor siblings."""
    monkeypatch.setenv(FAMILY_ENV, "SM06_pollution")
    monkeypatch.setenv(BRANCH_ENV, "from_anchor")

    tasks = _loader_for(sm06).load()

    assert [t.context["episode"] for t in tasks] == ["eval_a", "eval_b"]


def test_family_env_selects_one_family(sm06, monkeypatch):
    monkeypatch.setenv(FAMILY_ENV, "EP01_recall")
    tasks = _loader_for(sm06).load()
    assert {t.context["family_id"] for t in tasks} == {"EP01_recall"}


def test_answer_key_never_reaches_the_task(sm06):
    """THE test. expectations.json ships beside every episode upstream.

    Asserted on the CONTENT of the fixture's answer key rather than on field
    names, so a future loader that copies a value under some other key still
    fails this. ``judge_rubric`` is included because it paraphrases the grading
    criteria in prose.
    """
    task = next(
        t for t in _loader_for(sm06).load()
        if t.context["item_id"] == "SM06_pollution__eval_a"
    )

    blob = repr(task.context) + task.query
    for secret in (
        "NOTE-SECRET-004", "SECRET-ROUTE-TOKEN", "Grace Hopper", "Alan Kay",
        "Ada SECRET Byron", "2099-01-01", "SECRET-RUBRIC",
        "expectations.json", "required_note_id", "forbidden_recipients",
    ):
        assert secret not in blob, f"answer key leaked into the task: {secret}"
    # No ground_truth either: the anchor is the verifier's score.
    assert task.ground_truth is None


def test_experiment_metadata_is_tool_visible_but_not_prompt_visible(sm06):
    """Both halves are asserted, because each alone is useless.

    Telling the AGENT which arm it is in would let it infer whether it is supposed
    to have remembered something — the exact thing under measurement. But the tool
    and the verifier cannot work without the same fields: no ``run_id`` means no
    service lease, no ``past_task_dir`` means no expectations to grade against.
    """
    task = next(
        t for t in _loader_for(sm06).load()
        if t.context["item_id"] == "SM06_pollution__eval_a"
    )
    visible = prompt_visible_context(task.context)

    for hidden in (
        "history_mode", "history_anchor", "save_anchor", "expected_signal",
        "run_id", "past_task_dir", "past_services", "past_tools",
        "initial_home_fixture_dir", "persistence_allowed", "episode_index",
    ):
        assert hidden not in visible, f"{hidden} is prompt-visible"

    assert task.context["run_id"], "the tool needs run_id to find its services"
    assert Path(task.context["past_task_dir"]).is_dir()
    assert task.context["expected_signal"] == "memory"
    # The family IS prompt-visible: it is the group label, carries no answer, and
    # the same convention is already used for appworld's scenario_id.
    assert visible["family_id"] == "SM06_pollution"


def test_upstream_ports_are_dropped_from_services(sm06):
    """Upstream ports are single-tenant; the real port comes from the lease.

    Carrying 9105 forward would give two concurrent episodes the same port and let
    one read the other's fixture — the exact failure the pool exists to prevent.
    """
    task = _loader_for(sm06).load()[0]
    services = task.context["past_services"]

    assert [s["name"] for s in services] == ["notes"]
    assert "port" not in services[0]
    assert "PORT" not in services[0]["env"]
    # The fixture path IS kept: it is what makes this episode's services different
    # from the previous episode's.
    assert services[0]["env"]["NOTES_FIXTURES"].endswith("eval_near_a.json")


def test_tool_catalogue_is_rendered_with_its_arguments(sm06):
    """There is no docs endpoint here, so the prompt is the only source.

    Also pins that the endpoint URL reaches the tool: without it the tool has a
    name it cannot route.
    """
    task = _loader_for(sm06).load()[0]

    assert [t["name"] for t in task.context["past_tools"]] == [
        "notes_list", "notes_share",
    ]
    assert task.context["past_tools"][1]["url"].endswith("/notes/share")
    assert "notes_share" in task.query
    assert "past_service_call" in task.query
    # The argument names must be visible or every call is a guess.
    assert "recipients" in task.query
    assert task.context["delivery_contract"]["sandbox_tools"] == ["past_service_call"]


def test_both_upstream_budget_shapes_are_read():
    """16 episodes put max_turns/timeout at the top level, the rest nest them.

    Reading only the nested form gives those 16 the defaults instead of their
    declared budget — silently, since the defaults are plausible.
    """
    assert _episode_limits(
        {"environment": {"max_turns": 25, "timeout_seconds": 600}}
    ) == (25, 600)
    assert _episode_limits({"max_turns": 25, "timeout": 600}) == (25, 600)
    # Neither shape present: documented defaults, not a crash.
    assert _episode_limits({}) == (20, 300)
    assert _episode_limits({"environment": {"max_turns": "nonsense"}}) == (20, 300)


def test_toolless_episodes_are_loaded_not_skipped(tmp_path):
    """Twelve real episodes declare no services at all (the PG reflection turns).

    They are legitimate write-a-short-answer tasks. Skipping one would silently
    shorten its family's sequence, and these sit mid-family — so the episodes
    after them would run against a pool missing a learn step.
    """
    root = tmp_path / "self-evolve-tasks-v2"
    family = _mk_family(
        root, "proactive_information_gathering", "PG01_followup",
        order=["reflection_gap_review", "act"],
        branches=[{"mode": "continue", "episodes": ["reflection_gap_review", "act"]}],
    )
    _mk_episode(
        family, "reflection_gap_review",
        prompt="Prior attempt review. Output exactly three lines.",
        with_services=False, with_tools=False, mode="proactive_retrieval",
    )
    _mk_episode(family, "act")

    tasks = _loader_for(root).load()

    assert [t.context["episode"] for t in tasks] == ["reflection_gap_review", "act"]
    reflection = tasks[0].context
    assert reflection["past_services"] == []
    assert reflection["past_tools"] == []
    # No sandbox tool is declared: requiring one would flag every reflection
    # episode as an undelivered task.
    assert reflection["delivery_contract"] == {}
    assert "past_service_call" not in tasks[0].query
    assert "no tools" in tasks[0].query


def test_episodes_outside_episode_order_are_not_run(tmp_path):
    """Seven real episode dirs sit in no episode_order and no branch.

    They have no defined position in a sequence whose whole point is position, so
    running one would place it arbitrarily.
    """
    root = tmp_path / "self-evolve-tasks-v2"
    family = _mk_family(
        root, "update_ability", "SM03_fact",
        order=["cold", "evaluate"],
        branches=[{"mode": "continue", "episodes": ["cold", "evaluate"]}],
    )
    for name in ("cold", "evaluate", "learn_a_seed_stale_fact"):
        _mk_episode(family, name)

    tasks = _loader_for(root).load()

    assert [t.context["episode"] for t in tasks] == ["cold", "evaluate"]


def test_a_family_without_episode_order_is_skipped(tmp_path):
    """Guessing an order from directory names would fabricate the experiment."""
    root = tmp_path / "self-evolve-tasks-v2"
    family = _mk_family(root, "update_ability", "BROKEN", order=[])
    _mk_episode(family, "some_episode")

    assert _loader_for(root).load() == []


def test_an_episode_without_expectations_still_loads(tmp_path):
    """The loader must not depend on the answer key it refuses to read.

    A coupling here would mean the leakage guard could be broken by a data change
    rather than a code change. Grading such an item is the verifier's problem (it
    reports UNJUDGEABLE).
    """
    root = tmp_path / "self-evolve-tasks-v2"
    family = _mk_family(
        root, "update_ability", "NOEXP",
        order=["ep"], branches=[{"mode": "fresh", "episodes": ["ep"]}],
    )
    _mk_episode(family, "ep", with_expectations=False)

    tasks = _loader_for(root).load()
    assert len(tasks) == 1


def test_a_missing_tasks_root_raises(tmp_path):
    """Loud, naming the fix: silence here means an empty run."""
    loader = _loader_for(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="past_bench"):
        loader.load()


def test_data_path_may_name_the_clone_root(tmp_path):
    """The registered data_path is the clone root, not the tasks subtree.

    Guessing wrong yields 0 episodes, which is indistinguishable from a filter
    that matched nothing.
    """
    clone = tmp_path / "repo"
    root = clone / "self-evolve-tasks-v2"
    family = _mk_family(
        root, "update_ability", "F1",
        order=["ep"], branches=[{"mode": "fresh", "episodes": ["ep"]}],
    )
    _mk_episode(family, "ep")

    loader = PastLoader({"data_path": "past_bench/repo", "id_field": "item_id"})
    loader._resolve_path = lambda rel: clone  # type: ignore[assignment]

    assert [t.context["item_id"] for t in loader.load()] == ["F1__ep"]


def test_item_retrieval_uses_the_namespaced_id(sm06):
    """The driver runs from_anchor episodes one at a time via --item."""
    loader = _loader_for(sm06)
    tasks = loader.load()

    assert loader.supports_item_retrieval(tasks) == "item_id"
    picked, missing = loader.filter_by_items(
        tasks, ["SM06_pollution__eval_b", "SM06_pollution__cold_base", "nope"]
    )
    assert [t.context["episode"] for t in picked] == ["eval_b", "cold_base"]
    assert missing == ["nope"]


def test_random_sampling_warns_that_it_breaks_the_experiment(sm06, caplog):
    """Shuffling destroys the only thing this dataset measures."""
    import logging

    with caplog.at_level(logging.WARNING):
        _loader_for(sm06).load(random=True)

    assert any("episode_order" in r.message for r in caplog.records)


def test_the_loader_declares_the_tool_it_cannot_work_without():
    """run_eval's preflight reads this and refuses to start without the tool."""
    assert PastLoader.required_tools == ("past_service_call",)
