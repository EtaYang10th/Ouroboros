"""Hermetic tests for the SkillFlow dataloader and its task-package shim.

The dataset is built in ``tmp_path`` (the real one is 1.6GB) and ``_resolve_path``
is overridden to point at the fixture — the same seam the appworld / lifelong /
skills loader tests use. Nothing here builds a container.

The three properties worth pinning, in order of what they cost when broken:

1. LEAKAGE. ``tests/`` holds the ORACLE OUTPUT FILE the suite diffs the agent's
   deliverable against, and ``solution/solve.sh`` is a complete solution. Context
   is rendered into the prompt, so a loader that exposed either path would hand
   over the answer with nothing in the trajectory to show it. Asserted on the
   fixture's secret CONTENT, not on field names, so a future loader that copies the
   value under a different key still fails.
2. FAMILY ORDER AND COMPLETENESS. The order IS the experiment, and a family that
   ranks 8 tasks but ships 7 must not quietly become a 7-task family: the rung the
   skill would have transferred FROM is the one missing. One family really did
   arrive in that state during the download.
3. THE FROM REWRITE. Every upstream Dockerfile names an unpublished base image, so
   the rewrite has to happen before the rootfs cache key is computed, be stable
   across processes (or every run rebuilds), and never write through to the
   dataset (the mirror is hardlinks).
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
from patch.skillflow_patch import taskpkg  # noqa: E402
from patch.skillflow_patch.dataloader import skillflow_loader as sfl  # noqa: E402

#: What must never appear in a prompt. Written into the fixture's tests/ and
#: solution/, i.e. exactly where upstream keeps its answer key.
ORACLE_SECRET = "ORACLE-CELL-VALUE-42"
SOLUTION_SECRET = "SOLVE-SH-REFERENCE-STEPS"

_UPSTREAM_BASE = "skillevlove/harbor-cli-openhands:ubuntu24.04"


def _mk_task(root: Path, family: str, name: str, *, instruction: str | None = None,
             agent_timeout: float = 1800.0, verifier_timeout: float = 600.0,
             payload: str = "input-bytes") -> Path:
    """One task package, shaped like the real <family>/<task>/."""
    d = root / family / name
    (d / "environment" / "workspace" / "dataset").mkdir(parents=True, exist_ok=True)
    (d / "environment" / "Dockerfile").write_text(
        f"FROM {_UPSTREAM_BASE}\n"
        "ENV DEBIAN_FRONTEND=noninteractive\n"
        'ENV PATH="/opt/venv/bin:$PATH"\n'
        "COPY workspace /app/workspace\n"
        "WORKDIR /app/workspace\n",
        encoding="utf-8",
    )
    (d / "environment" / "workspace" / "dataset" / "in.csv").write_text(
        payload, encoding="utf-8")
    (d / "instruction.md").write_text(
        instruction if instruction is not None else
        f"Read /app/workspace/dataset/in.csv and write /app/workspace/{name}.xlsx.\n",
        encoding="utf-8",
    )
    (d / "task.toml").write_text(
        "version = \"1.0\"\n\n"
        "[metadata]\n"
        "difficulty = \"hard\"\ncategory = \"data extraction\"\n\n"
        f"[verifier]\ntimeout_sec = {verifier_timeout}\n\n"
        f"[agent]\ntimeout_sec = {agent_timeout}\n\n"
        "[environment]\nbuild_timeout_sec = 600.0\n",
        encoding="utf-8",
    )
    # The answer key, exactly where upstream keeps it.
    (d / "tests").mkdir(exist_ok=True)
    (d / "tests" / "test.sh").write_text("#!/bin/bash\necho 1 > reward.txt\n",
                                         encoding="utf-8")
    (d / "tests" / "expected_oracle.xlsx").write_text(ORACLE_SECRET, encoding="utf-8")
    (d / "solution").mkdir(exist_ok=True)
    (d / "solution" / "solve.sh").write_text(
        f"#!/bin/bash\n# {SOLUTION_SECRET}\n", encoding="utf-8")
    return d


def _mk_family(root: Path, family: str, names: list[str],
               ranking: list[str] | None = None, **kwargs) -> None:
    for name in names:
        _mk_task(root, family, name, **kwargs)
    (root / family).mkdir(parents=True, exist_ok=True)
    (root / family / taskpkg.RANKING_FILE).write_text(
        json.dumps(ranking if ranking is not None else names), encoding="utf-8")


def _loader_for(root: Path, shim_root: Path, families: str = "",
                monkeypatch=None) -> sfl.SkillFlowLoader:
    """A loader reading ``root``, mirroring build contexts into ``shim_root``."""
    if monkeypatch is not None:
        monkeypatch.setenv(taskpkg.SHIM_DIR_ENV, str(shim_root))
        monkeypatch.setenv(sfl.FAMILY_ENV, families)
        monkeypatch.setenv(sfl.RUN_ID_ENV, "test-run")
    loader = sfl.SkillFlowLoader({
        "data_path": "skillflow", "id_field": "item_id",
    })
    loader._resolve_path = lambda rel: root  # type: ignore[assignment]
    return loader


@pytest.fixture(autouse=True)
def _fresh_run_id():
    """The run id is cached per process; a leaked one crosses tests."""
    sfl._RUN_ID_CACHE = ""
    yield
    sfl._RUN_ID_CACHE = ""


# ── the leakage test ─────────────────────────────────────────────────────────

def test_the_answer_key_never_reaches_the_prompt(tmp_path, monkeypatch):
    """THE test. tests/ ships the oracle OUTPUT the suite compares against.

    Every SkillFlow task's grading is "open the agent's file, open the oracle's
    file, diff the cells", and both live inside the source package. So the package
    path is the answer key, and Task.context is rendered into the prompt.

    Asserted on the fixture's secret content as well as on the path fragments, so a
    loader that read a file rather than naming its directory also fails.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy", "hard"])
    loader = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                         monkeypatch=monkeypatch)

    task = loader.load()[0]
    visible = prompt_visible_context(task.context)
    blob = repr(visible) + task.query

    for secret in (ORACLE_SECRET, SOLUTION_SECRET, "expected_oracle.xlsx",
                   "solve.sh", "/tests", "/solution"):
        assert secret not in blob, f"answer key leaked into the prompt: {secret}"
    # The source package path itself is the door to both, so it must be tool-only.
    assert "source_dir" not in visible
    assert str(tmp_path / "tasks" / "Fam") not in blob
    # No ground_truth either: the anchor is the task's own pytest suite.
    assert task.ground_truth is None


def test_plumbing_is_tool_visible_but_not_prompt_visible(tmp_path, monkeypatch):
    """Both halves matter: dropping a key from the prompt is worthless if the tool
    also loses it, and the tool cannot find the environment without task_dir."""
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]
    visible = prompt_visible_context(task.context)

    for hidden in ("task_dir", "source_dir", "run_id", "agent_timeout_sec",
                   "verifier_timeout_sec"):
        assert hidden not in visible, f"{hidden} is plumbing, not prompt material"
    assert task.context["run_id"], "the tool needs run_id to key the workspace"
    assert Path(task.context["task_dir"]).is_dir()
    assert task.context["agent_timeout_sec"] == 1800.0
    assert task.context["verifier_timeout_sec"] == 600.0
    # The family IS prompt-visible: the agent is not told the difficulty order,
    # only that sibling variants exist, which is what makes reusing an
    # accumulated skill a sensible thing to consider.
    assert visible["group_key"] == "Fam"
    assert visible["difficulty"] == "hard"


# ── family order and completeness ────────────────────────────────────────────

def test_tasks_come_out_in_the_family_ranking_order(tmp_path, monkeypatch):
    """Ranking order, not alphabetical or filesystem order.

    Broken silently: the tasks all still run, so the run looks fine and only the
    conclusion ("skills did not transfer") is wrong.
    """
    names = ["zzz_easiest", "aaa_middle", "mmm_hardest"]
    _mk_family(tmp_path / "tasks", "Fam", names, ranking=names)

    tasks = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                        monkeypatch=monkeypatch).load()

    assert [t.context["item_id"] for t in tasks] == [f"Fam__{n}" for n in names]
    assert [t.context["family_rank"] for t in tasks] == [0, 1, 2]
    assert all(t.context["family_size"] == 3 for t in tasks)


def test_a_ranked_task_with_no_directory_is_refused(tmp_path, monkeypatch):
    """A family that ranks 3 and ships 2 must NOT become a 2-task family.

    This exact shape occurred: one family's ranking file downloaded while all 8 of
    its task directories did not, so a family-count check called it complete.
    Emitting the present subset would run a difficulty sequence with a hole in it —
    the rung the skill was supposed to transfer FROM.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy", "hard"],
               ranking=["easy", "ghost", "hard"])
    loader = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                         monkeypatch=monkeypatch)

    with pytest.raises(FileNotFoundError, match="ghost"):
        loader.load()

    # Opt-in escape hatch for re-measuring while a download is repaired.
    monkeypatch.setenv(sfl.ALLOW_INCOMPLETE_ENV, "1")
    tasks = loader.load()
    assert [t.context["item_id"] for t in tasks] == ["Fam__easy", "Fam__hard"]


def test_an_unranked_directory_is_not_loaded(tmp_path, monkeypatch):
    """Upstream leaves a jobs/ log dir and some unranked packages beside the tasks.

    An unranked task has no defined position in a difficulty sequence, so running
    it would insert an item at an arbitrary rung.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy", "hard"], ranking=["easy", "hard"])
    _mk_task(tmp_path / "tasks", "Fam", "harbor_extra_99")
    (tmp_path / "tasks" / "Fam" / "jobs" / "2026-03-25__10-03-10").mkdir(parents=True)

    tasks = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                        monkeypatch=monkeypatch).load()

    assert [t.context["item_id"] for t in tasks] == ["Fam__easy", "Fam__hard"]


def test_a_family_without_a_ranking_file_raises(tmp_path, monkeypatch):
    """That file IS the protocol; guessing an order would fabricate the experiment."""
    _mk_task(tmp_path / "tasks", "Fam", "easy")
    loader = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                         monkeypatch=monkeypatch)
    # No ranking file => not a family, so it is not even selected.
    assert loader.load() == []

    # Present but unreadable is the loud case.
    (tmp_path / "tasks" / "Fam" / taskpkg.RANKING_FILE).write_text(
        "not json", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=taskpkg.RANKING_FILE):
        _loader_for(tmp_path / "tasks", tmp_path / "shim",
                    monkeypatch=monkeypatch).load()


def test_item_ids_are_family_scoped(tmp_path, monkeypatch):
    """Task names repeat across families upstream (several harbor_gdpval_*).

    Unscoped ids would have two tasks share a rootfs cache entry, a workspace and
    a trajectory file — i.e. grade each other's artifact.
    """
    _mk_family(tmp_path / "tasks", "AFam", ["harbor_gdpval_20"])
    _mk_family(tmp_path / "tasks", "BFam", ["harbor_gdpval_20"])

    tasks = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                        monkeypatch=monkeypatch).load()

    ids = [t.context["item_id"] for t in tasks]
    assert ids == ["AFam__harbor_gdpval_20", "BFam__harbor_gdpval_20"]
    assert len(set(ids)) == 2
    assert taskpkg.split_item_id(ids[0]) == ("AFam", "harbor_gdpval_20")


def test_the_family_env_var_selects_one_family(tmp_path, monkeypatch):
    """How the driver gets family-level parallelism without --shards."""
    _mk_family(tmp_path / "tasks", "AFam", ["a1", "a2"])
    _mk_family(tmp_path / "tasks", "BFam", ["b1"])

    tasks = _loader_for(tmp_path / "tasks", tmp_path / "shim", "BFam",
                        monkeypatch=monkeypatch).load()
    assert [t.context["item_id"] for t in tasks] == ["BFam__b1"]

    monkeypatch.setenv(sfl.FAMILY_ENV, "NoSuchFamily")
    with pytest.raises(FileNotFoundError, match="NoSuchFamily"):
        _loader_for(tmp_path / "tasks", tmp_path / "shim").load()


# ── the FROM rewrite / shim ──────────────────────────────────────────────────

def test_the_unpublished_base_image_is_rewritten(tmp_path, monkeypatch):
    """SkillFlow's declared base does not exist (registry 401, Hub API 404).

    It only preinstalls vendor coding CLIs, which this agent does not need, so the
    FROM is rewritten to a base the rootless backend supports. It must NOT be added
    to taskenv.SUPPORTED_BASES — that would turn an infra-skip into a build that
    fails halfway through a pull.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]

    built = Path(task.context["task_dir"]) / "environment" / "Dockerfile"
    text = built.read_text(encoding="utf-8")
    assert text.startswith(f"FROM {taskpkg.SHIM_BASE_IMAGE}\n")
    assert _UPSTREAM_BASE not in text
    # Everything else survives verbatim — the rest of the Dockerfile IS the task.
    assert 'ENV PATH="/opt/venv/bin:$PATH"' in text
    assert "COPY workspace /app/workspace" in text
    assert "WORKDIR /app/workspace" in text

    from ouroboros.core import taskenv

    assert _UPSTREAM_BASE not in taskenv.SUPPORTED_BASES
    assert taskpkg.SHIM_BASE_IMAGE in taskenv.SUPPORTED_BASES


def test_the_rewrite_does_not_touch_the_dataset(tmp_path, monkeypatch):
    """The mirror is hardlinks, so a careless write would edit the source tree.

    ensure_shim unlinks the Dockerfile before rewriting it for exactly this
    reason; without that the dataset's own file changes and every later digest
    (and the upstream checkout) is silently different.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    source_df = tmp_path / "tasks" / "Fam" / "easy" / "environment" / "Dockerfile"
    before = source_df.read_text(encoding="utf-8")

    _loader_for(tmp_path / "tasks", tmp_path / "shim", monkeypatch=monkeypatch).load()

    assert source_df.read_text(encoding="utf-8") == before
    assert _UPSTREAM_BASE in source_df.read_text(encoding="utf-8")


def test_the_shim_holds_no_tests_or_solution(tmp_path, monkeypatch):
    """The build context is what the agent's container is made of.

    If tests/ were mirrored into it, the oracle output file would be INSIDE the
    environment the agent can read — which is upstream's held-out material and the
    only thing standing between a hard task and a trivial one.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]

    shim = Path(task.context["task_dir"])
    assert not (shim / "tests").exists()
    assert not (shim / "solution").exists()
    blob = "".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in shim.rglob("*") if p.is_file()
    )
    assert ORACLE_SECRET not in blob
    assert SOLUTION_SECRET not in blob


def test_the_shim_is_stable_across_loads_but_follows_an_edit(tmp_path, monkeypatch):
    """Stability is a CACHE-HIT requirement, not a nicety.

    taskenv.context_digest hashes the build context to key the built rootfs, so a
    mirror whose bytes move between processes rebuilds a multi-GB rootfs on every
    run. An edited source package must still be picked up, or a fixed task would be
    graded against a stale container.
    """
    from ouroboros.core import taskenv

    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    source = tmp_path / "tasks" / "Fam" / "easy"

    env_dir, err = taskpkg.ensure_shim(source, "Fam__easy", tmp_path / "shim")
    assert err == "" and env_dir is not None
    first = taskenv.context_digest(env_dir)

    again, _ = taskpkg.ensure_shim(source, "Fam__easy", tmp_path / "shim")
    assert taskenv.context_digest(again) == first

    (source / "environment" / "workspace" / "dataset" / "in.csv").write_text(
        "different-bytes", encoding="utf-8")
    edited, _ = taskpkg.ensure_shim(source, "Fam__easy", tmp_path / "shim")
    assert taskenv.context_digest(edited) != first


def test_a_package_with_no_dockerfile_is_skipped_not_fatal(tmp_path, monkeypatch):
    """One malformed package must not take its 8 siblings with it."""
    _mk_family(tmp_path / "tasks", "Fam", ["easy", "broken"],
               ranking=["easy", "broken"])
    (tmp_path / "tasks" / "Fam" / "broken" / "environment" / "Dockerfile").unlink()

    tasks = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                        monkeypatch=monkeypatch).load()

    assert [t.context["item_id"] for t in tasks] == ["Fam__easy"]


# ── delivery contract / query composition ────────────────────────────────────

def test_the_prompt_states_where_work_must_land(tmp_path, monkeypatch):
    """The runtime advertises a HOST scratch path as work_dir, and it is a trap.

    Inside the userns+chroot rootfs that same string resolves to a different
    directory no grader reads. Measured on the sibling suite: a task wrote all five
    required deliverables there with correct content and scored 0.
    """
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]

    # The task's own words lead; everything the loader adds is appended.
    assert task.query.startswith("Read /app/workspace/dataset/in.csv")
    assert "/app/workspace" in task.query
    assert "run_task_bash" in task.query
    assert "GRADING NEVER" in task.query


def test_the_delivery_contract_names_the_output_file_only(tmp_path, monkeypatch):
    """required_paths is delivery EVIDENCE, so an input directory in it fires on
    every task and teaches nothing."""
    _mk_family(
        tmp_path / "tasks", "Fam", ["easy"],
        instruction=(
            "In /app/workspace/dataset/img there are scans. Do not use /tmp.\n"
            "Write /app/workspace/orders_summary.xlsx with one sheet.\n"
        ),
    )
    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]

    contract = task.context["delivery_contract"]
    assert contract["sandbox_tools"] == ["run_task_bash"]
    assert contract["required_paths"] == ["/app/workspace/orders_summary.xlsx"]
    # No fence_language: there is no artifact to replay, and declaring one would
    # make the framework's delivery check look for something that cannot exist.
    assert "fence_language" not in contract


def test_item_retrieval_and_reproducible_sampling(tmp_path, monkeypatch):
    """--item works off <family>__<task>, in the ORDER requested.

    The driver depends on that ordering: it passes one family's ranked ids and
    expects them run in sequence.
    """
    names = [f"t{i}" for i in range(5)]
    _mk_family(tmp_path / "tasks", "Fam", names, ranking=names)
    loader = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                         monkeypatch=monkeypatch)

    tasks = loader.load()
    assert loader.supports_item_retrieval(tasks) == "item_id"
    picked, missing = loader.filter_by_items(
        tasks, ["Fam__t3", "Fam__t0", "Fam__nope"])
    assert [t.context["item_id"] for t in picked] == ["Fam__t3", "Fam__t0"]
    assert missing == ["Fam__nope"]

    loader.set_sample_seed(42)
    first = [t.context["item_id"] for t in loader.load(limit=3, random=True)]
    second = [t.context["item_id"] for t in loader.load(limit=3, random=True)]
    assert first == second


def test_a_missing_data_root_raises(tmp_path, monkeypatch):
    """Silence here means an empty run that looks like a finished one."""
    loader = _loader_for(tmp_path / "nope", tmp_path / "shim",
                         monkeypatch=monkeypatch)
    with pytest.raises(FileNotFoundError, match="SkillFlow tasks root"):
        loader.load()


def test_the_loader_declares_the_tool_it_cannot_work_without():
    """run_eval's preflight reads this and refuses to start unregistered.

    Without it the agent answers from the host, where none of the task's input
    files exist, and every item fails one by one while writing "the file is
    missing" into the memory pool.
    """
    assert sfl.SkillFlowLoader.required_tools == ("run_task_bash",)


def test_timeouts_fall_back_without_losing_the_task(tmp_path, monkeypatch):
    """A malformed task.toml costs the declared budget, not the task."""
    _mk_family(tmp_path / "tasks", "Fam", ["easy"])
    (tmp_path / "tasks" / "Fam" / "easy" / "task.toml").write_text(
        "this is not toml [[[", encoding="utf-8")

    task = _loader_for(tmp_path / "tasks", tmp_path / "shim",
                       monkeypatch=monkeypatch).load()[0]

    assert task.context["agent_timeout_sec"] == sfl.DEFAULT_AGENT_TIMEOUT_SEC
    assert task.context["verifier_timeout_sec"] == sfl.DEFAULT_VERIFIER_TIMEOUT_SEC


def test_the_per_call_bash_budget_is_a_share_of_the_task_budget(tmp_path):
    """One bash call must not be able to spend the whole task's budget.

    Loaded by path, the way the Executor loads a seed tool.
    """
    import importlib.util

    path = (Path(_FW) / "patch" / "skillflow_patch" / "base_SOP" / "tools"
            / "run_task_bash.py")
    spec = importlib.util.spec_from_file_location("_sf_tool_test", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    assert tool.call_timeout({"agent_timeout_sec": 1800.0}) == 450
    # Bracketed at both ends: the floor keeps a small task usable, the ceiling
    # caps what one stuck command costs on a shared box.
    assert tool.call_timeout({"agent_timeout_sec": 60.0}) == tool._MIN_CALL_TIMEOUT
    assert tool.call_timeout({"agent_timeout_sec": 999999.0}) == tool._MAX_CALL_TIMEOUT
    assert tool.call_timeout({}) == 450
    # Must stay BELOW the outer asyncio deadline this patch sets, or the inner
    # ceiling never fires and partial output is lost.
    import yaml

    cfg = yaml.safe_load(
        (Path(_FW) / "patch" / "skillflow_patch" / "config.yaml").read_text())
    outer = cfg["config_overrides"]["worker"]["executor"]["synthesized_tool_timeout"]
    assert tool._MAX_CALL_TIMEOUT < outer


def test_the_workspace_and_manifest_names_differ_from_skillsbench():
    """Both patches key the workspace off work_dir + item_id.

    Identical directory names would have a SkillFlow task and a same-named
    SkillsBench task overwrite each other's SUBMISSION and each other's per-run
    manifest — and the workspace is the only copy of the answer.
    """
    import importlib.util

    def _load(patch_name: str):
        path = (Path(_FW) / "patch" / patch_name / "base_SOP" / "tools"
                / "run_task_bash.py")
        spec = importlib.util.spec_from_file_location(f"_{patch_name}_tool", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    flow, skills = _load("skillflow_patch"), _load("skills_patch")
    assert flow._WORKSPACE_SUBDIR != skills._WORKSPACE_SUBDIR
    assert flow._RUNS_INDEX_DIR != skills._RUNS_INDEX_DIR
    # And the rootfs CACHE namespace, for the same reason one layer down: two
    # suites can ship an item of the same name whose Dockerfiles differ.
    flow_te = _load_taskenv_module("skillflow_patch")
    skills_te = _load_taskenv_module("skills_patch")
    assert flow_te.NAMESPACE == "skillflow"
    assert skills_te.NAMESPACE == "skillsbench"


def _load_taskenv_module(patch_name: str):
    import importlib.util

    path = (Path(_FW) / "patch" / patch_name / "base_SOP" / "tools" / "_taskenv.py")
    spec = importlib.util.spec_from_file_location(f"_{patch_name}_te", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_taskenv_shim_reexports_what_callers_reach_for():
    """``import *`` skips underscore names and the callers do read them.

    run_task_bash reads _HOST_PID_VIEW_ITEMS; losing it is an AttributeError on
    the first bash call of the run, i.e. after the container was already built.
    """
    te = _load_taskenv_module("skillflow_patch")
    for name in ("_HOST_PID_VIEW_ITEMS", "_parse_env", "_do_copy", "slug",
                 "read_env_marker", "WORKDIR_MARKER", "ENV_MARKER",
                 "dockerfile_workdir", "load_sandbox", "DEFAULT_WORKDIR"):
        assert hasattr(te, name), f"the shim does not re-export {name}"
    # The namespace-bound entry points must actually be bound, or this dataset
    # publishes into (and reads from) the default namespace.
    import inspect

    assert "namespace" in te.ensure_task_rootfs.keywords
    assert te.ensure_task_rootfs.keywords["namespace"] == "skillflow"
    assert inspect.isfunction(te.dockerfile_workdir)
