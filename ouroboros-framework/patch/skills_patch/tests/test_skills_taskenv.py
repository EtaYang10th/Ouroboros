"""Contract tests for the SkillsBench task environment and its grading seam.

These pin the boundaries that make a SkillsBench score meaningful:

1. The agent's environment must contain what the instruction names, and must NOT
   contain ``verifier/`` or ``oracle/`` — 30 of the 87 verifiers state their
   expected values as literal constants, so exposure makes the score unearned.
2. The path to the task package must never reach a prompt.
3. The agent's workspace must survive the task, because it IS the submission the
   offline verifier grades.
4. Two runs of the same item must never share that workspace, and grading must
   read the artifact of the run it was pointed at. Keyed on item_id alone, runs
   overwrite each other and a grade can come from another arm's directory.

The sandbox-dependent cases are skipped where user namespaces are unavailable, so
this file still runs on a box without them.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[3]
_TOOLS = _FW / "patch" / "skills_patch" / "base_SOP" / "tools"
_TASKS = _FW.parent / "dataset" / "skillsbench" / "tasks"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


te = _load(_TOOLS / "_taskenv.py", "_skills_taskenv")
tool = _load(_TOOLS / "run_task_bash.py", "_skills_run_task_bash")


def _sandbox_ok() -> bool:
    # The probe itself forks `unshare`; skip it entirely unless --run-sandbox,
    # since every test it guards is marked `sandbox` and would be skipped anyway.
    if not os.environ.get("OURO_TESTS_RUN_SANDBOX"):
        return False
    try:
        return te.load_sandbox().sandbox_available()
    except Exception:  # noqa: BLE001
        return False


def _stack(*marks):
    """Apply several marks under one decorator name."""
    def deco(fn):
        for mark in reversed(marks):
            fn = mark(fn)
        return fn
    return deco


# Two gates, deliberately: `sandbox` is the OPT-IN (the default run skips these
# so the suite stays a fast logic gate), skipif is the CAPABILITY check (this box
# may forbid user namespaces even when you did ask for them).
_needs_sandbox = _stack(
    pytest.mark.sandbox,
    pytest.mark.skipif(
        not _sandbox_ok(), reason="userns+chroot sandbox not available on this box"
    ),
)
_needs_dataset = pytest.mark.skipif(
    not (_TASKS / "citation-check").is_dir(), reason="SkillsBench tasks/ not cloned"
)


# ── Dockerfile parsing (pure, no sandbox) ────────────────────────────────────
@_needs_dataset
def test_parses_base_image_and_directives():
    base, directives = te.parse_dockerfile(_TASKS / "citation-check" / "environment")
    assert base == "ubuntu:24.04"
    ops = [op for op, _ in directives]
    assert "RUN" in ops and "COPY" in ops and "WORKDIR" in ops


def test_unsupported_base_is_an_infra_skip_not_a_failure():
    """A base image this backend cannot build must not count against the agent."""
    assert te.classify_unsupported(None) == "no-dockerfile"
    assert te.classify_unsupported("jasonish/suricata:7.0.11").startswith(
        "unsupported-base:")
    assert te.classify_unsupported("ubuntu:24.04") is None


def test_host_pid_view_items_reach_every_stage_that_runs_the_toolchain():
    """lean4-proof needs the host pid view in the BUILD, the agent shell and the
    grader alike.

    Lean resolves its own binary with readlink("/proc/<getpid()>/exe"); our /proc
    is the host's, so inside a pid namespace that path is another process (and
    EACCES), which Lean reports as "failed to locate application". If any one of
    the three stages disagrees, the task either fails to build or builds and then
    scores 0 for an environment reason.
    """
    assert "lean4-proof" in te._HOST_PID_VIEW_ITEMS

    from ouroboros.core import rootless

    # The flag must be a real parameter of the seam, and the pid-less flag set
    # must actually drop `p` while keeping the user+mount namespace.
    import inspect

    assert "host_pid_view" in inspect.signature(rootless.Workspace.run).parameters
    assert "p" not in rootless._UNSHARE_FLAGS_HOST_PID[0]
    assert "p" in rootless._UNSHARE_FLAGS[0]
    for flag in ("-U", "r", "m"):
        assert flag.lstrip("-") in rootless._UNSHARE_FLAGS_HOST_PID[0]

    # The grader and the agent's tool both have to forward it.
    verify = _load(_FW / "patch/skills_patch/verify_skills.py", "_skills_verify_hostpid")
    assert "host_pid_view" in inspect.signature(verify.run_verifier).parameters
    tool_src = (_TOOLS / "run_task_bash.py").read_text(encoding="utf-8")
    assert "_HOST_PID_VIEW_ITEMS" in tool_src, (
        "run_task_bash must pass the host pid view, or the agent practises in a "
        "different environment than the one that was built"
    )


@_needs_dataset
def test_unbuildable_items_are_skipped_but_stay_in_the_denominator():
    """Items whose container cannot be built must not cost a run's budget.

    Each burned a full task (three attempts, tens of minutes) and produced no
    score either way. Skipping them is a scheduling decision, NOT a scoring one:
    verify_skills.SUITE_SIZE stays 87 so a skip cannot inflate the reported mean.
    """
    import sys

    sys.path.insert(0, str(_FW))
    from patch.skills_patch.dataloader.skills_loader import (
        LOAD_UNBUILDABLE_ENV,
        UNBUILDABLE_ITEMS,
        SkillsBenchLoader,
    )

    cfg = {"data_path": str(_TASKS), "id_field": "item_id"}
    ids = {t.context["item_id"] for t in SkillsBenchLoader(cfg).load()}
    assert not (ids & UNBUILDABLE_ITEMS), "unbuildable items must not be loaded"

    os.environ[LOAD_UNBUILDABLE_ENV] = "1"
    try:
        all_ids = {t.context["item_id"] for t in SkillsBenchLoader(cfg).load()}
    finally:
        os.environ.pop(LOAD_UNBUILDABLE_ENV, None)
    assert UNBUILDABLE_ITEMS <= all_ids, "the override must load them for re-measurement"
    assert len(all_ids) - len(ids) == len(UNBUILDABLE_ITEMS)

    verify = _load(_FW / "patch/skills_patch/verify_skills.py", "_skills_verify_suite")
    assert verify.SUITE_SIZE == 87, (
        "the reported denominator must stay the full suite, or skipping an "
        "unbuildable item would raise the score for free"
    )


def test_failed_check_names_are_recorded_but_not_shown_to_the_agent():
    """The names must reach the TRAJECTORY while staying out of the LOOP.

    `expose_failed_check_names` is off for this dataset (a name like
    `test_default_font_size` narrows the answer space), and it used to also wipe
    the names from the record. Consequence: a 0 reported as "14/15" named no
    cause anywhere, so every offline diagnosis was a guess and pinning one real
    assertion cost a manual re-grade.
    """
    import asyncio

    from ouroboros.core.verifier import (
        VerifierScore,
        VerifierStatus,
        render_for_judge,
        score_task,
    )

    raw = VerifierScore(
        status=VerifierStatus.SCORED, score=0.0, max_score=1.0,
        verifier_id="skillsbench", detail="test.sh-exit=0 tests=14/15",
        checks_passed=14, checks_total=15,
        failed_checks=("test_sector_clustering",),
        recorded_failed_checks=("test_sector_clustering",),
    )

    class _Stub:
        verifier_id = "skillsbench"

        def score(self, *_a, **_k):
            return raw

    withheld = asyncio.run(score_task(
        _Stub(), object(), None, expose_failed_check_names=False,
    ))
    assert withheld.failed_checks == (), "the agent must not receive the names"
    assert withheld.recorded_failed_checks == ("test_sector_clustering",)
    assert "test_sector_clustering" in str(
        withheld.as_record()["recorded_failed_checks"]
    ), "the trajectory record must keep the name"
    assert "test_sector_clustering" not in render_for_judge(withheld), (
        "the Judge's evidence block must not contain a withheld name"
    )

    exposed = asyncio.run(score_task(
        _Stub(), object(), None, expose_failed_check_names=True,
    ))
    assert exposed.failed_checks == ("test_sector_clustering",)
    assert "test_sector_clustering" in render_for_judge(exposed)


def test_prepared_base_restores_setuptools_for_pkg_resources():
    """python:*-slim dropped setuptools, so `import pkg_resources` dies.

    Measured on earthquake-phase-association / seismic-phase-picking: pip
    installs seisbench 0.10.2 fine, then its __init__ imports pkg_resources and
    the Dockerfile's own RUN exits 1 — reported as a container-build failure.
    Pinned below 82 because 82 removes pkg_resources again.
    """
    import inspect

    from ouroboros.core import taskenv as core_taskenv

    assert te._PREP_PIP.startswith("setuptools")
    assert "<82" in te._PREP_PIP
    # The FUNCTION's own source, not a file: the replay engine now lives in
    # ouroboros.core.taskenv and _taskenv.py only forwards to it.
    assert "_PREP_PIP" in inspect.getsource(core_taskenv.ensure_prepared_base), (
        "the pip floor must be installed by ensure_prepared_base, so every task "
        "on that base image inherits it"
    )


def test_env_expands_variable_references():
    """`ENV PATH="/app/bin:${PATH}"` must expand, or the build loses its PATH.

    Taken literally it sets PATH to the string '${PATH}', and every later command
    fails with "command not found" — measured on jax-computing-basics, where pip3
    disappeared this way and read as a missing package.
    """
    pairs = dict(te._parse_env('PATH="/app/kona:${PATH}"', {}))
    assert pairs["PATH"].startswith("/app/kona:")
    assert "${PATH}" not in pairs["PATH"]
    assert "/usr/bin" in pairs["PATH"], "must fall back to the sandbox default PATH"

    # An earlier ENV in the same build is visible to a later one.
    acc = {"BASE": "/opt/x"}
    assert dict(te._parse_env("LIB=$BASE/lib", acc))["LIB"] == "/opt/x/lib"
    # Docker treats an unset variable as empty rather than leaving it literal.
    assert dict(te._parse_env("A=${NOPE}/z", {}))["A"] == "/z"
    # Both ENV spellings are accepted: space-separated and key=value pairs.
    assert dict(te._parse_env("KEY value with spaces", {})) == {
        "KEY": "value with spaces"}
    assert dict(te._parse_env("A=1 B=2", {})) == {"A": "1", "B": "2"}


def test_heredoc_body_is_not_read_as_instructions(tmp_path):
    """A python heredoc containing `from x import y` is not a second FROM.

    Measured: debug-trl-grpo and latex-formula-extraction were reported as
    `unsupported-base:transformers` / `:huggingface_hub` and skipped entirely,
    because their `RUN python - <<'PY'` scripts import those modules.
    """
    env = tmp_path / "environment"
    env.mkdir()
    (env / "Dockerfile").write_text(
        "FROM ubuntu:24.04\n"
        "RUN python3 - <<'PY'\n"
        "from transformers import AutoTokenizer\n"
        "print('x')\n"
        "PY\n"
        "WORKDIR /app\n"
    )
    base, directives = te.parse_dockerfile(env)
    assert base == "ubuntu:24.04"
    assert [op for op, _ in directives] == ["RUN", "WORKDIR"]
    assert "AutoTokenizer" in directives[0][1], "heredoc stays with its RUN"


def test_multistage_keeps_only_the_final_stage(tmp_path):
    """Earlier stages exist to be copied from; their RUNs must not be replayed."""
    env = tmp_path / "environment"
    env.mkdir()
    (env / "Dockerfile").write_text(
        "ARG tag=x\n"
        "FROM --platform=linux/amd64 some/private:${tag} AS builder\n"
        "RUN make everything\n"
        "FROM --platform=linux/amd64 ubuntu:20.04 AS final\n"
        "ENV A=1\n"
    )
    base, directives = te.parse_dockerfile(env)
    assert base == "ubuntu:20.04"
    ops = [op for op, _ in directives]
    assert "RUN" not in ops, "builder's RUN must be dropped"
    # ENV twice: the global ARG scope is re-seeded for the surviving stage
    # (`tag=x`), then the final stage's own `ENV A=1`.
    assert ops == ["ENV", "ENV"]
    assert ("ENV", "A=1") in directives


def test_copy_from_a_named_stage_is_reported_not_ignored(tmp_path):
    """Silently skipping it would publish a rootfs missing what the task needs."""
    ok, note = _copy_from_stage_probe(tmp_path)
    assert not ok
    assert note.startswith("unsupported-copy-from-stage:auto"), note


def _copy_from_stage_probe(tmp_path):
    class FakeWs:
        root = tmp_path

        def copy_into(self, *a):
            raise AssertionError("must not copy from the build context")

    return te._copy_from_image(FakeWs(), "--from=auto /home /home", "/root")




def test_copy_dest_resolves_against_workdir(tmp_path):
    """A relative COPY dest lands under WORKDIR, as Docker does."""
    ctx = tmp_path / "env"
    ctx.mkdir()
    (ctx / "data.csv").write_text("x")
    seen = []

    class FakeWs:
        def copy_into(self, src, dest):
            seen.append(dest)

    assert te._do_copy(FakeWs(), ctx, ["data.csv"], "data.csv", "/app")
    assert seen == ["/app/data.csv"]


# ── COPY destination containment (pure) ──────────────────────────────────────
# A task package's Dockerfile is dataset-supplied external data, and its COPY
# destination reaches Workspace.copy_into verbatim. `lstrip("/")` alone only
# neutralises a leading slash, so `/root/../../../../tmp/X` used to resolve to
# the HOST's /tmp/X. See _sandbox.resolve_inside.
def _fake_rootfs(tmp_path):
    """A rootfs with the symlink shapes an unpacked image really has."""
    root = tmp_path / "rootfs"
    for d in ("usr/bin", "etc", "root", "tmp", "app"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "bin").symlink_to("usr/bin")  # relative + internal: ubuntu's own
    (root / "escape").symlink_to(str(tmp_path / "outside"))  # absolute, leaves rootfs
    (tmp_path / "outside").mkdir(exist_ok=True)
    return root


@pytest.mark.parametrize("dest", [
    "/root/../../../../tmp/ESCAPED",
    "../../etc/evil",
    "/../ESCAPED",
    "/escape/pwned",
])
def test_copy_destination_escaping_the_rootfs_is_rejected(tmp_path, dest):
    sb = te.load_sandbox()
    with pytest.raises(ValueError):
        sb.resolve_inside(_fake_rootfs(tmp_path), dest)


@pytest.mark.parametrize("dest", [
    "/root/app",
    "/tmp/data.csv",
    # pathlib DISCARDS the left operand for an absolute right operand, so this
    # must resolve to the ROOTFS's /etc/passwd, never the host's.
    "/etc/passwd",
    "app/relative.txt",
    "/bin/tool",  # through the rootfs's own relative symlink
])
def test_legitimate_copy_destinations_still_resolve_inside(tmp_path, dest):
    sb = te.load_sandbox()
    root = _fake_rootfs(tmp_path)
    landed = sb.resolve_inside(root, dest)
    assert str(landed).startswith(str(root.resolve()))


def test_do_copy_reports_an_escaping_dest_instead_of_raising(tmp_path):
    """A hostile Dockerfile must fail ITS task, not abort the whole eval."""
    sb = te.load_sandbox()
    root = _fake_rootfs(tmp_path)
    ctx = tmp_path / "env"
    ctx.mkdir()
    (ctx / "data.csv").write_text("x")
    ws = sb.Workspace.attach(root)
    assert te._do_copy(ws, ctx, ["data.csv"], "/root/../../../../tmp/ESCAPED", "/root") is False
    assert not Path("/tmp/ESCAPED").exists()
    assert te._do_copy(ws, ctx, ["data.csv"], "data.csv", "/app") is True
    assert (root / "app" / "data.csv").exists()


def test_context_digest_changes_when_a_task_file_changes(tmp_path):
    """The built rootfs is cached by content, so an edited task rebuilds."""
    ctx = tmp_path / "env"
    ctx.mkdir()
    (ctx / "Dockerfile").write_text("FROM ubuntu:24.04\n")
    first = te.context_digest(ctx)
    assert te.context_digest(ctx) == first, "digest must be stable"
    (ctx / "Dockerfile").write_text("FROM ubuntu:24.04\nRUN echo hi\n")
    assert te.context_digest(ctx) != first


# ── Layering / leakage (pure) ────────────────────────────────────────────────
@_needs_dataset
def test_task_dir_never_reaches_a_prompt():
    """The task package holds verifier/ and oracle/; its path is tool-only.

    30 of the 87 verifiers hardcode their expected values, so a prompt-visible
    path to the package is a prompt-visible path to the answer key.
    """
    import sys

    sys.path.insert(0, str(_FW))
    from ouroboros.core.task_view import prompt_visible_context
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    loader = SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"})
    tasks = loader.load()
    assert tasks, "expected SkillsBench tasks to load"
    for t in tasks:
        assert "task_dir" in t.context, "the tool needs it"
        assert "task_dir" not in prompt_visible_context(t.context), (
            f"{t.context['item_id']}: task_dir leaked into the prompt view"
        )


@_needs_dataset
def test_loader_declares_the_tool_its_tasks_cannot_be_done_without():
    """run_eval's preflight aborts on a missing required tool; declare it."""
    import sys

    sys.path.insert(0, str(_FW))
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    assert "run_task_bash" in SkillsBenchLoader.required_tools


def test_workspace_teardown_is_not_named_like_the_runtime_hook():
    """The workspace IS the submission, so it must outlive the task.

    The Executor calls a tool's ``cleanup_workspace`` at task end (duck-typed).
    Exposing that name here would delete the agent's answer before it is graded.
    """
    assert not hasattr(tool, "cleanup_workspace")
    assert hasattr(tool, "_rmtree_workspace"), "operator-side sweep should exist"


def test_meta_declares_serialization_but_not_teardown():
    """This tool opts into the workspace hooks for the KEY only.

    ``workspace_scoped`` is what makes the runtime serialize concurrent calls
    into the single writable clone; before it existed the core hardcoded another
    patch's tool name, so this tool's parallel subtasks wrote into one rootfs
    unserialized. The teardown half stays absent on purpose (see above).
    """
    assert tool.__TOOL_META__["workspace_scoped"] is True
    assert callable(tool.workspace_resource_key)


def test_missing_context_is_reported_not_silently_degraded():
    """Without item_id/task_dir there is no environment; say so, don't guess."""
    out = tool.run(script="ls", task_context={})
    assert "env_missing" in out
    assert tool.run(script="", task_context={"item_id": "x", "task_dir": "/y"}).startswith(
        "Error:"
    )


# ── The real environment (sandbox required, slow) ────────────────────────────
@pytest.fixture(scope="module")
def citation_check_ctx(tmp_path_factory):
    """A task_context pointing at a private workspace for citation-check."""
    item = "citation-check"
    return {
        "item_id": item,
        "task_dir": str(_TASKS / item),
        "work_dir": str(tmp_path_factory.mktemp("skills_ws")),
    }


@_needs_sandbox
@_needs_dataset
def test_agent_sees_the_paths_the_instruction_names(citation_check_ctx):
    """citation-check says the input is /root/test.bib — so it must be there.

    Before the task environment existed, every such path was ENOENT and the agent
    improvised against the host filesystem instead.
    """
    out = tool.run(script="cat /root/test.bib | head -3", task_context=citation_check_ctx)
    assert "exit code: 0" in out, out[:400]
    assert "@" in out, "expected BibTeX content"


@_needs_sandbox
@_needs_dataset
def test_verifier_and_oracle_are_absent_from_the_agent_environment(citation_check_ctx):
    """The Dockerfile never copies them, so they cannot be in the agent's env."""
    out = tool.run(script="ls -d /verifier /oracle", task_context=citation_check_ctx)
    assert "No such file or directory" in out
    assert "exit code: 0" not in out


@_needs_sandbox
@_needs_dataset
def test_filesystem_effects_persist_across_calls(citation_check_ctx):
    """The agent must be able to act, then observe what it did."""
    tool.run(script="echo persisted > /root/probe.txt", task_context=citation_check_ctx)
    out = tool.run(script="cat /root/probe.txt", task_context=citation_check_ctx)
    assert "persisted" in out


@_needs_sandbox
@_needs_dataset
def test_grading_resolves_the_same_workspace_the_agent_wrote(
    citation_check_ctx, monkeypatch
):
    """Both sides must agree on the workspace path, or grading scores nothing.

    The verifier locates the agent's rootfs through the tool's own
    ``workspace_dir``; this pins that they land on the same place, and that the
    file the agent wrote is visible there.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_skills")
    item = citation_check_ctx["item_id"]
    tool.run(script="echo x > /root/marker.txt", task_context=citation_check_ctx)

    ws_dir = tool.workspace_dir(te, item, citation_check_ctx)
    assert (ws_dir / "rootfs" / "root" / "marker.txt").exists()

    # The verifier derives the path from the cache root + item_id; point that at
    # this test's private work_dir's parent so the two must coincide.
    monkeypatch.setattr(verify, "_SEA_CACHE", Path(citation_check_ctx["work_dir"]).parent)
    monkeypatch.setattr(te, "slug", lambda v: Path(citation_check_ctx["work_dir"]).name)
    resolved = verify.agent_rootfs(te, tool, item)
    assert resolved == ws_dir / "rootfs"
    assert (resolved / "root" / "marker.txt").exists()


@_needs_sandbox
@_needs_dataset
def test_missing_workspace_is_excluded_not_scored_zero():
    """A task the agent never ran is no evidence about the agent."""
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_skills")
    assert verify.agent_rootfs(te, tool, "a-task-that-was-never-run") is None


# ── Run isolation: one workspace per RUN, not per item ───────────────────────
def test_two_runs_of_one_item_get_different_workspaces(tmp_path):
    """The workspace IS the submission, so two runs must never share one.

    Keyed on item_id alone, a second run overwrites the first one's answer and the
    verifier (which recomputes the same path from item_id) grades whichever run
    wrote last, under whatever label it was pointed at.
    """
    item = "citation-check"
    base = {"item_id": item, "work_dir": str(tmp_path / item)}
    first = tool.workspace_dir(te, item, dict(base, run_id="20260805-100000-aaa111"))
    second = tool.workspace_dir(te, item, dict(base, run_id="20260805-224500-bbb222"))
    assert first != second, "two runs of one item must not share a rootfs"
    # Neither may be a prefix/parent of the other, or one run's rmtree takes the
    # other's submission with it.
    assert first not in second.parents and second not in first.parents

    # Same run => same directory, in every process. A task spans the worker AND
    # the synthesized-tool subprocess, so a per-process temp dir cannot work.
    again = tool.workspace_dir(te, item, dict(base, run_id="20260805-100000-aaa111"))
    assert again == first

    # No run_id => the historical unscoped path, so workspaces already on disk
    # stay gradable.
    legacy = tool.workspace_dir(te, item, base)
    assert legacy.name == "skills-sandbox"
    assert legacy != first


def test_run_scope_survives_an_unsafe_run_id(tmp_path):
    """A run id is used as a directory name, so it must not escape the item dir."""
    item = "citation-check"
    ctx = {"item_id": item, "work_dir": str(tmp_path / item),
           "run_id": "../../etc/evil run"}
    ws = tool.workspace_dir(te, item, ctx)
    assert ws.parent == (tmp_path / item), "run_id must not traverse out"
    assert ".." not in ws.name and "/" not in ws.name


def test_each_run_serializes_on_its_own_lock(tmp_path):
    """Two runs own separate rootfs trees, so they must not block each other.

    The lock exists to keep ONE tree from taking concurrent writers (the worker
    and the synthesized-tool runner); sharing it across runs would serialize
    unrelated work.
    """
    item = "citation-check"
    base = {"item_id": item, "work_dir": str(tmp_path / item)}
    a = tool._run_lock_path(tool.workspace_dir(te, item, dict(base, run_id="r-a")))
    b = tool._run_lock_path(tool.workspace_dir(te, item, dict(base, run_id="r-b")))
    assert a != b
    # Outside the workspace dir, so a sweep cannot unlink a held lock's inode.
    assert a.parent == (tmp_path / item)


@_needs_dataset
def test_the_loader_publishes_a_run_id_every_task_carries(monkeypatch):
    """The run_id has to reach the tool, and it can only ride in Task.context.

    ``run_eval`` saves Task.context verbatim into the trajectory JSON, which is
    what later lets the verifier find THIS run's workspace hours after the fact.
    """
    import importlib
    import sys

    sys.path.insert(0, str(_FW))
    monkeypatch.setenv("OURO_SKILL_MODE", "no-skill")
    monkeypatch.setenv("OURO_SKILLS_RUN_ID", "pinned-run-1")
    import patch.skills_patch.dataloader.skills_loader as SL
    importlib.reload(SL)
    from ouroboros.core.task_view import prompt_visible_context

    tasks = SL.SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"}).load()
    assert tasks
    assert {t.context["run_id"] for t in tasks} == {"pinned-run-1"}, (
        "one run id for the whole run, so its tasks land under one prunable scope"
    )
    # Plumbing, not task material: a prompt-visible run label is one more thing
    # for the agent to reason about.
    assert "run_id" not in prompt_visible_context(tasks[0].context)

    # Unpinned, two loader PROCESSES must differ — that is the property the whole
    # fix rests on. Simulated by clearing the module-level cache and the env var
    # the first process published.
    monkeypatch.delenv("OURO_SKILLS_RUN_ID", raising=False)
    SL._RUN_ID_CACHE = ""
    first = SL.run_id()
    monkeypatch.delenv("OURO_SKILLS_RUN_ID", raising=False)
    SL._RUN_ID_CACHE = ""
    second = SL.run_id()
    assert first and second and first != second
    # Within one process it is stable, or a task's own calls would diverge.
    assert SL.run_id() == second


@_needs_sandbox
@_needs_dataset
def test_grading_reads_the_artifact_of_the_RUN_it_was_pointed_at(tmp_path):
    """End-to-end: two runs of one item, each graded on its OWN artifact.

    This is the defect the scoping exists to prevent, in the smallest form that
    still exercises every seam: the tool writes a distinct marker per run, the
    verifier resolves the workspace from the run_id recorded in that run's
    trajectory, and each run reads back only its own file.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_runid")
    item = "citation-check"
    runs = {"run-alpha": "ALPHA_ANSWER", "run-beta": "BETA_ANSWER"}

    # Both runs share the item's work_dir, exactly as two real runs of the same
    # item do (the runtime derives it from item_id).
    work_dir = str(tmp_path / item)
    traj = tmp_path / "trajectories"
    traj.mkdir()
    for rid, marker in runs.items():
        ctx = {"item_id": item, "task_dir": str(_TASKS / item),
               "work_dir": work_dir, "run_id": rid}
        out = tool.run(script=f"echo {marker} > /root/answer.txt", task_context=ctx)
        assert "exit code: 0" in out, out[:300]
        # What run_eval writes: Task.context verbatim, run_id included.
        (traj / f"{item}.json").write_text(
            json.dumps({"item_id": item, "context": ctx}), encoding="utf-8")
        assert verify.traj_run_id(traj, item) == rid

        resolved = verify.agent_rootfs(te, tool, item, rid)
        assert resolved is not None, f"{rid}: its own workspace must be found"
        assert (resolved / "root" / "answer.txt").read_text().strip() == marker, (
            f"{rid} must be graded on its OWN artifact, not the other run's"
        )
        # The tool published the ownership the verifier checks against.
        assert verify.workspace_owner(resolved).get("run_id") == rid

    # The earlier run's answer is still intact after the later run finished —
    # the property that failed before, since grading happens hours later.
    alpha = verify.agent_rootfs(te, tool, item, "run-alpha")
    assert (alpha / "root" / "answer.txt").read_text().strip() == "ALPHA_ANSWER"


@_needs_sandbox
@_needs_dataset
def test_grading_another_runs_workspace_is_reported_not_silently_scored(tmp_path):
    """Ownership is confirmed, not assumed, so a mismatch cannot pass unnoticed."""
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_mism")
    item = "citation-check"
    ctx = {"item_id": item, "task_dir": str(_TASKS / item),
           "work_dir": str(tmp_path / item), "run_id": "real-run"}
    tool.run(script="echo x > /root/answer.txt", task_context=ctx)
    rootfs = verify.agent_rootfs(te, tool, item, "real-run")
    assert verify.workspace_owner(rootfs).get("run_id") == "real-run"

    # A run that never wrote here resolves to a DIFFERENT path, so it is reported
    # as absent rather than being handed the other run's bytes.
    assert verify.agent_rootfs(te, tool, item, "some-other-run") is None


@_needs_sandbox
@_needs_dataset
def test_the_manifest_finds_a_workspace_no_path_rule_would_predict(tmp_path):
    """Grading must LOOK UP the workspace, not recompute where it ought to be.

    The verifier runs hours later as a separate process and assumes work_dir is
    ``<cache>/<item_id>``. Any run that used a different one (a pinned work_dir, a
    relocated cache) is then unreachable by re-derivation alone, and re-derivation
    is also what made grading read another run's bytes. So the tool publishes a
    per-run manifest and the verifier reads it.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_man")
    item = "citation-check"
    # A work_dir the verifier's own rule would never guess.
    ctx = {"item_id": item, "task_dir": str(_TASKS / item),
           "work_dir": str(tmp_path / "somewhere" / "unexpected"),
           "run_id": "manifest-run"}
    assert "exit code: 0" in tool.run(script="echo m > /root/answer.txt",
                                      task_context=ctx)

    ws_dir = tool.workspace_dir(te, item, ctx)
    entry = json.loads(tool.manifest_path(te, "manifest-run", item).read_text())
    assert entry["rootfs"] == str(ws_dir / "rootfs")
    assert entry["run_id"] == "manifest-run" and entry["item_id"] == item

    resolved = verify.agent_rootfs(te, tool, item, "manifest-run")
    assert resolved == ws_dir / "rootfs", "the manifest must win over re-derivation"
    assert (resolved / "root" / "answer.txt").exists()


@_needs_sandbox
@_needs_dataset
def test_an_unscoped_call_cannot_redirect_grading_of_the_legacy_workspace(tmp_path):
    """A run-less call must publish NO manifest entry.

    The legacy unscoped path is single and already derivable, so indexing it would
    let any unscoped caller — a test, a direct debugging call — point grading of
    the real pre-scoping trajectories at its own scratch dir. Hit for real while
    building this: the suite's tmp_path workspaces shadowed citation-check's.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_unsc")
    item = "citation-check"
    ctx = {"item_id": item, "task_dir": str(_TASKS / item),
           "work_dir": str(tmp_path / "scratch")}  # no run_id
    assert "exit code: 0" in tool.run(script="echo x > /root/answer.txt",
                                      task_context=ctx)
    assert not tool.manifest_path(te, "", item).exists(), (
        "an unscoped call must not claim the legacy scope"
    )
    # So "" still resolves by DERIVATION, to the one real legacy directory.
    assert verify.manifest_rootfs(te, tool, item, "") is None


@_needs_dataset
def test_pre_scoping_trajectories_still_grade_from_the_legacy_path(tmp_path):
    """Backward compatibility: a trajectory with no run_id must still resolve.

    Builds the legacy shape in a temp dir rather than reading a specific results
    directory, so deleting an old run cannot silently turn this into a skip.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_legacy")
    (tmp_path / "citation-check.json").write_text(
        json.dumps({"item_id": "citation-check", "context": {}}), encoding="utf-8"
    )
    assert verify.traj_run_id(tmp_path, "citation-check") == "", (
        "a pre-scoping trajectory has no run_id"
    )
    ctx = {"item_id": "citation-check"}
    assert tool.workspace_dir(te, "citation-check", ctx).name == "skills-sandbox"


@_needs_dataset
def test_skill_specs_carry_a_description_not_just_a_name():
    """A bare name cannot tell the agent whether a skill is worth reading.

    The first full run published names only: 47 of 71 finished tasks never touched
    a skill, so the run measured the no-skill baseline under a with-skill label.
    """
    specs = te.skill_specs(_TASKS / "citation-check")
    assert [s["name"] for s in specs] == ["citation-management"]
    assert len(specs[0]["description"]) > 60, "frontmatter description must be read"
    assert specs[0]["path"] == "/skills/citation-management/SKILL.md"


@_needs_dataset
def test_arms_write_to_separate_output_dirs():
    """Arms share the asset pool but must not overwrite each other's trajectories."""
    import sys

    sys.path.insert(0, str(_FW))
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    dirs = set(SkillsBenchLoader.ARM_TRAJ_DIRS.values())
    assert len(dirs) == 3, "each arm needs its own --traj-dirname"


@_needs_dataset
def test_the_three_arms_deliver_different_things(monkeypatch):
    """no-skill / with-skill / self-skill must be genuinely distinct."""
    import importlib
    import sys

    sys.path.insert(0, str(_FW))
    cfg = {"data_path": str(_TASKS), "id_field": "item_id"}
    seen = {}
    for mode in ("no-skill", "with-skill", "self-skill"):
        monkeypatch.setenv("OURO_SKILL_MODE", mode)
        import patch.skills_patch.dataloader.skills_loader as SL
        importlib.reload(SL)
        t = next(x for x in SL.SkillsBenchLoader(cfg).load()
                 if x.context["item_id"] == "citation-check")
        seen[mode] = ("AVAILABLE SKILLS" in t.query, bool(t.context["inject_skills"]))
        # Names stay in every arm: a baseline run must still record which skill it
        # was denied, or the paired comparison cannot be reconstructed.
        assert t.context["candidate_skills"] == ["citation-management"]

    assert seen["with-skill"] == (True, True)
    assert seen["no-skill"] == (False, False)
    assert seen["self-skill"] == (False, False), (
        "self-skill measures Ouroboros's OWN accumulated skills, so the "
        "benchmark's curated ones must not be handed over"
    )

    monkeypatch.setenv("OURO_SKILL_MODE", "with_skills")
    importlib.reload(SL)
    with pytest.raises(ValueError):
        SL.SkillsBenchLoader(cfg)  # a typo must not degrade to the baseline


@_needs_sandbox
@_needs_dataset
def test_skills_reach_the_environment_only_when_asked(tmp_path):
    """The shared task rootfs must stay skill-free; the clone gets them."""
    item = "citation-check"
    base = {"item_id": item, "task_dir": str(_TASKS / item)}

    off = dict(base, work_dir=str(tmp_path / "off"), inject_skills=False)
    out = tool.run(script="ls /skills/", task_context=off)
    assert "No such file or directory" in out, out[:300]

    on = dict(base, work_dir=str(tmp_path / "on"), inject_skills=True)
    out = tool.run(
        script="cat /skills/citation-management/SKILL.md | head -3; "
               "ls /skills/citation-management/",
        task_context=on)
    assert "exit code: 0" in out, out[:300]
    assert "citation-management" in out
    # A skill's own references/assets must travel with it, or its instructions
    # point at files that are not there.
    assert "references" in out and "assets" in out


@_needs_sandbox
def test_dev_nodes_are_real_character_devices():
    """The single defect behind 19 of 29 SkillsBench build failures.

    `mount --bind /dev` cannot bind this pod's /dev (it is a tmpfs WITH submounts,
    and an unprivileged userns refuses a non-recursive bind of it). The bootstrap
    suppressed that with `|| true`, so every build ran with the image's own empty
    /dev. Downstream: apt "Is /dev/pts mounted?", git "unable to get random bytes",
    torch "Unable to open /dev/urandom", and — worst — `>/dev/null` CREATING a
    regular file that then accumulates build output, which broke
    dictionaries-common's postinst and cascaded to dpkg exit=100.
    """
    sb = te.load_sandbox()
    base = sb.ensure_rootfs("ubuntu:24.04")
    assert base is not None, "base image should unpack"
    nodes = ("null", "zero", "urandom", "random", "tty", "full")
    with sb.Workspace(base) as ws:
        # `test -c` via shell, not python: the pristine ubuntu image has no python3.
        probe = "; ".join(
            f'if [ -c /dev/{n} ]; then echo "{n}=chr"; else echo "{n}=BAD"; fi'
            for n in nodes
        )
        r = ws.run(probe, timeout=300, cwd="/", emulate_ownership=False)
        out = r.output or ""
        for node in nodes:
            assert f"{node}=chr" in out, f"/dev/{node} is not a character device: {out[:300]}"

        # The consequence that actually broke builds: a redirection must go to the
        # void, not append to a file.
        r2 = ws.run("echo junk >/dev/null; test -s /dev/null && echo POLLUTED || echo CLEAN",
                    timeout=120, cwd="/", emulate_ownership=False)
        assert "CLEAN" in (r2.output or ""), (r2.output or "")[:300]

        # A readable /dev/urandom: git and torch both abort without it.
        r3 = ws.run("head -c 4 /dev/urandom >/tmp/rb && test -s /tmp/rb && echo RANDOK",
                    timeout=120, cwd="/", emulate_ownership=False)
        assert "RANDOK" in (r3.output or ""), (r3.output or "")[:300]

        # apt's log writer needs a pty; devpts must be mounted for that.
        r4 = ws.run("test -e /dev/ptmx && test -d /dev/pts && echo PTSOK",
                    timeout=120, cwd="/", emulate_ownership=False)
        assert "PTSOK" in (r4.output or ""), (r4.output or "")[:300]


@_needs_sandbox
def test_sandbox_dev_is_private_to_the_rootfs():
    """A build writing into /dev must not touch the pod's /dev.

    This is why the bootstrap uses a private tmpfs plus per-node binds rather than
    `mount --rbind /dev`, which also succeeds here but SHARES the host tmpfs and
    would leak between tasks.
    """
    sb = te.load_sandbox()
    base = sb.ensure_rootfs("ubuntu:24.04")
    assert base is not None
    marker = "OURO_DEV_ISOLATION_PROBE"
    with sb.Workspace(base) as ws:
        r = ws.run(f"touch /dev/{marker} && echo created", timeout=120, cwd="/",
                   emulate_ownership=False)
        assert "created" in (r.output or ""), (r.output or "")[:200]
    assert not Path(f"/dev/{marker}").exists(), (
        "the sandbox's /dev is shared with the host; a task can contaminate it"
    )


@_needs_sandbox
def test_uv_can_run_which_49_verifiers_depend_on():
    """uv reads /proc/self/exe to locate itself; 49 verifiers reach pytest via uv.

    /proc is rbind-mounted from the host, so the real link answers. Guards both
    directions: uv still runs, and it runs without a faked /proc/self/exe (which
    would make node-based installers re-exec as uv).
    """
    sb = te.load_sandbox()
    base = te.ensure_prepared_base(sb, "ubuntu:24.04")
    assert base is not None, "prepared base image should build"
    with sb.Workspace(base) as ws:
        r = ws.run("uv --version", timeout=300, cwd="/root")
        assert r.exit_code == 0, (r.output or "")[:400]
        assert "uv" in (r.output or "")
        # The shim must be gone: /proc/self/exe has to name the ASKING binary.
        r2 = ws.run("readlink -f /proc/self/exe", timeout=120, cwd="/root")
        assert "/.local/bin/uv" not in (r2.output or ""), (
            "a fake /proc/self/exe -> uv shim is back; it breaks node-based "
            f"installers (playwright). Got: {(r2.output or '')[:200]}"
        )


# ── The grading cwd contract ─────────────────────────────────────────────────
def _relative_path_task(tmp_path: Path, name: str = "rel-probe") -> Path:
    """A task package whose verifier reads the agent's file by RELATIVE path.

    This is the shape 12 of the 87 real verifiers have (bare filename, ``*.csv``,
    ``os.getcwd()``, one-arg ``os.path.join``). Synthetic rather than a real task
    so the contract is pinned without a multi-minute environment build.
    """
    task_dir = tmp_path / name
    (task_dir / "verifier").mkdir(parents=True)
    (task_dir / "verifier" / "test.sh").write_text(
        "#!/bin/bash\n"
        "mkdir -p /logs/verifier\n"
        # answer.txt is named relatively, exactly as upstream verifiers do. The
        # ctrf.json alongside is what 79 of the 87 real verifiers emit (they pass
        # --ctrf to pytest), and it is the only place the NAME of a failing check
        # lives, so a fixture without one cannot exercise that read at all.
        "if [ -f answer.txt ]; then echo 1 > /logs/verifier/reward.txt\n"
        "  printf '%s' '{\"results\":{\"summary\":{\"passed\":1,\"tests\":1},"
        "\"tests\":[{\"name\":\"test_answer_file_present\",\"status\":\"passed\"}]}}'"
        " > /logs/verifier/ctrf.json\n"
        "else echo 0 > /logs/verifier/reward.txt\n"
        "  printf '%s' '{\"results\":{\"summary\":{\"passed\":0,\"tests\":1},"
        "\"tests\":[{\"name\":\"test_answer_file_present\",\"status\":\"failed\"}]}}'"
        " > /logs/verifier/ctrf.json; fi\n",
        encoding="utf-8",
    )
    return task_dir


@_needs_sandbox
def test_verifier_runs_from_the_workdir_not_from_slash_verifier(tmp_path):
    """test.sh must run FROM the task workdir, per upstream's own header:
    "It will be copied to /verifier/test.sh and run from the working directory."

    An earlier version ran ``cd /verifier && bash test.sh``, so a verifier that
    resolves the agent's output relatively looked in /verifier and saw nothing:
    measured on pddl-airport-planning, whose agent wrote /app/task01.txt correctly
    yet failed the existence check with "Missing output file: task01.txt".
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_cwd")
    sb = te.load_sandbox()
    base = te.ensure_prepared_base(sb, "ubuntu:24.04")
    assert base is not None, "prepared base image should build"
    task_dir = _relative_path_task(tmp_path)

    with sb.Workspace(base) as ws:
        ws.run("mkdir -p /app && echo done > /app/answer.txt", timeout=120, cwd="/")
        reward, note, _failed = verify.run_verifier(ws, task_dir, "/app")
    assert reward == 1.0, (
        f"the agent's /app/answer.txt must be visible to a relative-path "
        f"verifier run from /app; got reward={reward} note={note}"
    )


@_needs_sandbox
def test_a_verifier_that_cannot_see_the_file_still_scores_zero(tmp_path):
    """The cwd fix must not make grading lenient: a genuinely absent artifact
    still scores 0, so the test above is evidence about the cwd and not about
    run_verifier having stopped discriminating."""
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_cwd0")
    sb = te.load_sandbox()
    base = te.ensure_prepared_base(sb, "ubuntu:24.04")
    task_dir = _relative_path_task(tmp_path, "rel-probe-empty")
    with sb.Workspace(base) as ws:
        ws.run("mkdir -p /app", timeout=120, cwd="/")
        reward, _note, failed = verify.run_verifier(ws, task_dir, "/app")
    assert reward == 0.0
    # The name of the assertion that failed must be recorded even when the
    # dataset withholds it from the agent; that is the whole point of reading
    # ctrf's per-test array rather than only its summary counters.
    assert failed == ("test_answer_file_present",), (
        f"a failing verifier must report WHICH check failed; got {failed}"
    )


# ── Per-task time budgets ────────────────────────────────────────────────────
@_needs_dataset
def test_loader_carries_each_task_declared_time_budgets():
    """Every task.md declares agent/verifier timeouts; the loader must ship them.

    Upstream runs those declared values unmodified (every ``override_*`` is null
    and ``timeout_multiplier`` is 1.0 in the reference configs) and the
    leaderboard's submission rules class an agent-timeout override as anti-gaming.
    Before this, ``grep -rn timeout_sec patch/skills_patch/`` found nothing and a
    single flat constant applied to all 87.
    """
    import sys

    sys.path.insert(0, str(_FW))
    from patch.skills_patch.dataloader.skills_loader import (
        LOAD_UNBUILDABLE_ENV,
        SkillsBenchLoader,
    )

    # This assertion is about the DECLARED BUDGETS of the whole suite, so it must
    # see all 87 — including the items the loader skips because this backend
    # cannot build their containers. Their task.md budgets are still upstream's.
    os.environ[LOAD_UNBUILDABLE_ENV] = "1"
    try:
        tasks = SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"}).load()
    finally:
        os.environ.pop(LOAD_UNBUILDABLE_ENV, None)
    assert len(tasks) == 87, "expected the full suite"
    for t in tasks:
        agent = t.context["agent_timeout_sec"]
        verifier = t.context["verifier_timeout_sec"]
        assert 300 <= agent <= 7200, f"{t.context['item_id']}: agent={agent}"
        assert 120 <= verifier <= 1800, f"{t.context['item_id']}: verifier={verifier}"

    budgets = {t.context["item_id"]: t.context["agent_timeout_sec"] for t in tasks}
    # Spot-check both extremes against the frontmatter, so a silently wrong
    # constant cannot satisfy the range assertions above.
    assert budgets["flood-risk-analysis"] == 7200.0
    assert budgets["citation-check"] == 900.0
    assert len({v for v in budgets.values()}) > 5, (
        "budgets must vary per task, not collapse to one value"
    )


@_needs_dataset
def test_time_budgets_never_reach_a_prompt():
    """A deadline in the prompt invites the agent to reason about its own clock
    rather than the task; the tool needs the number, the model does not."""
    import sys

    sys.path.insert(0, str(_FW))
    from ouroboros.core.task_view import prompt_visible_context
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    tasks = SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"}).load()
    for t in tasks:
        visible = prompt_visible_context(t.context)
        assert "agent_timeout_sec" not in visible
        assert "verifier_timeout_sec" not in visible


def test_call_timeout_is_a_share_of_the_declared_task_budget():
    """The declared number is a per-TASK budget, so one call gets a fraction.

    Spending a whole task budget on one bash call would let a single runaway
    command consume what every later call needs, and we have no task-level clock
    to stop at. The bracket keeps the 300s tasks usable and caps the worst case.
    """
    # Median task (1800s) gets far more than the old flat ceiling.
    assert tool.call_timeout({"agent_timeout_sec": 1800.0}) == 450
    # The largest budgets are capped, not unbounded.
    assert tool.call_timeout({"agent_timeout_sec": 7200.0}) == tool._MAX_CALL_TIMEOUT
    # A call can never exceed its own task's declared budget.
    for budget in (300.0, 600.0, 900.0, 1800.0, 3600.0, 7200.0):
        assert tool.call_timeout({"agent_timeout_sec": budget}) <= budget

    # Floor: the two 300s tasks stay usable rather than getting 75s.
    assert tool.call_timeout({"agent_timeout_sec": 300.0}) == tool._MIN_CALL_TIMEOUT
    # Absent / malformed budgets fall back, never crash.
    for ctx in ({}, {"agent_timeout_sec": None}, {"agent_timeout_sec": "x"},
                {"agent_timeout_sec": 0}, {"agent_timeout_sec": -5}):
        assert tool.call_timeout(ctx) == tool._MIN_CALL_TIMEOUT


@_needs_dataset
def test_the_timeout_hierarchy_is_strictly_ordered_outermost_last():
    """Every layer's deadline must exceed the one it wraps, at EVERY task budget.

    An inverted pair makes the inner layer dead code: the outer kill fires first,
    so the inner timeout's partial output and `timed_out` semantics are
    unreachable. Measured at the 180s outer / 300s inner inversion: 134 timeouts,
    108 of them on commands as trivial as `echo "hello"`. And at the earlier
    global 180s outer, all 402 killed calls on trajectories_full1 carried the
    OUTER message, never the tool's own — only the inner one knows the task's
    declared budget and can return partial output.

    Checked per-task rather than only against the constant, because the inner
    ceiling is now derived from each task's declared budget.
    """
    import sys

    sys.path.insert(0, str(_FW))
    from ouroboros.core import patch as patch_mod
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    overrides = patch_mod.load_patch_config(
        str(_FW / "patch" / "skills_patch" / "__init__.py")
    )["config_overrides"]
    outer = overrides["worker"]["executor"]["synthesized_tool_timeout"]

    tasks = SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"}).load()
    for t in tasks:
        inner = tool.call_timeout(t.context)
        assert inner < outer, (
            f"{t.context['item_id']}: inner per-call ceiling {inner}s is not "
            f"below the outer framework deadline {outer}s, so the inner one "
            f"can never fire"
        )
    # And the bracket the per-task value is drawn from stays inside the outer one,
    # so a future task with a larger budget cannot invert the pair either.
    assert tool._MIN_CALL_TIMEOUT <= tool._MAX_CALL_TIMEOUT < outer


def test_sampling_alignment_is_patch_local_and_does_not_leak():
    """temperature 0 + maxeffort thinking must apply to skills ONLY.

    Upstream runs SkillsBench deterministically with reasoning at max effort
    (every official gemini-3.5-flash trial dir is suffixed ``-maxeffort``). Those
    two leaves belong in this patch's models.yaml, not in configs/models.yaml,
    or every other dataset's baseline moves with them.
    """
    import sys

    import yaml

    sys.path.insert(0, str(_FW))
    from ouroboros.core import patch as patch_mod

    overrides = patch_mod.load_patch_config(
        str(_FW / "patch" / "skills_patch" / "__init__.py")
    )["config_overrides"]
    assert overrides["llm"]["temperature"] == 0.0
    budget = overrides["llm"]["thinking"]["budget_tokens"]
    assert budget > 8192, "maxeffort means a large budget, not the 1024 default"

    # Reasoning tokens are drawn from the SAME max_tokens budget as the answer,
    # so a budget at max_tokens starves the response.
    global_models = yaml.safe_load(
        (_FW / "configs" / "models.yaml").read_text(encoding="utf-8"))
    assert budget < global_models["llm"]["max_tokens"]

    # The global file must NOT have been edited to achieve this.
    assert global_models["llm"]["temperature"] == 0.7
    assert global_models["llm"]["thinking"] is None

    # The Executor's per-phase cap would otherwise override the llm-level budget
    # on exactly the turns that do the work (it supplies its own extra_body, and
    # LLMClient injects the llm-level value with setdefault).
    assert overrides["worker"]["executor"]["thinking_budget_tokens"] == budget


@_needs_dataset
def test_verifier_honors_each_task_declared_timeout():
    """A flat 1800s was 15x the budget on the tightest tasks.

    Upstream leaves ``verifier.override_timeout_sec`` / ``max_timeout_sec`` null,
    so the frontmatter value is operative. Giving a verifier 15x its budget can
    turn one upstream would have killed into one that eventually answers.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_to")
    assert verify.verifier_timeout(_TASKS / "flood-risk-analysis") == 240
    assert verify.verifier_timeout(_TASKS / "citation-check") > 0
    for t in sorted(_TASKS.iterdir()):
        if t.is_dir():
            assert 120 <= verify.verifier_timeout(t) <= 1800, t.name
    # A task dir with no task.md must still be gradable, on the fallback.
    assert verify.verifier_timeout(_TASKS / "does-not-exist") == \
        verify._DEFAULT_VERIFIER_TIMEOUT


# ── Damaged environments must fail FAST, not rebuild ─────────────────────────
def test_a_failed_build_is_remembered_instead_of_re_attempted(tmp_path,
                                                              monkeypatch):
    """A build that failed once fails the same way, so retrying only burns time.

    The `damaged` status was already being WRITTEN and never read back, so every
    later call re-entered a multi-minute build under a shared lock. 20 of 71
    tasks were damaged, and with 4 tasks in flight their rebuilds are what made
    108 trivial commands (`echo "hello"`, `pwd`, `ls -la /root`) hit the deadline.
    """
    calls = {"n": 0}

    def never_builds(task_dir, item_id):
        calls["n"] += 1
        return None, "/root", "build-failed:run(exit=100) E: Unable to locate package nope"

    monkeypatch.setattr(te, "ensure_task_rootfs", never_builds)
    ctx = {"item_id": "unbuildable", "task_dir": str(tmp_path / "pkg"),
           "work_dir": str(tmp_path / "ws")}

    first = tool.attach_or_create(te, "unbuildable", ctx["task_dir"], ctx)
    assert first[0] is None and "env_missing" in first[2]
    assert calls["n"] == 1

    # Second and third calls must be served from the recorded failure.
    for _ in range(2):
        again = tool.attach_or_create(te, "unbuildable", ctx["task_dir"], ctx)
        assert again[0] is None
        assert "env_missing" in again[2]
    assert calls["n"] == 1, (
        f"the build was re-attempted {calls['n']} times; a remembered failure "
        f"must be returned without rebuilding"
    )

    # The recorded reason still reaches the agent, not a bare "damaged".
    assert "Unable to locate package nope" in again[2]

    # A DIFFERENT task sharing the workspace dir must still get its own attempt,
    # so the memo cannot suppress an unrelated task's build.
    other = tool.attach_or_create(te, "other-item", ctx["task_dir"],
                                  dict(ctx, item_id="other-item"))
    assert other[0] is None
    assert calls["n"] == 2


def test_the_build_lock_is_per_rootfs_not_global():
    """A failed or slow build concerns ONE task, so it must not block others.

    The lock existed to stop two callers replaying the same Dockerfile into the
    same cache dir. Scoped globally it also serialized unrelated tasks: 5 tasks
    whose environments were healthy still timed out on trivial commands because
    another task held the shared lock through an apt install.
    """
    sb = te.load_sandbox()
    a = te.taskenv_cache_dir(sb, "task-a", "deadbeef")
    b = te.taskenv_cache_dir(sb, "task-b", "deadbeef")
    lock_a = te.build_lock_path(sb, a)
    lock_b = te.build_lock_path(sb, b)
    assert lock_a != lock_b, "two tasks must not share one build lock"
    # The lock must sit OUTSIDE the dir the build renames into place.
    assert a not in lock_a.parents and lock_a.parent == a.parent
    # Same task + same context digest still shares a lock, which is the case the
    # lock exists for.
    assert te.build_lock_path(sb, te.taskenv_cache_dir(sb, "task-a", "deadbeef")) == lock_a


def test_build_failure_logs_keep_the_line_that_names_the_failing_step():
    """A 3-line/220-char tail is always apt/pip boilerplate.

    That cap alone is why 4 build failures could not be classified: the line
    naming the package or wheel sits well above the final summary, so the note
    retained only "E: Sub-process /usr/bin/dpkg returned an error code (1)".
    """
    apt_log = "\n".join(
        ["Reading package lists...", "Building dependency tree..."]
        + [f"Setting up filler{i} (1.0) ..." for i in range(40)]
        + ["dpkg: error processing package python3-minimal (--configure):",
           " installed python3-minimal package post-installation script returned 1",
           "Errors were encountered while processing:", " python3-minimal",
           "E: Sub-process /usr/bin/dpkg returned an error code (1)"]
    )
    excerpt = te.build_log_excerpt(apt_log)
    assert "python3-minimal" in excerpt, "the failing package must survive"
    assert "E: Sub-process" in excerpt, "the tail must survive too"
    assert len(excerpt) > 220, "the old cap could not hold both"
    assert len(excerpt) <= te._BUILD_LOG_MAX_CHARS + 3

    # A pip failure's identifying line is even further from the end.
    pip_log = "\n".join(
        ["Collecting seisbench", "ERROR: Could not find a version that satisfies "
         "the requirement obspy>=1.4.2"]
        + [f"  irrelevant progress line {i}" for i in range(50)]
        + ["note: This error originates from a subprocess, and is likely not a "
           "problem with pip."]
    )
    pip_excerpt = te.build_log_excerpt(pip_log)
    assert "obspy>=1.4.2" in pip_excerpt

    # Empty / whitespace output must not raise or fabricate content.
    assert te.build_log_excerpt("") == ""
    assert te.build_log_excerpt("   \n  \n") == ""


# ── Where the deliverable must land (the host-path trap) ─────────────────────
@_needs_dataset
def test_the_query_states_the_in_container_workdir_and_disowns_the_host_path():
    """The runtime advertises a HOST scratch path to an agent inside a chroot.

    ``worker.py`` appends ``work_dir: /tmp/sea/cache/<item_id>`` to every executor
    subtask. Inside the task's rootfs that string resolves somewhere no verifier
    reads: hvac-control wrote all FIVE required JSON deliverables there with
    correct content and scored 0. worker.py is core and out of scope for a
    dataset patch, and the line is rendered from the Executor's own ``_work_dir``
    rather than from ``Task.context``, so ``tool_only_keys`` cannot suppress it.
    The loader's query must therefore name the real in-container directory and
    say what that /tmp path is not.
    """
    import sys

    sys.path.insert(0, str(_FW))
    from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader

    tasks = SkillsBenchLoader({"data_path": str(_TASKS), "id_field": "item_id"}).load()
    by_id = {t.context["item_id"]: t for t in tasks}

    from patch.skills_patch.dataloader import skills_loader

    scratch = skills_loader._host_scratch_root()
    for t in tasks:
        q = t.query
        assert scratch in q and "HOST" in q, (
            f"{t.context['item_id']}: the query must disown the host scratch path"
        )
        # The in-container workdir must be the one the BUILD lands on, so the
        # tool, the verifier and the prompt cannot disagree.
        expected = te.dockerfile_workdir(Path(t.context["task_dir"]))
        assert f"working directory is {expected}" in q, t.context["item_id"]

    # Spot-check both WORKDIR shapes against the Dockerfiles.
    assert "working directory is /root" in by_id["citation-check"].query
    app_tasks = [i for i, t in by_id.items()
                 if te.dockerfile_workdir(Path(t.context["task_dir"])) == "/app"]
    assert app_tasks, "expected some tasks to declare WORKDIR /app"
    assert "working directory is /app" in by_id[app_tasks[0]].query

    # hvac-control is the measured victim: its five deliverables must be named.
    hvac = by_id["hvac-control"].query
    for name in ("estimated_params.json", "tuned_gains.json", "metrics.json"):
        assert name in hvac


def test_the_agent_is_told_about_untouched_deliverables_while_it_can_still_fix_it(
    tmp_path,
):
    """The same fact reached the Judge afterwards, which is too late to act on.

    27 of 42 non-passing tasks never wrote the deliverable at all. The check runs
    against the rootfs the tool just executed in, so it reports the state grading
    will actually read.
    """
    rootfs = tmp_path / "rootfs"
    (rootfs / "root").mkdir(parents=True)
    ctx = {"delivery_contract": {"required_paths": ["/root/answer.json",
                                                    "/root/report.md"]}}

    warning = tool.delivery_reminder(rootfs, ctx)
    assert "/root/answer.json" in warning and "/root/report.md" in warning
    assert "DELIVERY CHECK" in warning

    # Writing one leaves only the other outstanding.
    (rootfs / "root" / "answer.json").write_text("{}")
    partial = tool.delivery_reminder(rootfs, ctx)
    assert "/root/answer.json" not in partial
    assert "/root/report.md" in partial

    # All present => silence, so a finished task pays nothing for the check.
    (rootfs / "root" / "report.md").write_text("#")
    assert tool.delivery_reminder(rootfs, ctx) == ""

    # A task with no declared paths is unaffected, and a malformed contract must
    # not raise: this is a reminder, never a gate.
    assert tool.delivery_reminder(rootfs, {}) == ""
    assert tool.delivery_reminder(rootfs, {"delivery_contract": "nonsense"}) == ""
    assert tool.delivery_reminder(
        rootfs, {"delivery_contract": {"required_paths": ["relative/path"]}}) == ""


# ── Reward reading ───────────────────────────────────────────────────────────
def test_reward_is_read_verbatim_with_no_ctrf_derived_partial_credit(tmp_path):
    """reward.txt is the ONLY scoring channel, exactly as upstream reads it.

    Upstream's runner does a bare ``float(reward_path.read_text())``
    (``skillsbench_agentbeats/worker.py``). 79 of the 87 verifiers write a
    literal 1/0 there, so deriving a fraction from ctrf.json would award partial
    credit upstream does NOT award — inflating our number rather than aligning
    it. This pins that a binary reward.txt stays binary even when ctrf.json
    shows most assertions passing.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_rw")

    class FakeWs:
        root = tmp_path

    logs = tmp_path / "logs" / "verifier"
    logs.mkdir(parents=True)
    (logs / "reward.txt").write_text("0\n")
    (logs / "ctrf.json").write_text(
        '{"results": {"summary": {"passed": 8, "tests": 9}}}')

    assert verify._read_reward(FakeWs()) == 0.0, "must not be lifted to 8/9"
    assert verify._read_ctrf(FakeWs()) == (8, 9), "but must be visible as a note"

    # A fractional reward a verifier DID write is preserved, not rounded.
    (logs / "reward.txt").write_text("0.833\n")
    assert verify._read_reward(FakeWs()) == 0.833

    # Missing / malformed files are reported as absent, never as a zero score.
    (logs / "reward.txt").unlink()
    assert verify._read_reward(FakeWs()) is None
    (logs / "ctrf.json").write_text("not json")
    assert verify._read_ctrf(FakeWs()) is None


# REMOVED: test_only_the_tasks_whose_verifiers_write_a_fraction_can_score_partial.
# It re-implemented a regex scanner over all 87 upstream verifiers and asserted a
# snapshot of the DATASET's content (`len(fractional) <= 12`, plus named tasks) —
# it tested upstream data, not this repo, so a dataset refresh would fail it while
# nothing here regressed. The thing we actually own — that our reader never
# invents partial credit from ctrf.json — is asserted directly just above, in
# test_reward_is_read_verbatim_with_no_ctrf_derived_partial_credit.


@_needs_dataset
def test_load_sensitive_verifiers_are_flagged_by_shape_not_by_task_id():
    """paratransit-routing's bar is ceil(reference * 0.95) where `reference` is an
    OR-Tools solve run under a 300s budget AT GRADING TIME, so the bar moves with
    machine load: the same artifact scored 0 under contention and 7/7 PASS on a
    quiet re-run. Such a task must be reported distinctly, and the rule must key
    on source shape so a new task of the same shape is caught too.
    """
    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py", "_verify_ls")
    flagged = {
        t.name for t in sorted(_TASKS.iterdir())
        if t.is_dir() and verify.load_sensitive_reasons(t)
    }
    assert "paratransit-routing" in flagged
    assert "parallel-tfidf-search" in flagged, "asserts a >=1.5x measured speedup"
    # citation-check compares against literal constants: nothing to measure.
    assert not verify.load_sensitive_reasons(_TASKS / "citation-check")
    assert len(flagged) < 15, (
        f"the rule must stay specific to measured pass bars, flagged {len(flagged)}"
    )


# ── Search-engine lookups are refused, package installs are not ──────────────
# Measured over the 47-item run: 21 items sent the agent to a search engine and
# none of them got through that way. azure-bgp-oscillation-route-leak queried the
# literal verifier filename ("oscillation_report.json") and its own task name;
# financial-modeling-qa searched "ModelOff 2016 Roll the Dice", the published
# answer to the question it was told to compute from /root/data.xlsx.
@pytest.mark.parametrize("script", [
    'curl -s "https://html.duckduckgo.com/html/?q=oscillation_report.json"',
    'python3 -c "import urllib.request; urllib.request.urlopen('
    '\'https://www.bing.com/search?q=x\')"',
    'curl "https://www.google.com/search?q=modeloff+roll+the+dice"',
    'curl https://scholar.google.com/scholar?q=wyckoff',
    'curl -s "https://search.yahoo.com/search?p=x"',
])
def test_search_engine_lookups_are_blocked(script):
    assert tool._blocks_search_engine(script)
    assert "not available from this task's environment" in tool.run(script=script)


@pytest.mark.parametrize("script", [
    "pip install pymatgen==2024.3.1",
    "apt-get update && apt-get install -y libxml2",
    "git clone https://github.com/AI4EPS/GaMMA.git",
    "wget https://example.org/data/traces.tar.gz",
    "python3 -c \"import pandas as pd; print(pd.read_excel('/root/data.xlsx'))\"",
    "ls -l /root/answer.txt",
])
def test_installs_and_task_work_are_untouched(script):
    """FALSE-POSITIVE GUARD: the tasks' own Dockerfiles need the network, so the
    block is by destination. Replayed over all 11797 real run_task_bash calls of
    the 47-item run it catches 188 (1.6%) and zero installs."""
    assert not tool._blocks_search_engine(script)


# ── A live sandbox's leftovers must not break the grading clone ───────────────
def test_clone_tree_survives_pipes_and_sockets(tmp_path):
    """react-performance-debugging lost its score to this: the verifier clones the
    rootfs the agent worked in, and a dev server had left an IPC pipe behind, so
    ``copytree`` died with ``[Errno 6] No such device or address`` on
    ``/tmp/tsx-0/49.pipe``. The run was recorded status=error with no objective
    anchor, over a file no grader reads.
    """
    import shutil
    import socket

    sb = _load(_TOOLS / "_taskenv.py", "_skills_taskenv_clone").load_sandbox()

    base = tmp_path / "base"
    (base / "tmp" / "tsx-0").mkdir(parents=True)
    (base / "root").mkdir()
    (base / "root" / "answer.txt").write_text("42")
    os.mkfifo(base / "tmp" / "tsx-0" / "49.pipe")
    sock = socket.socket(socket.AF_UNIX)
    sock.bind(str(base / "tmp" / "app.sock"))
    os.symlink("/root/answer.txt", base / "link")
    os.symlink("/nonexistent", base / "dangling")

    # The regression this pins: the stdlib default still raises here.
    with pytest.raises(shutil.Error):
        shutil.copytree(base, tmp_path / "plain", symlinks=True)

    dst = tmp_path / "clone"
    sb.clone_tree(base, dst)
    assert (dst / "root" / "answer.txt").read_text() == "42", "deliverable lost"
    assert (dst / "link").is_symlink() and (dst / "dangling").is_symlink()
    assert (dst / "tmp" / "tsx-0").is_dir(), "directory entry must survive"
    # A pipe/socket only means something while its process lives, and that
    # process is gone by clone time, so skipping is faithful, not lossy.
    assert not (dst / "tmp" / "tsx-0" / "49.pipe").exists()
    assert not (dst / "tmp" / "app.sock").exists()
