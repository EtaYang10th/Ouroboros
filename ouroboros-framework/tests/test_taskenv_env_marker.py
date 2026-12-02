"""What keeps a Dockerfile's ENV alive past the build that declared it.

A Dockerfile's ``ENV`` applies to the RUN lines that follow it, but a process
environment cannot survive into a filesystem, so the built rootfs used to carry no
trace of it: the replay held ``env_extra`` in a local variable and dropped it on
return. The agent's shell and the grader each start a fresh process against a
CLONE of that rootfs, so both began on the sandbox's default PATH.

Consequence, measured: 13 of the 87 SkillsBench Dockerfiles (and 8 of 16 in the
SkillFlow probe) install their dependencies into a venv and expose it with
``ENV PATH="/opt/venv/bin:$PATH"``. Those images built fine and then handed the
agent a shell where the venv's python was invisible, so every import of a package
the build had just installed raised ModuleNotFoundError — an environment defect
that reads as an agent failure.

The fix mirrors ``WORKDIR_MARKER``: the build writes its accumulated ENV into the
rootfs as ``ENV_MARKER`` (JSON), and the three consumers read it back. These tests
pin the three things that make that work:

1. the value that lands in the marker is the EXPANDED one, so ``${PATH}`` is
   already the absolute list and a reader must not expand it a second time;
2. a rootfs built before the marker existed, or one whose marker was truncated,
   still runs and still grades — ``read_env_marker`` returns ``{}`` and never
   raises;
3. end to end, an ``ENV`` in the Dockerfile is visible to the agent's own shell.

Case 3 needs a real userns+chroot build, so it is behind ``@pytest.mark.sandbox``
plus the ``--run-sandbox`` gate (see ``tests/conftest.py``). Everything else is
hermetic.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

_FW = Path(__file__).resolve().parents[1]
if str(_FW) not in sys.path:
    sys.path.insert(0, str(_FW))

from ouroboros.core import rootless, taskenv  # noqa: E402

_TOOLS = _FW / "patch" / "skills_patch" / "base_SOP" / "tools"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sandbox_ok() -> bool:
    # The probe forks `unshare`; every test it guards is marked `sandbox` and
    # would be skipped anyway, so do not pay for it in a default run.
    if not os.environ.get("OURO_TESTS_RUN_SANDBOX"):
        return False
    try:
        return rootless.sandbox_available()
    except Exception:  # noqa: BLE001
        return False


_needs_sandbox = pytest.mark.skipif(
    not _sandbox_ok(), reason="userns+chroot sandbox not available on this box"
)


# ── The marker's contents ────────────────────────────────────────────────────
def test_the_marker_records_an_already_expanded_absolute_path(tmp_path):
    """``ENV PATH="/opt/venv/bin:$PATH"`` must land as an absolute list.

    A reader that expanded the marker a second time would have nothing left to
    substitute, and would be free to mangle a literal ``$`` a task chose to set.
    So expansion happens exactly once, during the replay, and the marker holds
    the result.
    """
    env = {}
    env.update(dict(taskenv._parse_env('PATH="/opt/venv/bin:${PATH}"', env)))
    taskenv.write_env_marker(tmp_path, env)

    read_back = taskenv.read_env_marker(tmp_path)
    assert read_back["PATH"].startswith("/opt/venv/bin:")
    assert "${PATH}" not in read_back["PATH"] and "$PATH" not in read_back["PATH"]
    # The tail is the sandbox's own default, so the marker and the shell that
    # consumes it cannot disagree about what an unset PATH meant.
    assert rootless.DEFAULT_PATH in read_back["PATH"]

    # Expanding again is a no-op, which is what makes the "read it straight"
    # contract safe rather than merely conventional.
    assert taskenv._expand_env(read_back["PATH"], {}) == read_back["PATH"]


def test_the_replay_returns_the_env_it_accumulated(tmp_path):
    """The env has to leave ``_replay``, or the publish point has nothing to write.

    This is the defect in its smallest form: the value existed, was used for the
    build's own RUN lines, and was then discarded at the return.
    """
    directives = [
        ("ENV", "VENV=/opt/venv"),
        ("ENV", 'PATH="$VENV/bin:${PATH}"'),
        ("ENV", "FOO=bar"),
        ("WORKDIR", "/app"),
    ]

    class FakeWs:
        root = tmp_path

        def run(self, *_a, **_k):
            return rootless.RunResult(0, "", False)

    ok, workdir, env, note = taskenv._replay(FakeWs(), tmp_path, directives)
    assert ok and note == ""
    assert workdir == "/app"
    assert env["FOO"] == "bar"
    assert env["PATH"].startswith("/opt/venv/bin:"), env["PATH"]

    # A build that FAILS still reports what it had accumulated, so a note about a
    # PATH-dependent failure is diagnosable.
    assert len(taskenv._replay(FakeWs(), tmp_path, directives)) == 4


def test_a_build_with_no_env_lines_publishes_an_empty_marker(tmp_path):
    """An empty marker and a missing one must behave identically downstream."""
    taskenv.write_env_marker(tmp_path, {})
    assert taskenv.read_env_marker(tmp_path) == {}


# ── Absent / damaged markers must not break an existing rootfs ────────────────
def test_a_missing_or_damaged_marker_reads_as_empty_and_never_raises(tmp_path):
    """The 14G of rootfs already on disk was built before this marker existed.

    Those environments must stay runnable and gradable, so every failure to read
    degrades to "no recorded ENV" rather than to an exception in the agent's tool
    or in the grader.
    """
    # Never written.
    assert taskenv.read_env_marker(tmp_path) == {}
    # A path that is not a directory at all.
    assert taskenv.read_env_marker(tmp_path / "nope" / "deeper") == {}
    assert taskenv.read_env_marker("") == {}

    marker = tmp_path / taskenv.ENV_MARKER
    for damaged in ("", "   ", "not json", "{truncated", "[1, 2]", '"a string"',
                    "null", "123"):
        marker.write_text(damaged, encoding="utf-8")
        assert taskenv.read_env_marker(tmp_path) == {}, damaged

    # A directory where the marker file should be: still a read error, still {}.
    marker.unlink()
    marker.mkdir()
    assert taskenv.read_env_marker(tmp_path) == {}
    marker.rmdir()

    # Non-string values are coerced rather than dropped, because Workspace.run
    # stringifies env values anyway and losing one silently is worse.
    marker.write_text(json.dumps({"N": 3, "EMPTY": "", "": "no-name"}),
                      encoding="utf-8")
    got = taskenv.read_env_marker(tmp_path)
    assert got == {"N": "3", "EMPTY": ""}, got


def test_writing_a_marker_into_an_unwritable_place_is_not_fatal(tmp_path):
    """A rootfs that builds but cannot record its ENV is still a usable rootfs."""
    taskenv.write_env_marker(tmp_path / "does" / "not" / "exist", {"A": "1"})
    # Unserialisable values must not abort the publication either.
    taskenv.write_env_marker(tmp_path, {"A": object()})


# ── Every consumer reads it ──────────────────────────────────────────────────
def test_all_three_stages_read_the_marker_back():
    """Build, agent shell and grader must agree, or a task is graded elsewhere.

    The build writes it; the agent's ``run_task_bash`` and the offline verifier's
    two ``ws.run`` calls (test.sh and the oracle control) must each feed it back
    as ``env_extra``. If one of the three drops it, that stage silently runs on a
    different PATH than the other two.
    """
    tool_src = (_TOOLS / "run_task_bash.py").read_text(encoding="utf-8")
    assert "read_env_marker" in tool_src, (
        "the agent's shell must start on the ENV the build ended on"
    )

    verify = _load(_FW / "patch" / "skills_patch" / "verify_skills.py",
                   "_verify_env_marker")
    verify_src = (_FW / "patch" / "skills_patch" / "verify_skills.py").read_text(
        encoding="utf-8")
    assert callable(verify.build_env)
    # Both graded shells: the verifier's test.sh and the oracle positive control.
    assert verify_src.count("env_extra=build_env(ws)") == 2, (
        "test.sh and oracle/solve.sh must both run under the build's ENV, or the "
        "control stops being a control"
    )

    # A workspace with no marker gives the grader an empty dict, not a crash.
    class FakeWs:
        root = "/nonexistent-rootfs"

    assert verify.build_env(FakeWs()) == {}


def test_the_marker_is_a_sibling_of_the_workdir_marker():
    """Both are published under the same atomic rename, so they cannot desync."""
    import inspect

    src = inspect.getsource(taskenv._build_and_publish)
    assert "WORKDIR_MARKER" in src and "write_env_marker" in src
    # Written to the PARTIAL dir, so a reader never sees a rootfs with one and
    # not the other.
    assert "partial.rename(cache)" in src
    assert src.index("write_env_marker") < src.index("partial.rename(cache)")


# ── End to end, in a real sandbox ─────────────────────────────────────────────
def _env_task(tmp_path: Path, dockerfile: str) -> Path:
    """A minimal task package whose Dockerfile only declares ENV."""
    task_dir = tmp_path / "env-probe"
    env_dir = task_dir / "environment"
    env_dir.mkdir(parents=True)
    (env_dir / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    return task_dir


@pytest.mark.sandbox
@_needs_sandbox
def test_the_agent_shell_sees_an_env_the_dockerfile_declared(tmp_path):
    """``ENV FOO=bar`` at build time must be ``$FOO`` == ``bar`` at agent time.

    Runs through the real seam the agent uses (``run_task_bash.run``), against a
    rootfs actually built by the replay, because the defect lived precisely in the
    handoff between those two.
    """
    tool = _load(_TOOLS / "run_task_bash.py", "_env_marker_tool")
    task_dir = _env_task(
        tmp_path,
        "FROM ubuntu:24.04\n"
        "ENV FOO=bar\n"
        'ENV PATH="/opt/venv/bin:${PATH}"\n'
        "WORKDIR /root\n",
    )
    ctx = {
        "item_id": "env-probe",
        "task_dir": str(task_dir),
        "work_dir": str(tmp_path / "ws"),
        "run_id": "env-marker-run",
    }

    out = tool.run(script="echo FOO=$FOO; echo PATH=$PATH", task_context=ctx)
    assert "exit code: 0" in out, out[:600]
    assert "FOO=bar" in out, out[:600]
    # The venv prefix must be FIRST, which is the whole point of the ENV line.
    assert "PATH=/opt/venv/bin:" in out, out[:600]
    assert "${PATH}" not in out, "the marker held an unexpanded value"


@pytest.mark.sandbox
@_needs_sandbox
def test_the_built_rootfs_carries_the_marker_next_to_the_workdir_one(tmp_path):
    """The cache published by a real build must hold both markers."""
    task_dir = _env_task(
        tmp_path, "FROM ubuntu:24.04\nENV WHO=ouroboros\nWORKDIR /app\n"
    )
    # The skills namespace on purpose: it already has a prepared base on this
    # box, and a private namespace would rebuild that 619MB apt/uv layer just to
    # assert where two marker files land.
    rootfs, workdir, err = taskenv.ensure_task_rootfs(
        task_dir, "env-probe-marker", namespace="skillsbench"
    )
    assert err == "", err
    assert workdir == "/app"
    assert (rootfs / taskenv.WORKDIR_MARKER).exists()
    assert taskenv.read_env_marker(rootfs)["WHO"] == "ouroboros"

    # A CLONE inherits it, which is what the agent and the grader actually read.
    clone = tmp_path / "clone"
    rootless.clone_tree(rootfs, clone)
    assert taskenv.read_env_marker(clone)["WHO"] == "ouroboros"


# ── The namespace parameter ──────────────────────────────────────────────────
def test_the_namespace_separates_one_datasets_cache_from_anothers():
    """Two benchmarks can ship an item of the same name with different images."""
    sb = taskenv.load_sandbox()
    a = taskenv.taskenv_cache_dir(sb, "ocr-extract", "deadbeef", "skillsbench")
    b = taskenv.taskenv_cache_dir(sb, "ocr-extract", "deadbeef", "skillflow")
    assert a != b
    assert a.parent.name == "skillsbench" and b.parent.name == "skillflow"
    # And the per-rootfs build locks stay separate, so one dataset's slow build
    # cannot block the other's.
    assert taskenv.build_lock_path(sb, a) != taskenv.build_lock_path(sb, b)


def test_the_skills_shim_pins_the_namespace_the_existing_cache_was_built_with():
    """Renaming it would orphan every rootfs already on disk rather than reuse it.

    ``run_task_bash`` and ``verify_skills`` both load this file BY PATH, so it has
    to stay a module; the namespace binding is the only thing it adds.
    """
    shim = _load(_TOOLS / "_taskenv.py", "_env_marker_shim")
    assert shim.NAMESPACE == "skillsbench"

    sb = shim.load_sandbox()
    assert shim.taskenv_cache_dir(sb, "citation-check", "deadbeef") == (
        sb.rootfs_cache() / "skillsbench" / "citation-check-deadbeef"
    )

    # The callers reach for these by name, underscore ones included, and
    # `import *` would not have carried them.
    for name in ("WORKDIR_MARKER", "ENV_MARKER", "DEFAULT_WORKDIR", "slug",
                 "load_sandbox", "read_env_marker", "ensure_task_rootfs",
                 "dockerfile_workdir", "install_skills", "skill_specs",
                 "classify_unsupported", "context_digest", "build_lock_path",
                 "build_log_excerpt", "parse_dockerfile", "SUPPORTED_BASES",
                 "_HOST_PID_VIEW_ITEMS", "_PREP_PIP", "_parse_env", "_do_copy",
                 "_copy_from_image", "_expand_env"):
        assert hasattr(shim, name), f"the shim dropped {name}"

    assert shim.ENV_MARKER == taskenv.ENV_MARKER
    assert shim._HOST_PID_VIEW_ITEMS is taskenv._HOST_PID_VIEW_ITEMS


def test_the_unbuildable_base_is_not_quietly_added_to_supported():
    """``skillevlove/harbor-cli-openhands:ubuntu24.04`` does not exist on Docker Hub.

    Its registry returns 401 and the Hub API 404, so declaring it supported would
    turn an infra-skip into a build that fails deep inside skopeo and reads as an
    agent problem.
    """
    assert "skillevlove/harbor-cli-openhands:ubuntu24.04" not in \
        taskenv.SUPPORTED_BASES
    assert taskenv.classify_unsupported(
        "skillevlove/harbor-cli-openhands:ubuntu24.04"
    ).startswith("unsupported-base:")
