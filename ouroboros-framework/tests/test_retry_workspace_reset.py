"""Guards for ``reset_workspace``: the between-attempts environment reset.

WHY THIS EXISTS
---------------
A replan retry used to inherit the failed attempt's workspace. Measured on
SkillFlow's PPT-Formatting family: attempt 2 found attempt 1's
``*_cleaned.pptx`` already on disk, concluded the work was done, and re-submitted
the artifact that had just scored 0 — so the second attempt cost a full agent
budget and could not possibly change the score.

The hook is per-patch because only the tool knows what its environment IS. The
tests below therefore check the CONTRACT rather than one patch's implementation:

- every sandbox tool whose workspace persists across calls declares the hook,
  so a new patch cloned from an existing one cannot silently omit it;
- the hook actually removes the previous attempt's artifact;
- it is distinct from ``cleanup_workspace``, which fires at task END and must
  stay absent wherever the workspace is the graded submission.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

FRAMEWORK = Path(__file__).resolve().parent.parent
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))

#: (patch tool path, whether its workspace is the graded submission).
#: A submission workspace must NOT define cleanup_workspace; a scratch one may.
SANDBOX_TOOLS = [
    ("skillflow_patch/base_SOP/tools/run_task_bash.py", True),
    ("skills_patch/base_SOP/tools/run_task_bash.py", True),
    ("lifelong_patch/base_SOP/tools/run_bash.py", False),
]


def _load_tool(rel: str):
    path = FRAMEWORK / "patch" / rel
    spec = importlib.util.spec_from_file_location(f"_tool_{path.stem}_{abs(hash(rel))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("rel,is_submission", SANDBOX_TOOLS)
def test_every_persistent_sandbox_tool_declares_the_reset_hook(rel, is_submission):
    """The hook is what makes a retry a second ATTEMPT and not an inspection."""
    module = _load_tool(rel)
    hook = getattr(module, "reset_workspace", None)
    assert callable(hook), (
        f"{rel} keeps one writable workspace per task across calls, so a replan "
        f"retry inherits the previous attempt's files unless it defines "
        f"reset_workspace"
    )


@pytest.mark.parametrize("rel,is_submission", SANDBOX_TOOLS)
def test_submission_workspaces_still_refuse_the_end_of_task_cleanup(rel, is_submission):
    """Resetting between attempts must not become deleting the answer.

    The two hooks fire at different moments; conflating them would erase the
    workspace the offline verifier grades.
    """
    module = _load_tool(rel)
    has_cleanup = getattr(module, "cleanup_workspace", None) is not None
    if is_submission:
        assert not has_cleanup, (
            f"{rel}'s workspace IS the graded submission; a task-end "
            f"cleanup_workspace would delete the answer before it is scored"
        )
    else:
        assert has_cleanup, (
            f"{rel} grades by replaying the final script, so its scratch "
            f"workspace is expected to be swept at task end"
        )


@pytest.mark.parametrize("rel,is_submission", SANDBOX_TOOLS)
def test_reset_hook_removes_the_previous_attempts_artifact(rel, is_submission, tmp_path):
    """The reset must really delete the tree, not just re-publish state.

    Driven through the tool's own ``work_dir`` context key so the assertion holds
    whatever path scheme the patch uses.
    """
    module = _load_tool(rel)
    ctx = {"item_id": "reset-probe-item", "run_id": "reset-probe-run",
           "work_dir": str(tmp_path)}

    ws_dir = _workspace_dir(module, ctx)
    artifact = ws_dir / "rootfs" / "root" / "Deck_cleaned.pptx"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"attempt-1 output that scored zero")
    assert artifact.exists()

    module.reset_workspace(ctx)

    assert not artifact.exists(), (
        f"{rel}: reset_workspace left the previous attempt's artifact in place, "
        f"so the retry starts from a state where the deliverable already exists"
    )


def _workspace_dir(module, ctx) -> Path:
    """The workspace path this tool would use for ``ctx``.

    Each patch names its own resolver; both spellings are accepted rather than
    reaching into private state.
    """
    for attr in ("workspace_dir", "_workspace_dir"):
        resolver = getattr(module, attr, None)
        if resolver is None:
            continue
        loader = getattr(module, "_load_taskenv", None) or getattr(module, "_load_sandbox", None)
        return Path(resolver(loader(), ctx["item_id"], ctx))
    pytest.skip(f"{module.__name__} exposes no workspace path resolver")


def test_reset_is_a_noop_when_nothing_was_ever_created(tmp_path):
    """A retry after a failed provision must not raise on the way in."""
    module = _load_tool(SANDBOX_TOOLS[0][0])
    module.reset_workspace(
        {"item_id": "never-built", "run_id": "r1", "work_dir": str(tmp_path)}
    )


def test_reset_without_an_item_id_touches_nothing(tmp_path):
    """No identity means no workspace to attribute, so nothing may be deleted."""
    module = _load_tool(SANDBOX_TOOLS[0][0])
    canary = tmp_path / "canary.txt"
    canary.write_text("must survive")
    module.reset_workspace({"work_dir": str(tmp_path)})
    assert canary.exists(), "a context with no item_id must not delete anything"
