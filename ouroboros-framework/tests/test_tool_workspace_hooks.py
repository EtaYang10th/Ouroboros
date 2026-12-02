"""The workspace-hook seam: a tool declares its own resource scope.

Before this seam the core hardcoded ONE tool name (``run_bash``) and ONE patch's
workspace dirname (``lifelong-sandbox``). Consequences the tests below pin down:
- only that tool's calls were serialized, so a second patch's sandbox tool wrote
  into its single writable rootfs from parallel subtasks;
- only that tool's teardown could ever run.

Every tool here is written in the test, so nothing asserts a benchmark's
vocabulary — the point is that the CORE learns the key from the tool.
"""

from __future__ import annotations

from ouroboros.evolution.tool_registry import ToolEntry, ToolSource
from ouroboros.runtime.tool_hooks import (
    declares_cleanup,
    resource_key_for,
)

_DECLARED = '''\
__TOOL_META__ = {"name": "boxed", "workspace_scoped": True}


def workspace_resource_key(task_context):
    return "box:" + str(task_context.get("item_id", ""))


def cleanup_workspace(task_context):
    return None


def run(script=""):
    return ""
'''

_KEY_ONLY = '''\
__TOOL_META__ = {"name": "keeper", "workspace_scoped": True}


def workspace_resource_key(task_context):
    return "keep:" + str(task_context.get("item_id", ""))


def run(script=""):
    return ""
'''

_RAISES = '''\
__TOOL_META__ = {"name": "broken", "workspace_scoped": True}


def workspace_resource_key(task_context):
    raise RuntimeError("cannot resolve")


def run(script=""):
    return ""
'''


def _entry(path, *, name="boxed", provenance="base", scoped=True) -> ToolEntry:
    return ToolEntry(
        id=f"seed_{name}", name=name, description="d", source=ToolSource.USER,
        provenance=provenance, code_path=str(path), workspace_scoped=scoped,
    )


def _write(tmp_path, body, name="tool.py"):
    path = tmp_path / name
    path.write_text(body)
    return path


def test_declared_tool_supplies_its_own_key(tmp_path):
    entry = _entry(_write(tmp_path, _DECLARED))
    assert resource_key_for(entry, {"item_id": "a"}) == "box:a"
    assert resource_key_for(entry, {"item_id": "b"}) == "box:b"


def test_two_tools_get_their_own_keys(tmp_path):
    """The old hardcoded branch could only ever serialize one of these."""
    first = _entry(_write(tmp_path, _DECLARED, "a.py"))
    second = _entry(_write(tmp_path, _KEY_ONLY, "b.py"), name="keeper")
    assert resource_key_for(first, {"item_id": "x"}) == "box:x"
    assert resource_key_for(second, {"item_id": "x"}) == "keep:x"


def test_teardown_is_opt_in_separately_from_the_key(tmp_path):
    """A tool whose workspace IS the submission declares the key and no cleanup."""
    assert declares_cleanup(_entry(_write(tmp_path, _DECLARED, "a.py"))) is True
    keeper = _entry(_write(tmp_path, _KEY_ONLY, "b.py"), name="keeper")
    assert declares_cleanup(keeper) is False
    assert resource_key_for(keeper, {"item_id": "x"}) == "keep:x"


def test_undeclared_tool_is_never_imported(tmp_path):
    """No declaration => parallel, exactly as every tool behaved before."""
    path = _write(tmp_path, _DECLARED)
    entry = _entry(path, scoped=False)
    assert resource_key_for(entry, {"item_id": "a"}) is None
    assert declares_cleanup(entry) is False


def test_evolved_tool_cannot_opt_itself_in(tmp_path):
    """THE trust boundary: LLM-written code is not imported into this process.

    Resolving a key must happen before dispatch (the key IS the lock the
    dispatch waits on), so it cannot be asked of the sandboxed subprocess. Only
    human-authored base seeds may therefore be imported here.
    """
    entry = _entry(_write(tmp_path, _DECLARED), provenance="evolved")
    assert resource_key_for(entry, {"item_id": "a"}) is None
    assert declares_cleanup(entry) is False


def test_a_failing_hook_degrades_to_parallel(tmp_path):
    """A broken hook must not fail the call; it loses only serialization."""
    entry = _entry(_write(tmp_path, _RAISES), name="broken")
    assert resource_key_for(entry, {"item_id": "a"}) is None


def test_missing_code_path_and_missing_file_are_safe(tmp_path):
    no_path = ToolEntry(
        id="t", name="native", description="d", source=ToolSource.USER,
        provenance="base", workspace_scoped=True,
    )
    assert resource_key_for(no_path, {}) is None
    absent = _entry(tmp_path / "gone.py")
    assert resource_key_for(absent, {}) is None


def test_edited_tool_is_re_read_not_served_stale(tmp_path):
    """The module cache is keyed on mtime, so a changed key takes effect."""
    path = _write(tmp_path, _DECLARED)
    entry = _entry(path)
    assert resource_key_for(entry, {"item_id": "a"}) == "box:a"
    path.write_text(_DECLARED.replace('"box:"', '"moved:"'))
    import os
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000))
    assert resource_key_for(entry, {"item_id": "a"}) == "moved:a"
