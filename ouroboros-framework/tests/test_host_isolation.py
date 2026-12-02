"""Host-executed agent code must not see other tasks, the asset pool or secrets."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from ouroboros.core import host_isolation
from ouroboros.core.host_isolation import IsolationPolicy
from ouroboros.core.sandbox import Sandbox
from ouroboros.evolution.tool_registry import ToolEntry, ToolRegistry, ToolSource
from ouroboros.runtime.worker import Executor

pytestmark = pytest.mark.skipif(
    not host_isolation.available(), reason="user namespaces unavailable"
)


@pytest.fixture
def layout(tmp_path):
    secret_root = tmp_path / "secret"
    (secret_root / "other_task").mkdir(parents=True)
    (secret_root / "other_task" / "answer.txt").write_text("42")
    work = secret_root / "mine"
    work.mkdir()
    (work / "input.txt").write_text("mine")
    return secret_root, work


def test_masked_dir_is_empty_but_own_work_dir_is_visible(layout, monkeypatch):
    secret_root, work = layout
    policy = IsolationPolicy(mask=(str(secret_root),))
    monkeypatch.setattr(host_isolation, "policy", lambda: policy)
    import asyncio

    sandbox = Sandbox(work_dir=str(work))
    code = (
        "import os\n"
        f"print(sorted(os.listdir({str(secret_root)!r})))\n"
        "print(open('input.txt').read())\n"
        "open('out.txt','w').write('x')\n"
    )
    result = asyncio.run(sandbox.execute(code))
    assert result.success, result.stderr
    assert "other_task" not in result.stdout
    assert "mine" in result.stdout
    assert (work / "out.txt").read_text() == "x"
    assert (secret_root / "other_task" / "answer.txt").read_text() == "42"


def test_secrets_are_stripped_from_the_environment(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setenv("OURO_LLM_API_KEY", "sk-test")
    monkeypatch.setenv("PLAIN_SETTING", "keep")
    policy = IsolationPolicy(mask=(), strip_env=("*API_KEY*",))
    monkeypatch.setattr(host_isolation, "policy", lambda: policy)
    sandbox = Sandbox(work_dir=str(tmp_path))
    result = asyncio.run(sandbox.execute(
        "import os;print(os.environ.get('OURO_LLM_API_KEY'), os.environ.get('PLAIN_SETTING'))"
    ))
    assert result.stdout.strip() == "None keep"


def test_required_isolation_fails_closed(tmp_path, monkeypatch):
    import asyncio

    monkeypatch.setattr(host_isolation, "available", lambda: False)
    policy = IsolationPolicy(mask=(str(tmp_path),), required=True)
    monkeypatch.setattr(host_isolation, "policy", lambda: policy)
    result = asyncio.run(Sandbox(work_dir=str(tmp_path)).execute("print(1)"))
    assert not result.success
    assert "host isolation is required" in result.stderr


def _run_isolated(policy, argv, extra_allow=()):
    import subprocess

    return subprocess.run(policy.wrap(argv, extra_allow=extra_allow),
                          capture_output=True, text=True, timeout=30)


def test_file_allow_under_an_allowed_dir_keeps_its_content(tmp_path):
    root = tmp_path / "root"
    (root / "cache").mkdir(parents=True)
    (root / "cache" / "model.bin").write_text("weights\n")
    (root / "private").mkdir()
    policy = IsolationPolicy(mask=(str(root),),
                             allow=(str(root / "cache"), str(root / "cache" / "model.bin")))
    proc = _run_isolated(policy, ["bash", "-c", f"cat {root}/cache/model.bin; ls {root}"])
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["weights", "cache"]
    assert (root / "cache" / "model.bin").read_text() == "weights\n"


def test_nested_mask_inside_an_allow_cannot_be_read_via_the_stash(tmp_path):
    root = tmp_path / "root"
    (root / "work" / "answers").mkdir(parents=True)
    (root / "work" / "answers" / "a.txt").write_text("42")
    (root / "work" / "in.txt").write_text("in")
    policy = IsolationPolicy(mask=(str(root), str(root / "work" / "answers")),
                             allow=(str(root / "work"),))
    script = (f"cat {root}/work/in.txt; ls -A {root}/work/answers; "
              "for s in /tmp/ouro_iso_stash /dev/shm/ouro_iso_stash /var/tmp/ouro_iso_stash; do "
              "grep -rs 42 $s && echo LEAK; done; true")
    proc = _run_isolated(policy, ["bash", "-c", script])
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["in"]


def test_allow_inside_a_nested_mask_is_shown_again(tmp_path):
    root = tmp_path / "root"
    (root / "a" / "b" / "c").mkdir(parents=True)
    (root / "a" / "b" / "c" / "ok.txt").write_text("ok")
    (root / "a" / "b" / "hidden.txt").write_text("no")
    policy = IsolationPolicy(mask=(str(root), str(root / "a" / "b")),
                             allow=(str(root / "a"), str(root / "a" / "b" / "c")))
    proc = _run_isolated(policy, ["bash", "-c", f"ls {root}/a/b; cat {root}/a/b/c/ok.txt"])
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["c", "ok"]


_PEEK_TOOL = '''
import os
def run(path: str):
    return {"entries": sorted(os.listdir(path))}
'''


@pytest.mark.asyncio
async def test_evolved_tool_cannot_list_masked_dirs(layout, tmp_path, monkeypatch):
    secret_root, work = layout
    policy = IsolationPolicy(mask=(str(secret_root),))
    monkeypatch.setattr(host_isolation, "policy", lambda: policy)
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    code = code_dir / "peek.py"
    code.write_text(_PEEK_TOOL)
    registry = ToolRegistry(data_dir=str(tmp_path / "reg"))
    for provenance in ("evolved", "base"):
        registry.register(ToolEntry(
            id=f"peek_{provenance}", name=f"peek_{provenance}", description="peek",
            source=ToolSource.SYNTHESIZED if provenance == "evolved" else ToolSource.USER,
            provenance=provenance, code_path=str(code),
        ))
    from unittest.mock import MagicMock

    executor = Executor(registry=registry, llm_client=MagicMock(), sandbox=Sandbox(work_dir=str(work)))
    executor.set_work_dir(work)
    try:
        evolved = await executor.execute_tool("peek_evolved", {"path": str(secret_root)})
        base = await executor.execute_tool("peek_base", {"path": str(secret_root)})
    finally:
        await executor.aclose()
    assert evolved.success, evolved.output
    assert "other_task" not in evolved.output
    assert "other_task" in base.output
