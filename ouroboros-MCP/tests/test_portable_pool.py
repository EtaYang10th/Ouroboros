"""Pool source preparation stays independent of services and Qdrant."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import pytest

from ouroboros_mcp.portable_pool import prepare_pool


def _pool(tmp_path: Path, source: Path, *, name: str = "example") -> Path:
    pool = tmp_path / name
    tools = pool / "tools"
    tools.mkdir(parents=True)
    (tools / "registry.json").write_text(json.dumps({
        "tools": [{"id": "test", "name": "example", "description": "example tool",
                   "source": "synthesized", "code_path": str(source)}],
        "tombstones": {"retired": {"reason": "keep"}},
    }))
    return pool


def test_copy_only_preserves_registry_and_copies_only_source_dependencies(tmp_path):
    source_dir = tmp_path / "external"
    source_dir.mkdir()
    tool = source_dir / "example.py"
    tool.write_text("from _helper import run\n")
    (source_dir / "_helper.py").write_text("def run():\n    return 'ok'\n")
    (source_dir / ".env").write_text("DO_NOT_COPY=secret\n")
    (source_dir / "_unrelated.py").write_text("unrelated = True\n")
    pool = _pool(tmp_path, tool)
    registry = pool / "tools/registry.json"
    before = registry.read_bytes()

    report = prepare_pool(pool, copy_only=True)

    assert registry.read_bytes() == before
    assert not report["registry_updated"]
    assert {p.name for p in (pool / "tools/code").iterdir()} == {"example.py", "_helper.py"}
    for file in report["files"]:
        assert (pool / "tools" / file["path"]).read_bytes() == (source_dir / Path(file["path"]).name).read_bytes()


async def test_migrated_pool_survives_move_and_registry_writes(tmp_path):
    from ouroboros_mcp._engine.evolution.tool_registry import ToolRegistry
    from ouroboros_mcp._engine.runtime.manager import Manager
    from ouroboros_mcp._engine.runtime.task_feedback import asset_content_fingerprint

    external = tmp_path / "source"
    external.mkdir()
    tool = external / "example.py"
    tool.write_text("def run():\n    return 42\n")
    pool = _pool(tmp_path, tool)
    prepare_pool(pool)
    assert json.loads((pool / "tools/registry.json").read_text())["tools"][0]["code_path"] == "code/example.py"

    registry = ToolRegistry(str(pool / "tools"))
    entry = registry.get("example")
    before = asset_content_fingerprint("tool", entry)
    content_before = registry.content_view(entry)
    assert Manager._read_tool_code(entry) == tool.read_text()
    moved = tmp_path / "other" / "pool"
    moved.parent.mkdir()
    shutil.move(str(pool), moved)
    shutil.rmtree(external)

    registry = ToolRegistry(str(moved / "tools"))
    entry = registry.get("example")
    assert Path(entry.code_path).is_absolute()
    assert Manager._read_tool_code(entry) == "def run():\n    return 42\n"
    assert asset_content_fingerprint("tool", entry) == before
    assert registry.content_view(entry) == content_before
    await registry.record_contribution_async("example", "useful", expected_fingerprint=before)
    assert registry.get("example").useful_count == 1
    result = await registry.amend_description_async("example", "better guidance", before)
    assert result.status == "applied"
    written = json.loads((moved / "tools/registry.json").read_text())
    assert written["tools"][0]["code_path"] == "code/example.py"
    assert written["tombstones"] == {"retired": {"reason": "keep"}}
    again = prepare_pool(moved)
    assert not again["registry_updated"]
    assert not any(file["copied"] for file in again["files"])


def test_stale_external_path_uses_pool_code_and_persists_relative(tmp_path):
    from ouroboros_mcp._engine.evolution.tool_registry import ToolRegistry

    pool = _pool(tmp_path, tmp_path / "missing" / "example.py")
    code = pool / "tools/code"
    code.mkdir()
    (code / "example.py").write_text("def run():\n    return 'bundled'\n")
    registry = ToolRegistry(str(pool / "tools"))
    assert Path(registry.get("example").code_path) == code / "example.py"
    registry.record_contribution("example", "useful")
    registry.flush()
    row = json.loads((pool / "tools/registry.json").read_text())["tools"][0]
    assert row["code_path"] == "code/example.py"


def test_conflicting_code_does_not_replace_registry_or_source(tmp_path):
    source = tmp_path / "example.py"
    source.write_text("new = True\n")
    pool = _pool(tmp_path, source)
    code = pool / "tools/code"
    code.mkdir()
    target = code / source.name
    target.write_text("existing = True\n")
    registry = pool / "tools/registry.json"
    before = registry.read_bytes()

    with pytest.raises(ValueError, match="different source"):
        prepare_pool(pool)

    assert registry.read_bytes() == before
    assert target.read_text() == "existing = True\n"
