"""Contract tests for scripts/clear_asset_marks.py.

Everything here runs against tmp_path fixtures with OURO_DATA_ROOT redirected,
so no real asset pool is ever read or written. The Qdrant half is not exercised
(no server in unit tests); the file pools are, plus the dry-run guarantee.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "clear_asset_marks.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("clear_asset_marks", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


cam = _load_module()


@pytest.fixture()
def pool(tmp_path, monkeypatch):
    """A fake .sea/<dataset>/ tree with dirty counters, plus a stale core_count."""
    monkeypatch.setenv("OURO_DATA_ROOT", str(tmp_path))
    sea = tmp_path / ".sea" / "demo"
    (sea / "tools").mkdir(parents=True)
    registry = {
        "tools": [
            {
                "id": "t1", "name": "alpha", "description": "d",
                "source": "human_seed", "provenance": "base",
                "input_schema": {"a": 1}, "output_schema": {"b": 2},
                "code_path": "tools/alpha.py", "dependencies": ["requests"],
                "tags": ["seed"], "created_at": "2026-01-01T00:00:00",
                "updated_at": "2026-02-02T00:00:00",
                "usage_count": 17, "success_count": 12, "failure_count": 5,
                "core_count": 4, "harmful_count": 3,
            },
            {
                "id": "t2", "name": "beta", "description": "d2",
                "source": "forged", "created_at": "2026-01-03T00:00:00",
                "usage_count": 0, "success_count": 0, "failure_count": 0,
                "frozen_useful_count": 6, "frozen_harmful_count": 1,
            },
        ]
    }
    (sea / "tools" / "registry.json").write_text(json.dumps(registry, indent=2))

    skill_dir = sea / "skills" / "s1"
    skill_dir.mkdir(parents=True)
    (skill_dir / "meta.json").write_text(json.dumps({
        "id": "s1", "name": "skill-one", "usage_count": 9,
        "abstract_embedding": [0.25, -0.5, 0.75],
    }, indent=2))

    (sea / "sweep_state.json").write_text(json.dumps({"completed_count": 2528}))
    return sea


def test_dry_run_leaves_files_untouched(pool):
    before = {p: p.read_bytes() for p in sorted(pool.rglob("*.json"))}
    stats = cam.clear_dataset("demo", apply=False, pools=("tools", "skills", "sweep"))
    assert stats["tools"]["changed"] == 2
    assert stats["tools"]["before"]["usage_count"] == 17
    assert stats["skills"]["changed"] == 1
    assert stats["sweep"]["before"]["completed_count"] == 2528
    assert {p: p.read_bytes() for p in sorted(pool.rglob("*.json"))} == before


def test_apply_zeroes_counters_and_drops_legacy_key(pool):
    cam.clear_dataset("demo", apply=True, pools=("tools", "skills", "sweep"))

    entries = json.loads((pool / "tools" / "registry.json").read_text())["tools"]
    assert len(entries) == 2
    for entry in entries:
        for key in cam.TOOL_COUNTERS:
            assert entry[key] == 0, key
        assert "core_count" not in entry

    alpha = next(e for e in entries if e["name"] == "alpha")
    assert alpha["id"] == "t1"
    assert alpha["description"] == "d"
    assert alpha["code_path"] == "tools/alpha.py"
    assert alpha["input_schema"] == {"a": 1}
    assert alpha["output_schema"] == {"b": 2}
    assert alpha["dependencies"] == ["requests"]
    assert alpha["tags"] == ["seed"]
    assert alpha["provenance"] == "base"
    assert alpha["source"] == "human_seed"
    assert alpha["created_at"] == "2026-01-01T00:00:00"
    assert alpha["updated_at"] != "2026-02-02T00:00:00"

    meta = json.loads((pool / "skills" / "s1" / "meta.json").read_text())
    assert meta["usage_count"] == 0
    assert meta["abstract_embedding"] == [0.25, -0.5, 0.75]
    assert meta["name"] == "skill-one"

    assert json.loads((pool / "sweep_state.json").read_text())["completed_count"] == 0


def test_apply_is_idempotent(pool):
    cam.clear_dataset("demo", apply=True, pools=("tools", "skills", "sweep"))
    snapshot = {p: p.read_bytes() for p in sorted(pool.rglob("*.json"))}
    second = cam.clear_dataset("demo", apply=True, pools=("tools", "skills", "sweep"))
    assert second["tools"]["changed"] == 0
    assert second["skills"]["changed"] == 0
    assert second["sweep"]["changed"] == 0
    assert {p: p.read_bytes() for p in sorted(pool.rglob("*.json"))} == snapshot


def test_missing_pool_is_not_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("OURO_DATA_ROOT", str(tmp_path))
    stats = cam.clear_dataset("absent", apply=True, pools=("tools", "skills", "sweep"))
    assert stats["tools"]["exists"] is False
    assert stats["skills"]["entries"] == 0
    assert stats["sweep"]["exists"] is False


def test_parse_datasets_accepts_both_forms():
    assert cam.parse_datasets(["a,b", "c", "b"]) == ["a", "b", "c"]


def test_counter_lists_match_the_schemas():
    assert cam.check_schema_coverage() == []
    assert cam.default_memory_score() == 0.5
