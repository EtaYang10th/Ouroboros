"""Hermetic tests for the LifelongAgentBench dataloader.

Builds a tiny parquet per subset in tmp_path (no dependency on the real cloned
dataset) and checks: subset dispatch, Python-repr struct parsing (skill_list /
table_info come as single-quoted strings, not JSON), namespaced item_ids,
absent ground_truth, and graceful handling of a missing subset.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from patch.lifelong_patch.dataloader.lifelong_loader import (  # noqa: E402
    LifelongAgentBenchLoader,
    _parse_struct,
)


def _write_parquet(root, subset: str, rows: list[dict]) -> None:
    d = root / subset
    d.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, d / "train-00000-of-00001.parquet")


def _loader_for(root):
    loader = LifelongAgentBenchLoader({"data_path": "data", "id_field": "item_id"})
    loader._resolve_path = lambda rel: root  # type: ignore[assignment]
    return loader


def test_parse_struct_handles_python_repr_strings():
    # skill_list arrives as a single-quoted repr string, not JSON.
    assert _parse_struct("['insert', 'update']") == ["insert", "update"]
    assert _parse_struct("{'name': 'foo', 'x': None}") == {"name": "foo", "x": None}
    # already-parsed values pass through; junk degrades to raw.
    assert _parse_struct(["a"]) == ["a"]
    assert _parse_struct("not-a-literal") == "not-a-literal"
    assert _parse_struct(None) is None


def test_load_all_subsets_and_namespaced_ids(tmp_path):
    root = tmp_path
    _write_parquet(root, "db_bench", [
        {"sample_index": 0, "instruction": "Insert a row.",
         "table_info": "{'name': 't', 'column_info_list': [{'name': 'id', 'type': 'INT'}]}",
         "skill_list": "['insert']"},
    ])
    _write_parquet(root, "os_interaction", [
        {"sample_index": 0, "instruction": "Count files.",
         "initialization_command_item": "{'command_name': 'bash', 'script': 'mkdir /x'}",
         "skill_list": "['mkdir', 'wc']"},
    ])
    # knowledge_graph is loaded again since a local Freebase SPARQL endpoint plus
    # the query_kg graph tool exist (it was excluded while neither did).
    _write_parquet(root, "knowledge_graph", [
        {"sample_index": 0, "question": "which cheese?",
         "entity_dict": "{'Goat': 'm.03fwl'}", "skill_list": "['intersection']"},
    ])
    loader = _loader_for(root)
    tasks = loader.load()
    assert len(tasks) == 3  # db_bench + os_interaction + knowledge_graph
    by_id = {t.context["item_id"]: t for t in tasks}
    assert set(by_id) == {"db_bench:0", "os_interaction:0", "knowledge_graph:0"}
    # GT is intentionally absent; skills parsed as real lists (not chars).
    for t in tasks:
        assert t.ground_truth is None
        assert all(len(s) > 1 for s in t.context["required_skills"])
    # db_bench renders its schema as a fenced sql block. The schema TEXT itself is
    # asserted end-to-end in test_lifelong_harness.py's loader test; only the
    # fencing is unique to here.
    assert "```sql" in by_id["db_bench:0"].query


def test_structured_env_context_attached_per_subset(tmp_path):
    """Each subset carries its execution-env struct in context, and
    the answer-key fields (answer_info / evaluation_info) are NOT leaked."""
    root = tmp_path
    _write_parquet(root, "db_bench", [
        {"sample_index": 0, "instruction": "Select amounts.",
         "table_info": "{'name': 't', 'column_info_list': [{'name': 'id', 'type': 'INT'}], 'row_list': [[1], [2]]}",
         "answer_info": "{'direct': [[1]]}", "skill_list": "['select']"},
    ])
    _write_parquet(root, "os_interaction", [
        {"sample_index": 0, "instruction": "Count files.",
         "initialization_command_item": "{'command_name': 'bash', 'script': 'mkdir /x'}",
         "evaluation_info": "{'evaluation_command_item': {'script': 'test -d /x'}}",
         "skill_list": "['mkdir']"},
    ])
    loader = _loader_for(root)
    by_id = {t.context["item_id"]: t for t in loader.load()}

    db = by_id["db_bench:0"].context
    assert db["table_info"]["name"] == "t"
    assert db["table_info"]["row_list"] == [[1], [2]]  # rows present for real SELECT
    assert "answer_info" not in db  # answer key must never reach the agent

    osc = by_id["os_interaction:0"].context
    assert osc["initialization_command_item"]["script"] == "mkdir /x"
    assert "evaluation_info" not in osc  # grading key withheld


def test_missing_subset_is_skipped_not_fatal(tmp_path):
    root = tmp_path
    # Only db_bench present; os_interaction absent -> loaded, missing subset
    # skipped with a warning (KG is excluded from _SUBSETS regardless).
    _write_parquet(root, "db_bench", [
        {"sample_index": 0, "instruction": "x", "table_info": "{'name': 't', 'column_info_list': []}",
         "skill_list": "[]"},
    ])
    loader = _loader_for(root)
    tasks = loader.load()
    assert len(tasks) == 1
    assert tasks[0].context["subset"] == "db_bench"


def test_missing_data_root_raises(tmp_path):
    loader = LifelongAgentBenchLoader({"data_path": "data", "id_field": "item_id"})
    loader._resolve_path = lambda rel: tmp_path / "does_not_exist"  # type: ignore[assignment]
    with pytest.raises(FileNotFoundError):
        loader.load()
