"""Source indexing, isolation, and frozen content identity."""

import json
from pathlib import Path

import pytest
from adapters.common import asset_id, case_id, hash_record, stable_id
from extraction.index_sources import build_indexes

pytest.importorskip("jsonschema")
pytest.importorskip("pyarrow")
pytest.importorskip("yaml")
import jsonschema  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parents[1]


def _write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def source_tree(tmp_path):
    root = tmp_path / "workspace"
    sources = {}
    for source in ("lifelong", "skillsbench", "appworld", "past", "skillflow"):
        sources[source] = {
            "task_root": f"dataset/{source}",
            "trajectory_roots": [f"results/{source}/arm*"],
            "asset_roots": [f"assets/{source}"],
        }
        _write(root / f"assets/{source}/skills/procedure.md", "do the work")

    for subset in ("db_bench", "os_interaction", "knowledge_graph"):
        path = root / f"dataset/lifelong/{subset}/train-00000-of-00001.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({"sample_index": [0]}), path)
    _write(root / "dataset/skillsbench/tasks/skill-one/task.md", "# Task\n")
    _write(root / "dataset/skillsbench/tasks/skill-one/environment/input.txt", "input")
    _write(root / "dataset/skillsbench/tasks/skill-one/verifier/test.sh", "test")
    sources["skillsbench"]["task_root"] = "dataset/skillsbench/tasks"

    _write(root / "dataset/appworld/data/datasets/train.txt", "app-one_1\n")
    _write(root / "dataset/appworld/data/tasks/app-one_1/specs.json", "{}")
    _write(root / "dataset/appworld/data/tasks/app-one_1/dbs/state.jsonl", "{}\n")
    _write(
        root / "dataset/past/self-evolve-tasks-v2/ability/family-one/family.yaml",
        "family_id: family-one\nepisode_order:\n  - episode-one\n",
    )
    _write(
        root / "dataset/past/self-evolve-tasks-v2/ability/family-one/episode-one/task.yaml",
        "instruction: perform\n",
    )
    _write(
        root / "dataset/past/self-evolve-tasks-v2/ability/family-one/episode-one/expectations.json",
        "{}",
    )
    _write(
        root / "dataset/past/self-evolve-tasks-v2/ability/family-one/episode-one/grader.py",
        "pass\n",
    )
    _write(
        root / "dataset/skillflow/family-a/ALL_TASK_DIFFICULTY_RANKING.json",
        '["task-one"]',
    )
    _write(root / "dataset/skillflow/family-a/task-one/instruction.md", "Perform task")
    _write(root / "dataset/skillflow/family-a/task-one/task.toml", "[agent]\n")
    _write(root / "dataset/skillflow/family-a/task-one/environment/input.txt", "input")
    _write(root / "dataset/skillflow/family-a/task-one/tests/test.py", "pass")

    _write(
        root / "results/skillsbench/arm-a/skill-one.json",
        json.dumps({"item_id": "skill-one", "run_meta": {"dataset": "skillsbench"}}),
    )
    config = tmp_path / "source_config.json"
    config.write_text(json.dumps({"schema_version": 1, "sources": sources}), encoding="utf-8")
    return root, config


def test_sources_schema_and_determinism(source_tree, tmp_path):
    root, config = source_tree
    first = tmp_path / "first"
    second = tmp_path / "second"
    summaries = build_indexes(root, first, config)
    build_indexes(root, second, config)
    shared = first / "source_index.jsonl"
    assert shared.read_bytes() == (second / "source_index.jsonl").read_bytes()
    assert len(summaries) == 5

    schema = json.loads((BENCH_ROOT / "schemas/source_index.schema.json").read_text())
    for row in _rows(shared):
        jsonschema.validate(row, schema)
    skillsbench = [
        row for row in _rows(shared)
        if row["record_type"] == "trajectory" and row["source"] == "skillsbench"
    ]
    assert [(row["arm"], row["attempt"]) for row in skillsbench] == [("results/skillsbench/arm-a", 0)]
    missing_lifelong = [
        row for row in _rows(shared) if row["record_type"] == "task" and row["source"] == "lifelong"
    ]
    assert len(missing_lifelong) == 3
    assert all("trajectory_missing" in row["missing_reasons"] for row in missing_lifelong)


def test_missing_source_is_explicit(source_tree, tmp_path):
    root, config = source_tree
    data = json.loads(config.read_text())
    data["sources"]["skillflow"]["task_root"] = "dataset/absent"
    config.write_text(json.dumps(data), encoding="utf-8")
    rows = build_indexes(root, tmp_path / "out", config)
    skillflow = next(row for row in rows if row["source"] == "skillflow")
    assert skillflow["status"] == "missing"
    assert "task_root_missing" in skillflow["missing_reasons"]


def test_source_version_covers_trajectory_and_asset_bytes(source_tree, tmp_path):
    root, config = source_tree
    versions = []
    for name in ("baseline", "trajectory_changed", "asset_changed"):
        summaries = build_indexes(root, tmp_path / name, config)
        versions.append(
            next(row["source_version"] for row in summaries if row["source"] == "skillsbench")
        )
        if name == "baseline":
            trajectory = root / "results/skillsbench/arm-a/skill-one.json"
            payload = json.loads(trajectory.read_text(encoding="utf-8"))
            payload["trajectory"] = [{"step": "changed"}]
            _write(trajectory, json.dumps(payload))
        elif name == "trajectory_changed":
            _write(root / "assets/skillsbench/skills/procedure.md", "revised procedure")
    assert len(set(versions)) == 3


def test_hashes_ids_manifest_and_ignore():
    assert hash_record({"b": 2, "a": 1}) == hash_record({"a": 1, "b": 2})
    episode = stable_id("lifelong", "v1", "private-id", "arm-a", "1", "2")
    assert episode.startswith("ep:") and len(episode) == 67
    assert case_id(episode, "judge", "native_inspection", "v1").startswith("case:")
    assert asset_id("memory", b"contents").startswith("asset:memory:")
    schema = json.loads((BENCH_ROOT / "schemas/manifest.schema.json").read_text())
    manifest = json.loads((BENCH_ROOT / "data/asset_contribution_v1/manifest.json").read_text())
    jsonschema.validate(manifest, schema)


def test_schema_contracts_keep_public_and_oracle_separate():
    schema_dir = BENCH_ROOT / "schemas"
    schemas = {
        path.name.removesuffix(".schema.json"): json.loads(path.read_text(encoding="utf-8"))
        for path in schema_dir.glob("*.schema.json")
    }
    assert {
        "episode",
        "source_index",
        "manifest",
        "oracle",
        "intervention_run",
        "judge_case",
        "manager_case",
        "worker_case",
    } == set(schemas)
    for schema in schemas.values():
        jsonschema.Draft202012Validator.check_schema(schema)
    for role in ("judge", "manager", "worker"):
        public = schemas[f"{role}_case"]
        assert public["additionalProperties"] is False
        assert public["properties"]["public_input"]["additionalProperties"] is False
        assert "oracle" not in public["properties"]
        assert "ground_truth" not in public["properties"]["public_input"]["properties"]
