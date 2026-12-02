"""Build a leakage-scrubbed, stratified ScienceWorld Judge set from V4 evidence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
sys.path.insert(0, str(BENCH_ROOT))

from adapters.common import case_id, hash_file, hash_record  # noqa: E402
from extraction.build_trace_suite import write  # noqa: E402
from extraction.scienceworld_trace import (  # noqa: E402
    HIDDEN_RESULT_KEYS,
    scienceworld_public_input,
)

SOURCE_POOL = Path("data/scienceworld/source_pool")
SOURCE_MANIFEST = SOURCE_POOL / "manifest.json"
SOURCE_INDEX = SOURCE_POOL / "source_index.json"
POOL_RECORDED_ROOT = Path("data/scienceworld/trace_exams_v4")
OUTPUT_ROOT = Path("data/scienceworld/trace_exams_v5")
VERSION = "scienceworld-jvm-trace-v2"
SELECTION_RULE = "scienceworld-v5-stratified-margin-v1"
SEED = 0
CASE_COUNT = 350
BASELINE_METRICS = (
    "code/ouroboros-framework/patch/scienceworld_patch/runs/baseline/"
    "results/scienceworld/native_metrics.json"
)
_RAW_SCORE_KEY = re.compile(r"[^a-z0-9]+")
_RAW_SCORE_TEXT = re.compile(
    r"\braw[_ -]?jvm[_ -]?score\s*[:=]\s*[^,;}\n]+", re.IGNORECASE
)


def _repo_path(repo_root: Path, reference: str) -> Path:
    path = (repo_root / reference).resolve()
    if not path.is_relative_to(repo_root.resolve()):
        raise ValueError(f"ScienceWorld evidence path escapes repository: {reference}")
    return path


def _scrub_observation(value: Any) -> Any:
    """Remove completion evidence before the source trace enters a public prompt."""
    if isinstance(value, dict):
        cleaned = {}
        for key, child in value.items():
            normalized = _RAW_SCORE_KEY.sub("", str(key).lower())
            if key.lower() in HIDDEN_RESULT_KEYS or normalized in {
                "rawjvmscore",
                "jvmscore",
                "nativescore",
                "verifierscore",
            }:
                continue
            if key.lower() in {"item_id", "task_id", "run_id"}:
                continue
            cleaned[key] = _scrub_observation(child)
        return cleaned
    if isinstance(value, list):
        return [_scrub_observation(child) for child in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return _RAW_SCORE_TEXT.sub("[verifier score hidden]", value)
        return json.dumps(_scrub_observation(parsed), ensure_ascii=False)
    return value


def _public_input(trajectory: dict[str, Any]) -> dict[str, Any]:
    sanitized = copy.deepcopy(trajectory)
    for step in sanitized.get("trajectory") or []:
        if not isinstance(step, dict) or step.get("tool_name") != "scienceworld_action":
            continue
        result = step.get("tool_result") or {}
        if "output" in result:
            result["output"] = _scrub_observation(result["output"])
    public = scienceworld_public_input(sanitized)
    serialized = json.dumps(public, ensure_ascii=False, sort_keys=True)
    if re.search(r"raw[_ -]?jvm[_ -]?score", serialized, re.IGNORECASE):
        raise ValueError("raw_jvm_score survived ScienceWorld public-input sanitization")
    return public


def _task_id(item_id: str) -> str:
    if "/" not in item_id:
        raise ValueError(f"ScienceWorld item ID has no instance suffix: {item_id}")
    return item_id.rsplit("/", 1)[0]


def _largest_remainder(counts: dict[str, int], total: int, *, minimum: int = 0) -> dict[str, int]:
    pool = sum(counts.values())
    if not counts or pool <= 0 or total < minimum * len(counts):
        raise ValueError("invalid quota request")
    quotas = {key: max(minimum, total * count // pool) for key, count in counts.items()}
    if sum(quotas.values()) > total:
        raise ValueError("minimum quotas exceed requested sample size")
    remainder = total - sum(quotas.values())
    ordered = sorted(counts, key=lambda key: (-(total * counts[key] % pool), key))
    if remainder > len(ordered):
        raise ValueError("quota remainder exceeds category count")
    for key in ordered[:remainder]:
        quotas[key] += 1
    return quotas


class _MinCostFlow:
    def __init__(self) -> None:
        self.graph: list[list[list[int]]] = []

    def node(self) -> int:
        self.graph.append([])
        return len(self.graph) - 1

    def edge(self, source: int, target: int, capacity: int, cost: int) -> list[int]:
        forward = [target, len(self.graph[target]), capacity, cost, capacity]
        reverse = [source, len(self.graph[source]), 0, -cost, 0]
        self.graph[source].append(forward)
        self.graph[target].append(reverse)
        return forward

    def send(self, source: int, target: int, requested: int) -> None:
        sent = 0
        node_count = len(self.graph)
        while sent < requested:
            infinity = 10**30
            distance = [infinity] * node_count
            previous: list[tuple[int, int] | None] = [None] * node_count
            queued = [False] * node_count
            queue = [source]
            distance[source] = 0
            queued[source] = True
            head = 0
            while head < len(queue):
                current = queue[head]
                head += 1
                queued[current] = False
                for edge_index, edge in enumerate(self.graph[current]):
                    next_node, _, capacity, cost, _ = edge
                    candidate = distance[current] + cost
                    if capacity and candidate < distance[next_node]:
                        distance[next_node] = candidate
                        previous[next_node] = (current, edge_index)
                        if not queued[next_node]:
                            queue.append(next_node)
                            queued[next_node] = True
            if previous[target] is None:
                raise ValueError(f"selection quotas are infeasible ({sent}/{requested})")
            amount = requested - sent
            current = target
            while current != source:
                prior, edge_index = previous[current]
                amount = min(amount, self.graph[prior][edge_index][2])
                current = prior
            current = target
            while current != source:
                prior, edge_index = previous[current]
                edge = self.graph[prior][edge_index]
                edge[2] -= amount
                self.graph[current][edge[1]][2] += amount
                current = prior
            sent += amount


def _proportional_cost_edges(
    flow: _MinCostFlow, source: int, target: int, population: int
) -> list[list[int]]:
    """Unit edges encode convex distance from a 10%-of-pool cell quota."""
    edges = []
    for selected in range(1, population + 1):
        before = 10 * (selected - 1) - population
        after = 10 * selected - population
        edges.append(flow.edge(source, target, 1, after * after - before * before))
    return edges


def _flow_used(edges: list[list[int]]) -> int:
    return sum(edge[4] - edge[2] for edge in edges)


def _source_quotas(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = dict(Counter(row["source_group"] for row in rows))
    quotas = _largest_remainder(counts, CASE_COUNT)
    if BASELINE_METRICS in counts and quotas[BASELINE_METRICS] == 0:
        quotas[BASELINE_METRICS] = 1
        donor = max(
            (key for key in quotas if key != BASELINE_METRICS),
            key=lambda key: (quotas[key], counts[key], key),
        )
        quotas[donor] -= 1
    return {key: value for key, value in quotas.items() if value}


def _allocate_task_outcome(
    rows: list[dict[str, Any]], task_quotas: dict[str, int], outcome_quotas: dict[str, int]
) -> dict[tuple[str, str], int]:
    populations = Counter((row["task_id"], row["outcome"]) for row in rows)
    flow = _MinCostFlow()
    source, sink = flow.node(), flow.node()
    task_nodes = {key: flow.node() for key in sorted(task_quotas)}
    outcome_nodes = {key: flow.node() for key in sorted(outcome_quotas)}
    for task, quota in sorted(task_quotas.items()):
        flow.edge(source, task_nodes[task], quota, 0)
    for outcome, quota in sorted(outcome_quotas.items()):
        flow.edge(outcome_nodes[outcome], sink, quota, 0)
    quota_edges = {}
    for (task, outcome), population in sorted(populations.items()):
        quota_edges[(task, outcome)] = _proportional_cost_edges(
            flow, task_nodes[task], outcome_nodes[outcome], population
        )
    flow.send(source, sink, CASE_COUNT)
    quotas = {key: _flow_used(edges) for key, edges in quota_edges.items()}
    if any(
        sum(value for (task, _), value in quotas.items() if task == key) != quota
        for key, quota in task_quotas.items()
    ):
        raise ValueError("task quotas do not reproduce")
    if any(
        sum(value for (_, outcome), value in quotas.items() if outcome == key) != quota
        for key, quota in outcome_quotas.items()
    ):
        raise ValueError("outcome quotas do not reproduce")
    return quotas


def _allocate_source_cells(
    rows: list[dict[str, Any]],
    source_quotas: dict[str, int],
    task_outcome_quotas: dict[tuple[str, str], int],
) -> dict[tuple[str, str, str], int]:
    populations = Counter(
        (row["source_group"], row["task_id"], row["outcome"]) for row in rows
    )
    flow = _MinCostFlow()
    source, sink = flow.node(), flow.node()
    source_nodes = {key: flow.node() for key in sorted(source_quotas)}
    task_outcome_nodes = {
        key: flow.node() for key in sorted(task_outcome_quotas) if task_outcome_quotas[key]
    }
    for source_group, quota in sorted(source_quotas.items()):
        flow.edge(source, source_nodes[source_group], quota, 0)
    for key, quota in sorted(task_outcome_quotas.items()):
        if quota:
            flow.edge(task_outcome_nodes[key], sink, quota, 0)
    quota_edges = {}
    for (source_group, task, outcome), population in sorted(populations.items()):
        if (task, outcome) not in task_outcome_nodes:
            continue
        edges = _proportional_cost_edges(
            flow,
            source_nodes[source_group],
            task_outcome_nodes[(task, outcome)],
            population,
        )
        quota_edges[(source_group, task, outcome)] = edges
    flow.send(source, sink, CASE_COUNT)
    quotas = {key: _flow_used(edges) for key, edges in quota_edges.items()}
    if any(
        sum(value for (source_group, _, _), value in quotas.items() if source_group == key)
        != quota
        for key, quota in source_quotas.items()
    ):
        raise ValueError("source quotas do not reproduce")
    if any(
        sum(value for (_, task, outcome), value in quotas.items() if (task, outcome) == key)
        != quota
        for key, quota in task_outcome_quotas.items()
    ):
        raise ValueError("task/outcome quotas do not reproduce")
    return quotas


def _score_margin(row: dict[str, Any]) -> float:
    score = row["native_score"]
    outcome = row["outcome"]
    if outcome == "success":
        return 1.0 if score == 100 else -1.0
    if outcome == "failure":
        return min(1.0, max(0.0, -score / 100))
    if outcome == "partial":
        return min(1.0, max(0.0, min(score, 100 - score) / 50))
    raise ValueError(f"unexpected ScienceWorld outcome: {outcome}")


def _select_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source_counts = Counter(row["source_group"] for row in rows)
    outcome_counts = Counter(row["outcome"] for row in rows)
    task_counts = Counter(row["task_id"] for row in rows)
    source_quotas = _source_quotas(rows)
    outcome_quotas = _largest_remainder(dict(outcome_counts), CASE_COUNT)
    task_quotas = _largest_remainder(dict(task_counts), CASE_COUNT, minimum=1)
    task_outcome_quotas = _allocate_task_outcome(rows, task_quotas, outcome_quotas)
    cell_quotas = _allocate_source_cells(rows, source_quotas, task_outcome_quotas)

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["source_group"], row["task_id"], row["outcome"])].append(row)
    selected = []
    for cell, quota in sorted(cell_quotas.items()):
        pool = grouped[cell]
        pool.sort(
            key=lambda row: (
                -_score_margin(row),
                hashlib.sha256(
                    f"scienceworld-v2|seed={SEED}|{row['source_case_id']}".encode("utf-8")
                ).hexdigest(),
                row["source_case_id"],
            )
        )
        selected.extend(pool[:quota])
    selected.sort(key=lambda row: row["source_case_id"])
    if len(selected) != CASE_COUNT:
        raise ValueError(f"selected {len(selected)} cases, expected {CASE_COUNT}")

    report = {
        "rule": SELECTION_RULE,
        "seed": SEED,
        "case_count": CASE_COUNT,
        "source_group_quotas": dict(sorted(source_quotas.items())),
        "task_id_quotas": dict(sorted(task_quotas.items())),
        "outcome_quotas": dict(sorted(outcome_quotas.items())),
        "source_group_counts": dict(sorted(source_counts.items())),
        "task_id_counts": dict(sorted(task_counts.items())),
        "outcome_counts": dict(sorted(outcome_counts.items())),
        "selected_partial_score_margin_mean": sum(
            min(row["native_score"], 100 - row["native_score"])
            for row in selected
            if row["outcome"] == "partial"
        )
        / outcome_quotas["partial"],
        "pool_partial_score_margin_mean": sum(
            min(row["native_score"], 100 - row["native_score"])
            for row in rows
            if row["outcome"] == "partial"
        )
        / outcome_counts["partial"],
    }
    return selected, report


def _read_source_rows(root: Path, repo_root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest_path = root / SOURCE_MANIFEST
    source_index_path = root / SOURCE_INDEX
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_index = json.loads(source_index_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_id") != "scienceworld-trace-exams-v4":
        raise ValueError("unexpected ScienceWorld source manifest")
    if hash_file(source_index_path) != manifest["source_index_sha256"]:
        raise ValueError("ScienceWorld V4 source index hash changed")
    oracle_hashes = source_index.get("oracle_hashes", {})
    metric_hashes = {
        row["metrics_ref"]: row["metrics_sha256"] for row in source_index["source_metrics"]
    }
    metrics_cache: dict[str, tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {}
    rows = []
    for entry in manifest["cases"]:
        source_case_path = root / SOURCE_POOL / Path(entry["case_ref"]).relative_to(POOL_RECORDED_ROOT)
        if hash_file(source_case_path) != entry["case_sha256"]:
            raise ValueError(f"ScienceWorld V4 case hash changed: {entry['case_id']}")
        source_case = json.loads(source_case_path.read_text(encoding="utf-8"))
        oracle_path = root / SOURCE_POOL / "oracles/judge" / f"{entry['case_id']}.json"
        if hash_file(oracle_path) != oracle_hashes.get(entry["case_id"]):
            raise ValueError(f"ScienceWorld V4 oracle hash changed: {entry['case_id']}")
        oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
        evidence = oracle["construction"]["source_evidence"]
        metrics_ref = evidence["metrics_ref"]
        if metrics_ref not in metrics_cache:
            metrics_path = _repo_path(repo_root, metrics_ref)
            expected_metrics_hash = metric_hashes.get(metrics_ref)
            if not expected_metrics_hash or hash_file(metrics_path) != expected_metrics_hash:
                raise ValueError(f"ScienceWorld metrics hash changed: {metrics_ref}")
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if metrics.get("scorer") != "scienceworld-jvm":
                raise ValueError(f"unexpected ScienceWorld scorer: {metrics_ref}")
            rows_by_item = {str(row.get("item_id") or ""): row for row in metrics.get("items", [])}
            metrics_cache[metrics_ref] = (metrics, rows_by_item)
        metrics, metric_rows = metrics_cache[metrics_ref]
        metric = metric_rows.get(evidence["item_id"])
        if not metric or metric.get("status") != "scored":
            raise ValueError(f"missing scored ScienceWorld metrics row: {evidence['item_id']}")
        score = float(evidence["native_score"])
        if float(metric["native_score"]) != score or oracle["targets"]["judge"]["outcome"] != (
            "success" if score == 100 else "partial" if score > 0 else "failure"
        ):
            raise ValueError(f"ScienceWorld oracle differs from verifier score: {entry['case_id']}")
        if source_case["public_input"].get("gt_visible") is not False:
            raise ValueError(f"ScienceWorld V4 case exposed GT visibility: {entry['case_id']}")
        trajectory_path = _repo_path(repo_root, evidence["trajectory_ref"])
        if hash_file(trajectory_path) != evidence["trajectory_sha256"]:
            raise ValueError(f"ScienceWorld trajectory hash changed: {evidence['trajectory_ref']}")
        trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
        verifier = trajectory.get("verifier_score") or {}
        if (
            str(trajectory.get("item_id") or "") != evidence["item_id"]
            or verifier.get("verifier_id") != "scienceworld-jvm"
            or verifier.get("status") != "scored"
            or float(verifier.get("score")) != score
        ):
            raise ValueError(f"ScienceWorld trajectory verifier differs: {evidence['item_id']}")
        metric_trajectory = Path(str(metric.get("trajectory_file") or ""))
        if not metric_trajectory.is_absolute():
            metric_trajectory = _repo_path(repo_root, metric_trajectory.as_posix())
        if metric_trajectory.resolve().relative_to(repo_root.resolve()).as_posix() != evidence[
            "trajectory_ref"
        ]:
            raise ValueError(f"ScienceWorld metric trajectory differs: {evidence['item_id']}")
        rows.append(
            {
                "source_case_id": entry["case_id"],
                "source_case": source_case,
                "source_oracle": oracle,
                "source_oracle_sha256": oracle_hashes[entry["case_id"]],
                "source_group": metrics_ref,
                "item_id": evidence["item_id"],
                "task_id": _task_id(evidence["item_id"]),
                "native_score": score,
                "outcome": oracle["targets"]["judge"]["outcome"],
                "trajectory": trajectory,
            }
        )
    return rows, {
        "manifest_sha256": hash_file(manifest_path),
        "source_index_sha256": hash_file(source_index_path),
        "metric_hashes": metric_hashes,
    }


def _case_and_oracle(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    item_id = row["item_id"]
    episode_id = "ep:" + hash_record(["scienceworld", item_id])
    cid = case_id(episode_id, "judge", "task_grade", VERSION)
    public = _public_input(row["trajectory"])
    case = {
        "schema_version": 1,
        "case_id": cid,
        "episode_id": episode_id,
        "role": "judge",
        "split": "dev",
        "case_family": "task_grade",
        "prompt_version": VERSION,
        "public_input": public,
        "input_sha256": hash_record(public),
    }
    oracle = copy.deepcopy(row["source_oracle"])
    oracle["case_id"] = cid
    oracle["episode_id"] = episode_id
    oracle["construction"]["rule_version"] = SELECTION_RULE
    oracle["construction"]["seed"] = SEED
    oracle["construction"]["input_hashes"]["source_case"] = row["source_case"]["input_sha256"]
    oracle["construction"]["input_hashes"]["public_input"] = case["input_sha256"]
    return case, oracle


def build_scienceworld_v5(
    *, root: Path = BENCH_ROOT, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    output = root / OUTPUT_ROOT
    if output.exists():
        raise FileExistsError(f"refusing to overwrite ScienceWorld V5 data: {output}")
    rows, source_hashes = _read_source_rows(root, repo_root.resolve())
    if len(rows) != 3500:
        raise ValueError(f"expected 3500 V4 ScienceWorld cases, found {len(rows)}")
    selected, selection = _select_rows(rows)
    source_case_ids = sorted(row["source_case_id"] for row in selected)
    selection["source_case_ids_sha256"] = hashlib.sha256(
        ("\n".join(source_case_ids) + "\n").encode("utf-8")
    ).hexdigest()
    selection["source_manifest_ref"] = SOURCE_MANIFEST.as_posix()
    selection["source_manifest_sha256"] = source_hashes["manifest_sha256"]
    selection["source_index_sha256"] = source_hashes["source_index_sha256"]
    selection["source_metrics_sha256"] = dict(sorted(source_hashes["metric_hashes"].items()))

    entries = []
    oracle_hashes = {}
    selected_case_map = []
    input_hashes = set()
    old_to_new = {}
    for row in selected:
        case, oracle = _case_and_oracle(row)
        if case["case_id"] in old_to_new.values():
            raise ValueError(f"duplicate generated ScienceWorld V5 case ID: {case['case_id']}")
        if case["input_sha256"] in input_hashes:
            raise ValueError("ScienceWorld V5 contains duplicate sanitized public inputs")
        input_hashes.add(case["input_sha256"])
        old_to_new[row["source_case_id"]] = case["case_id"]
        case_path = output / "cases/judge" / f"{case['case_id']}.json"
        oracle_path = output / "oracles/judge" / f"{case['case_id']}.json"
        case_hash = write(case_path, case)
        oracle_hash = write(oracle_path, oracle)
        entries.append(
            {
                "case_id": case["case_id"],
                "role": "judge",
                "case_ref": case_path.relative_to(root).as_posix(),
                "case_sha256": case_hash,
            }
        )
        oracle_hashes[case["case_id"]] = oracle_hash
        selected_case_map.append(
            {
                "source_case_id": row["source_case_id"],
                "case_id": case["case_id"],
                "task_id": row["task_id"],
                "source_group": row["source_group"],
                "outcome": row["outcome"],
                "native_score": row["native_score"],
                "score_margin": _score_margin(row),
            }
        )

    new_case_ids = sorted(old_to_new.values())
    selection["case_ids_sha256"] = hashlib.sha256(
        ("\n".join(new_case_ids) + "\n").encode("utf-8")
    ).hexdigest()
    selection["selected_cases"] = selected_case_map
    selection["selected_task_id_counts"] = dict(
        sorted(Counter(item["task_id"] for item in selected_case_map).items())
    )
    selection["selected_source_group_counts"] = dict(
        sorted(Counter(item["source_group"] for item in selected_case_map).items())
    )
    selection["selected_outcome_counts"] = dict(
        sorted(Counter(item["outcome"] for item in selected_case_map).items())
    )

    private_index = {
        "schema_version": 1,
        "source": "scienceworld",
        "source_manifest_ref": SOURCE_MANIFEST.as_posix(),
        "source_manifest_sha256": source_hashes["manifest_sha256"],
        "oracle_hashes": oracle_hashes,
        "selection": selection,
    }
    source_index_ref = output / "source_index.json"
    source_index_hash = write(source_index_ref, private_index)
    manifest = {
        "schema_version": 1,
        "manifest_id": "scienceworld-trace-exams-v5",
        "split": "dev",
        "seed": SEED,
        "source_index_ref": source_index_ref.relative_to(root).as_posix(),
        "source_index_sha256": source_index_hash,
        "cases": entries,
        "build_versions": {
            "schema": 1,
            "indexer": SELECTION_RULE,
            "prompts": {"judge": VERSION},
        },
    }
    manifest_path = output / "manifest.json"
    write(manifest_path, manifest)
    return {
        "manifest": manifest_path.relative_to(root).as_posix(),
        "cases": len(entries),
        "source_case_ids_sha256": selection["source_case_ids_sha256"],
        "case_ids_sha256": selection["case_ids_sha256"],
        "source_group_quotas": selection["source_group_quotas"],
        "outcome_quotas": selection["outcome_quotas"],
        "task_id_coverage": len(selection["selected_task_id_counts"]),
        "selected_partial_score_margin_mean": selection[
            "selected_partial_score_margin_mean"
        ],
        "pool_partial_score_margin_mean": selection["pool_partial_score_margin_mean"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BENCH_ROOT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    print(json.dumps(build_scienceworld_v5(root=args.root, repo_root=args.repo_root), indent=2))


if __name__ == "__main__":
    main()
