"""Build asset-contribution Judge and Manager cases in the production asset view.

Judge: the full recorded subtask trajectory and its injected assets, asked with the
production asset-hygiene prompt (JUDGE_SUBTASK_ASSETS_SYSTEM). Manager: the
production curation prompt (DELIVER_CURATION_SYSTEM) over a shuffled candidate pool.
Labels come only from asset_contribution_rules; old Judge verdicts are never used.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_ROOT.parents[2]  # agent-benchmark -> ouroboros-framework -> code -> project root
for import_root in (BENCH_ROOT, BENCH_ROOT.parent):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from adapters.common import asset_id, hash_file, hash_record, stable_id  # noqa: E402
from extraction import asset_contribution_rules as rules  # noqa: E402
from extraction.build_trace_suite import base_oracle, case, write  # noqa: E402
from extraction.source_microtasks import _safe_value  # noqa: E402
from extraction.trace_evidence import _SKILL, scrub  # noqa: E402

VERSION = "asset-contribution-v1"
OUTPUT_ROOT = Path("data/asset_contribution_v1")
SEED = 20261027
RESULTS = {
    "appworld": ("trajectories_challenge_with", "trajectories_test_with", "trajectories_dev", "trajectories_train"),
    "past": ("trajectories",),
    "lifelong": ("trajectories_kg_with_r1", "trajectories_kg_with_r2"),
}
# Directory of each source's pools after the 2026-11-19 results/ reorganization
# (old names: ouroboros-framework/results/MOVED_20261119.tsv).
RESULTS_BASE = {
    "appworld": "appworld/gemini-3.7-flash/table1_w_evo_rep1_paper",
    "past": "past/gemini-3.7-flash/table1_w_evo_rep2_sept",
    "lifelong": "lifelong/gemini-3.5-flash",
}
JUDGE_QUOTA = {"appworld": 160, "past": 50, "lifelong": 30}
MANAGER_QUOTA = {"appworld": 200, "past": 60, "lifelong": 40}
MANAGER_MEMORY_BUDGET = 1
OBS_CHARS = 4000
SKILL_BODY_CHARS = 4000
MAX_TRAJECTORY_CHARS = 60000
GRADER_LEAK = re.compile(r"gt_policy|ground_truth|expected_signal|answer[_ -]?key|/oracles?/|/verifier/", re.I)


def _steps(record: dict, item: str) -> str:
    """The production Judge's full-legacy step view, rebuilt from the recorded raw_io."""
    lines, index = [], 0
    for turn in (record.get("raw_io") or {}).get("turns") or []:
        content = (turn.get("assistant_content") or "").strip()
        tool_calls = turn.get("tool_calls") or []
        results = turn.get("tool_results") or []
        if content:
            kind = "thought" if tool_calls else "observation"
            lines.append(f"Step {index} [{kind}]: {content}")
            index += 1
        for position, call in enumerate(tool_calls):
            name = call.get("name", "")
            action = rules.action_text(name, call.get("arguments") or {})
            lines.append(f"Step {index} [action] (tool: {name}): {action} -> [OK] ")
            output = results[position].get("content", "") if position < len(results) else ""
            lines.append(f"Step {index + 1} [observation]: {str(output)[:OBS_CHARS]}")
            index += 2
    return scrub("\n".join(lines), item)


def _memories(record: dict, item: str) -> list[dict]:
    out = []
    for raw in record.get("injected_memories") or []:
        if isinstance(raw, dict) and isinstance(raw.get("content"), str) and raw["content"].strip():
            text = scrub(raw["content"], item)
            out.append({
                "asset_id": asset_id("memory", text.encode()), "kind": "memory", "text": text,
                "type": str(raw.get("type") or "strategic"), "amend_count": int(raw.get("amend_count") or 0),
            })
    return out


def _skills(record: dict, item: str) -> list[dict]:
    start = (record.get("raw_io") or {}).get("start_input") or {}
    bodies = {name.strip(): body.strip() for name, body in _SKILL.findall(str(start.get("user") or ""))}
    out = []
    for raw in record.get("injected_skills") or []:
        if isinstance(raw, dict) and isinstance(raw.get("name"), str):
            name = raw["name"]
            body = scrub(bodies.get(name, ""), item)
            text = name + "\n" + (body or scrub(str(raw.get("abstract") or ""), item))
            out.append({
                "asset_id": asset_id("skill", text.encode()), "kind": "skill", "text": text, "name": name,
                "abstract": scrub(str(raw.get("abstract") or ""), item), "tools": list(raw.get("tools") or []),
                "body": body,
            })
    return out


def _called_tools(record: dict) -> list[str]:
    called = []
    for turn in (record.get("raw_io") or {}).get("turns") or []:
        for call in turn.get("tool_calls") or []:
            if call.get("name") and call["name"] not in called:
                called.append(call["name"])
    return called


def _judge_assets(memories: list[dict], skills: list[dict], tools: list[str], refs: dict) -> str:
    """Judge._format_assets with opaque refs so no case exposes a source memory id."""
    lines = []
    if memories:
        lines.append("Injected memories:")
        for m in memories:
            note = f" (amended {m['amend_count']} times before)" if m["amend_count"] >= 1 else ""
            lines.append(f"  - [memory] ref={refs[m['asset_id']]} ({m['type']}){note}: {m['text']}")
    if skills:
        lines.append("Injected skills:")
        for s in skills:
            lines.append(f"  - [skill] ref={s['name']} tools={s['tools']}: {s['abstract']}")
            if s["body"]:
                body = s["body"][:SKILL_BODY_CHARS]
                if len(s["body"]) > SKILL_BODY_CHARS:
                    body += f"\n    [... {len(s['body']) - SKILL_BODY_CHARS} more chars]"
                lines.append("    Body:\n    " + body.replace("\n", "\n    "))
    if tools:
        lines.append("Tools called:")
        lines.extend(f"  - [tool] ref={t} (builtin): " for t in tools)
    return "\n".join(lines) if lines else "(none)"


def _label(asset: dict, rule: str, span: str, trace: str, frame: dict) -> dict:
    label = "useful" if rule == rules.POSITIVE_RULE else "neutral"
    return {
        "asset_id": asset["asset_id"],
        "label": label,
        "evidence_tier": "mechanism",
        "mechanism_evidence": {
            "rule_id": rule, "asset_sha256": rules.sha(asset["text"]), "asset_span": span,
            "trace_span": trace, "observed_value": label, "expected_value": label,
            "verifier_kind": rules.VERIFIER_KIND, "independent": True, "asset_applied": True,
            "scope": json.dumps(frame, sort_keys=True),
        },
        "posterior_probability": None,
        "confidence_interval": None,
        "evidence_spans": [],
        "exclusion_reasons": [],
    }


def _positives(memories: list[dict], record: dict, frame: dict, item: str) -> list[dict]:
    out = []
    for memory in memories:
        hit = rules.positive(memory["text"], record)
        if hit and not rules.failed(hit["output"]):
            out.append(_label(memory, rules.POSITIVE_RULE, hit["sentence"], scrub(hit["action"], item), frame))
    return out


def _neutral(memory: dict, frame: dict, description: str) -> dict | None:
    span = rules.neutral(memory["text"], frame)
    if span is None:
        return None
    return _label(memory, rules.NEUTRAL_RULE, span, description or "subtask", frame)


def _date(trajectory: dict) -> str:
    for step in trajectory.get("trajectory") or []:
        stamp = str(step.get("timestamp") or "")
        if len(stamp) >= 10:
            return stamp[:10]
    return "2026-09-01"


def _date_anchor(today: str) -> str:
    return (
        f"Current date: {today}. Judge factuality against THIS date: a date at or "
        f"before it is past/present, NOT a future date. Do NOT treat a recent real "
        f"event, or a tool result reporting one, as fabricated/hallucinated merely "
        f"because it post-dates your training knowledge; only a date strictly after "
        f"{today} is genuinely 'in the future'."
    )


def _judge_output_schema() -> dict:
    verdict = {
        "type": "object",
        "properties": {
            "kind": {"enum": ["memory", "skill", "tool"]},
            "ref": {"type": "string"},
            "contribution": {"enum": ["useful", "harmful", "neutral"]},
            "evidence": {"type": "string"},
        },
        "required": ["kind", "ref", "contribution"],
    }
    return {
        "type": "object",
        "properties": {"asset_verdicts": {"type": "array", "items": verdict}},
        "required": ["asset_verdicts"],
    }


def _manager_output_schema() -> dict:
    ids = {"type": "array", "items": {"type": "string"}}
    return {
        "type": "object",
        "properties": {
            "selected_memory_ids": ids, "selected_skill_ids": ids, "selected_tool_ids": ids,
            "reasoning": {"type": "string"},
        },
        "required": ["selected_memory_ids", "selected_skill_ids", "selected_tool_ids", "reasoning"],
        "additionalProperties": False,
    }


def _fact(source: str, row: dict) -> dict:
    return {
        "gradeability": "uncertain",
        "verifier_kind": rules.VERIFIER_KIND,
        "verifier_status": "not_run",
        "verifier_result": {
            "trajectory_ref": row["trajectory_ref"], "trajectory_sha256": row["trajectory_sha256"],
            "subtask_index": row["subtask_index"], "item": row["item"],
        },
        "constraint_results": [],
        "evidence_refs": [],
        "exclusion_reasons": ["asset_contribution_case_has_no_outcome_target"],
    }


def _oracle(value: dict, source: str, row: dict, labels: list[dict], targets: dict) -> dict:
    oracle = base_oracle(value, source, {"trajectory": row["trajectory_sha256"]}, version=VERSION)
    oracle["fact"] = _fact(source, row)
    oracle["attribution"] = labels
    oracle["targets"] = targets
    oracle["construction"]["seed"] = SEED
    oracle["construction"]["sampling_pool_id"] = f"{source}:{row['pool']}"
    return oracle


def judge_case(row: dict, judge_system: str, rng: random.Random) -> tuple[dict, dict]:
    """One subtask, every injected asset plus one out-of-scope memory, asked as production asks."""
    record, item = row["record"], row["item"]
    memories, skills, tools = list(row["memories"]), _skills(record, item), _called_tools(record)
    extra = _distractors(row, row["memory_pool"], rng, 1)
    for memory in extra:
        memories.insert(rng.randrange(len(memories) + 1), memory)
    row = {**row, "neutrals": row["neutrals"] + [m["label"] for m in extra]}
    refs = {m["asset_id"]: m["asset_id"] for m in memories}
    trajectory = _steps(record, item)
    user = "\n".join([
        f"Subtask: {scrub(record.get('description', ''), item)}",
        f"\nSubtask trajectory (full-legacy evidence):\n{trajectory}",
        f"\nAssets in play this subtask:\n{_judge_assets(memories, skills, tools, refs)}",
    ])
    tool_assets = [{"asset_id": asset_id("tool", t.encode()), "kind": "tool", "text": t} for t in tools]
    visible = [a["asset_id"] for a in [*memories, *skills, *tool_assets]]
    ref_map = {**refs, **{s["name"]: s["asset_id"] for s in skills}, **{t["text"]: t["asset_id"] for t in tool_assets}}
    public = {
        "messages": [
            {"role": "system", "content": f"{_date_anchor(row['date'])}\n\n{judge_system}"},
            {"role": "user", "content": user},
        ],
        "output_schema": _judge_output_schema(),
        "visible_asset_ids": visible,
        "visible_constraint_ids": [],
        "gt_visible": False,
        "temperature": 0,
        "date_anchor": row["date"],
    }
    value = case(row["episode"], "judge", "native_inspection", public, version=VERSION)
    labels = row["positives"] + row["neutrals"]
    targets = {"judge": {
        "outcome": "uncertain", "diagnosis_gradeable": False, "asset_ref_map": ref_map,
        "relevant_asset_ids": [label["asset_id"] for label in row["positives"]], "evidence_spans": [],
    }}
    return value, _oracle(value, row["source"], row, labels, targets)


def manager_case(row: dict, curation_system: str, rng: random.Random) -> tuple[dict, dict]:
    """Curation before the subtask runs: one operation-matched memory among shuffled candidates."""
    record, item = row["record"], row["item"]
    extra = _distractors(row, row["memory_pool"], rng, 3)
    pool = [*row["memories"], *extra]
    rng.shuffle(pool)
    skills, tools = _skills(record, item), _called_tools(record)
    lines = [f"Subtask: {scrub(record.get('description', ''), item)}", "",
             "Candidate MEMORIES (id | type | track-record | content):"]
    lines += [f"- {m['asset_id']} | {m['type']} | - | {m['text']}" for m in pool] or ["(none)"]
    lines += ["", "Candidate SKILLS (name | abstract | tools):"]
    lines += [f"- {s['asset_id']} | {s['name']} | {s['abstract']} | {', '.join(s['tools'])}" for s in skills] \
        or ["(none)"]
    tool_assets = [{"asset_id": asset_id("tool", t.encode()), "kind": "tool", "text": t} for t in tools]
    lines += ["", "Available TOOLS (name | description):"]
    lines += [f"- {t['asset_id']} | {t['text']}" for t in tool_assets] or ["(none)"]
    candidates = [{"asset_id": a["asset_id"], "kind": a["kind"], "text": a["text"]}
                  for a in [*pool, *skills, *tool_assets]]
    public = {
        "messages": [
            {"role": "system", "content": curation_system},
            {"role": "user", "content": "\n".join(lines)},
        ],
        "output_schema": _manager_output_schema(),
        "candidate_assets": candidates,
        "budgets": {"memory": MANAGER_MEMORY_BUDGET, "skill": len(skills), "tool": len(tool_assets)},
    }
    value = case(row["episode"], "manager", "native_curation", public, version=VERSION)
    labels = row["positives"] + row["neutrals"] + [m["label"] for m in extra]
    useful = [label["asset_id"] for label in row["positives"]]
    # Selecting any one operation-matched memory meets the requirement. Out-of-scope memories are
    # unscored distractors.
    targets = {"manager": {
        "must_select": useful if len(useful) == 1 else [], "must_not_select": [], "optional": [],
        "evidence_status": "mechanism", "equivalence_groups": [useful] if len(useful) > 1 else [],
        "acceptable_count_range": None,
    }}
    return value, _oracle(value, row["source"], row, labels, targets)


def _rows(source: str, memory_pool: dict) -> list[dict]:
    """Every gradeable subtask: one row per (trajectory, subtask), first attempt only."""
    from extraction.native_task_trace import contaminated

    rows, seen_items = [], set()
    for pool in RESULTS[source]:
        for path in sorted((REPO_ROOT / f"code/ouroboros-framework/results/{RESULTS_BASE[source]}/{pool}").glob("*.json")):
            if ".attempt" in path.name and not path.name.endswith(".attempt1.json"):
                continue
            try:
                trajectory = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue
            if not isinstance(trajectory, dict) or contaminated(trajectory):
                continue
            item = str(trajectory.get("item_id") or trajectory.get("task_id") or path.stem)
            if item in seen_items:
                continue
            seen_items.add(item)
            tools = (trajectory.get("context") or {}).get("past_tools") or []
            available = [t["name"] for t in tools if isinstance(t, dict) and t.get("name")]
            ref = path.relative_to(REPO_ROOT).as_posix()
            digest = hash_file(path)
            for record in trajectory.get("subtask_records") or []:
                row = _row(source, pool, ref, digest, trajectory, record, item, available, memory_pool)
                if row:
                    rows.append(row)
    return rows



def _row(source, pool, ref, digest, trajectory, record, item, available, memory_pool) -> dict | None:
    if not isinstance(record, dict) or not isinstance(record.get("index"), int):
        return None
    description = record.get("description")
    if not isinstance(description, str) or not description.strip() or not _safe_value(description):
        return None
    if not (record.get("raw_io") or {}).get("turns"):
        return None
    memories = _memories(record, item)
    if not memories or len({m["asset_id"] for m in memories}) != len(memories):
        return None
    for memory in memories:
        memory_pool.setdefault(memory["asset_id"], memory)
    frame = rules.scope(source, record, available)
    positives = _positives(memories, record, frame, item)
    if not positives:
        return None
    trajectory_text = _steps(record, item)
    # AppWorld traces always carry in-environment credentials; only grader material is a leak.
    if len(trajectory_text) > MAX_TRAJECTORY_CHARS or GRADER_LEAK.search(trajectory_text):
        return None
    useful_ids = {p["asset_id"] for p in positives}
    neutrals = [n for n in (_neutral(m, frame, description) for m in memories) if n and n["asset_id"] not in useful_ids]
    episode = stable_id(source, "asset-contribution", ref, str(record["index"]))
    if len(memories) > 1 and len({m["text"] for m in memories}) != len(memories):
        return None
    return {
        "source": source, "pool": pool, "trajectory_ref": ref, "trajectory_sha256": digest,
        "subtask_index": record["index"], "item": item, "record": record, "frame": frame,
        "episode": episode, "date": _date(trajectory), "positives": positives, "neutrals": neutrals,
        "memories": memories, "memory_pool": memory_pool,
    }


def _distractors(row: dict, pool: dict, rng: random.Random, count: int) -> list[dict]:
    """Out-of-scope memories recorded elsewhere in the same source, each with its neutral label."""
    present = {m["text"] for m in row["memories"]}
    options = []
    for memory in sorted(pool.values(), key=lambda m: m["asset_id"]):
        if memory["text"] in present or rules.positive(memory["text"], row["record"]):
            continue
        label = _neutral(memory, row["frame"], row["record"].get("description", ""))
        if label:
            options.append({**memory, "label": label})
    return rng.sample(options, min(count, len(options)))


def build(*, root: Path = BENCH_ROOT, dry_run: bool = False) -> dict:
    from ouroboros.core.prompts import DELIVER_CURATION_SYSTEM, build_judge_subtask_assets_system

    output = root / OUTPUT_ROOT
    if output.exists() and not dry_run:
        raise FileExistsError(f"refusing to overwrite asset-contribution suite: {output}")
    rng = random.Random(SEED)
    judge_system = build_judge_subtask_assets_system()
    entries, hashes, summary = [], {}, Counter()
    for source in RESULTS:
        rows = _rows(source, {})
        pool = {}
        for row in rows:
            pool.update({m["asset_id"]: m for m in row["memories"]})
        for row in rows:
            row["memory_pool"] = pool
        used: set[str] = set()
        judged = _sample(rows, JUDGE_QUOTA[source], rng, used)
        managed = _sample(rows, MANAGER_QUOTA[source], rng, used)
        summary[f"{source}:pool_subtasks"] = len(rows)
        summary[f"{source}:pool_items"] = len({r["item"] for r in rows})
        for role, chosen in (("judge", judged), ("manager", managed)):
            for row in chosen:
                value, oracle = (
                    judge_case(row, judge_system, rng) if role == "judge"
                    else manager_case(row, DELIVER_CURATION_SYSTEM, rng)
                )
                summary[f"{source}:{role}"] += 1
                summary[f"{role}:useful_labels"] += sum(a["label"] == "useful" for a in oracle["attribution"])
                summary[f"{role}:neutral_labels"] += sum(a["label"] == "neutral" for a in oracle["attribution"])
                if dry_run:
                    continue
                case_path = output / "cases" / role / f"{value['case_id']}.json"
                oracle_path = output / "oracles" / role / f"{value['case_id']}.json"
                entries.append({
                    "case_id": value["case_id"], "role": role,
                    "case_ref": case_path.relative_to(root).as_posix(), "case_sha256": write(case_path, value),
                })
                hashes[value["case_id"]] = write(oracle_path, oracle)
    if not dry_run:
        _write_manifest(root, output, entries, hashes, summary)
    return dict(sorted(summary.items()))


def _write_manifest(root: Path, output: Path, entries: list, hashes: dict, summary: Counter) -> None:
    write(output / "oracles" / "integrity.json", hashes)
    index = output / "source_index.json"
    write(index, {"schema_version": 1, "oracle_hashes": hashes, "selection": dict(summary),
                  "rule_version": VERSION, "seed": SEED})
    entries.sort(key=lambda entry: (entry["role"], entry["case_id"]))
    write(output / "manifest.json", {
        "schema_version": 1, "manifest_id": VERSION, "split": "dev", "seed": SEED,
        "source_index_ref": index.relative_to(root).as_posix(), "source_index_sha256": hash_file(index),
        "build_versions": {"indexer": VERSION, "prompts": {"judge": VERSION, "manager": VERSION}, "schema": 1},
        "cases": entries,
    })


def _sample(rows: list[dict], quota: int, rng: random.Random, used: set[str]) -> list[dict]:
    """One subtask per task item; items already used by the other role are skipped first."""
    by_item = defaultdict(list)
    for row in rows:
        by_item[row["item"]].append(row)
    items = sorted(by_item)
    rng.shuffle(items)
    fresh = [i for i in items if i not in used]
    chosen = (fresh + [i for i in items if i in used])[:quota]
    used.update(chosen)
    return [rng.choice(sorted(by_item[i], key=lambda r: r["subtask_index"])) for i in chosen]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(dry_run=args.dry_run), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
