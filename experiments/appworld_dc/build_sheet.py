"""Build the AppWorld Dynamic Cheatsheet adaptation from a frozen source stream."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FRAMEWORK = ROOT / "ouroboros-framework"
DATA_ROOT = ROOT / "dataset" / "appworld" / "data"
MODEL = "gemini-3.7-flash"
SOURCE_ROOT = FRAMEWORK / "results" / "appworld" / MODEL / "table1_w_evo_rep1_paper"
# The upstream cumulative curator receives twice the default generator budget.
DC_CURATOR_MAX_TOKENS = 2 * 2048
sys.path.insert(0, str(FRAMEWORK))


def source_records(source_root: Path = SOURCE_ROOT) -> list[dict[str, Any]]:
    records = []
    for split in ("train", "dev"):
        ids_path = DATA_ROOT / "datasets" / f"{split}.txt"
        ids = [line.strip() for line in ids_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(ids) != {"train": 90, "dev": 57}[split]:
            raise ValueError(f"Unexpected number of tasks in {split}")
        source_dir = source_root / f"trajectories_{split}"
        for item_id in ids:
            path = source_dir / f"{item_id}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing R1 source trajectory: {path}")
            record = json.loads(path.read_text(encoding="utf-8"))
            meta = record.get("run_meta") or {}
            if record.get("item_id") != item_id or meta.get("dataset") != "appworld" or meta.get("frozen"):
                raise ValueError(f"Unexpected source run for {item_id}: {meta}")
            if int(meta.get("max_task_replans", -1)) != 2:
                raise ValueError(f"R1 source for {item_id} used a different replan budget")
            if not isinstance(record.get("verifier_score"), dict):
                raise ValueError(f"R1 source for {item_id} has no AppWorld verifier result")
            record["_source_split"] = split
            record["_source_path"] = str(path)
            records.append(record)
    if len(records) != 147 or len({row.get("item_id") for row in records}) != 147:
        raise ValueError(f"Expected 147 unique R1 train/dev traces, found {len(records)}")
    return records


def source_digest(records: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in records:
        path = Path(row["_source_path"])
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def compact_trace(record: dict[str, Any], limit: int = 14000) -> str:
    lines = []
    for step in record.get("trajectory", []) or []:
        kind = str(step.get("step_type", "step"))
        content = str(step.get("content", "") or "")
        tool = str(step.get("tool_name", "") or "")
        result = step.get("tool_result")
        if isinstance(result, dict):
            result_text = str(result.get("output", "") or "")
            if result_text:
                content = f"{content}\nResult: {result_text}" if content else result_text
        prefix = f"{kind}{' [' + tool + ']' if tool else ''}: "
        lines.append(prefix + content.strip())
    rendered = "\n".join(line for line in lines if line.strip())
    if len(rendered) <= limit:
        return rendered
    head = limit // 3
    tail = limit - head
    return rendered[:head] + "\n[Earlier trace omitted]\n" + rendered[-tail:]


def merge_usage(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + int(value)


async def process_dynamic_cheatsheet(record, state, llm, usage):
    query = str(record.get("query", ""))
    trace = compact_trace(record)
    system = (
        "You are the Dynamic Cheatsheet cumulative curator. Update one concise cheatsheet using the "
        "previous sheet, the current AppWorld task, and its actual agent interaction. You do not get "
        "an external success label or verifier feedback. Preserve useful general lessons; correct, "
        "merge, or remove stale and duplicated advice. Keep only reusable AppWorld API strategies, "
        "documentation lookup, authentication, pagination, state verification, and completion patterns. "
        "Do not retain task-specific names, credentials, IDs, dates, or answer values. Keep the full "
        "sheet below 2,000 words. Return only the complete updated cheatsheet as Markdown text, "
        "without JSON or an outer code fence."
    )
    response = await llm.chat(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": (
                f"Previous cheatsheet:\n{state.get('cheatsheet', '') or '(empty)'}\n\n"
                f"Current task:\n{query}\n\nInteraction trace:\n{trace}\n\n"
                "Return the complete updated cheatsheet, not a delta."
            )},
        ],
        temperature=0.2,
        max_tokens=DC_CURATOR_MAX_TOKENS,
        phase="manager.baseline_dynamic_cheatsheet.curator",
    )
    response_text = str(response.content or "")
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL).strip()
    if text.startswith("```") and text.rstrip().endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()
    if not text:
        raise ValueError(f"dynamic_cheatsheet curator returned empty text for {record['item_id']}")
    call_usage = {
        "calls": 1,
        "prompt_tokens": int(getattr(response, "prompt_tokens", 0) or 0),
        "completion_tokens": int(getattr(response, "completion_tokens", 0) or 0),
        "reasoning_tokens": int(getattr(response, "reasoning_tokens", 0) or 0),
    }
    call_usage["accounted_tokens"] = (
        call_usage["prompt_tokens"] + call_usage["completion_tokens"] + call_usage["reasoning_tokens"]
    )
    merge_usage(usage, call_usage)
    words = text.split()
    if len(words) > 2000:
        text = " ".join(words[:2000])
    state["cheatsheet"] = text


async def main(args) -> None:
    records = source_records(args.source)
    digest = source_digest(records)
    config = {
        "method": "dynamic_cheatsheet",
        "model": MODEL,
        "curator_max_tokens": DC_CURATOR_MAX_TOKENS,
        "source_sha256": digest,
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_task_count": len(records),
    }
    print(json.dumps(config), flush=True)
    if args.check:
        return

    from ouroboros.core.config import apply_environment_overrides, configure_dataset_settings
    from ouroboros.core.embeddings import EmbeddingClient
    from ouroboros.core.llm import LLMClient
    from ouroboros.core.schemas import Memory, MemoryType, MemoryUsageMode, Provenance
    from experiment_common import write_json

    out = args.output.resolve()
    checkpoint = out / "state.json"
    state = {"config": config, "completed": [], "cheatsheet": "", "usage": {}}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        completed = state["completed"]
        if len(completed) > len(records) or state.get("config") != config or completed != [r["item_id"] for r in records[:len(completed)]]:
            raise ValueError("Changed source, budget, code or ordering. Use a new output directory.")
    elif (out / "pool.json").exists():
        raise ValueError("An untracked pool already exists here. Use a new output directory.")
    settings, _ = configure_dataset_settings("appworld")
    apply_environment_overrides(settings)
    settings.role_llm.clear()
    settings.llm.default_model = MODEL
    settings.llm.thinking = None
    if not settings.llm.base_url or not settings.llm.api_key:
        raise ValueError("Set the AppWorld model endpoint and credentials.")
    llm = LLMClient()
    embedder = EmbeddingClient()
    await embedder.health_check()
    for record in records[len(state["completed"]):]:
        await process_dynamic_cheatsheet(record, state, llm, state["usage"])
        state["completed"].append(record["item_id"])
        write_json(checkpoint, state)
        print(len(state["completed"]), record["item_id"], state["usage"]["accounted_tokens"], flush=True)

    text = state["cheatsheet"]
    vector = await embedder.embed_single(text)
    memory = Memory(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"baseline-compare:dynamic-cheatsheet:{digest}")),
        type=MemoryType.STRATEGIC, content=text, embedding=vector,
        usage_mode=MemoryUsageMode.ON_DEMAND, provenance=Provenance.EVOLVED,
        source_task_id="train_dev_cumulative",
    )
    pool = out / "pool.json"
    write_json(pool, [{"memory": memory.model_dump(mode="json"), "vector": vector}])
    write_json(out / "pool_meta.json", {
        **config, "source_task_ids": state["completed"], "writer_usage": state["usage"],
        "pool_sha256": hashlib.sha256(pool.read_bytes()).hexdigest(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE_ROOT)
    parser.add_argument("--output", type=Path, default=HERE / "runs" / "build")
    parser.add_argument("--check", action="store_true", help="Validate all source records without model calls")
    asyncio.run(main(parser.parse_args()))
