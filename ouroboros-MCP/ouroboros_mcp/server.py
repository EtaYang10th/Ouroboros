"""ouroboros as an MCP server: asset push, distillation, GT-based asset labeling."""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import sys
from typing import Annotated, Any, Optional

from pydantic import Field
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from ouroboros_mcp.runtime import McpConfig, Runtime, load_config

INSTRUCTIONS = """\
ouroboros-mcp keeps a pool of lessons (memories) and playbooks (skills) that grows from
the trajectories you submit. Typical loop per task:
1. ouro_retrieve(query, scene, keywords) before working; paste `context` into your prompt
   and keep `delivery_id`.
2. ouro_search_memory when stuck mid-task (also returns a delivery_id).
3. ouro_distill(task, trajectory, outcome, delivery_ids) when the task ends.
4. ouro_label(task, trajectory, ground_truth, delivery_ids) only when a ground truth exists.
Use the same task_id for distill and label of one task."""

_cfg: Optional[McpConfig] = None
_runtime: Optional[Runtime] = None
_start_lock: Optional[asyncio.Lock] = None


async def runtime() -> Runtime:
    global _runtime, _start_lock
    if _start_lock is None:
        _start_lock = asyncio.Lock()
    async with _start_lock:
        if _runtime is None:
            _runtime = await Runtime(_cfg or load_config()).start()
    return _runtime


async def _call(method: str, *args, **kwargs) -> dict:
    """Bad arguments reach the caller as a readable tool error; crashes stay generic."""
    rt = await runtime()
    try:
        return await getattr(rt, method)(*args, **kwargs)
    except ValueError as e:
        raise ToolError(str(e)) from e


@contextlib.asynccontextmanager
async def _lifespan(_server):
    global _runtime
    rt = await runtime()
    try:
        yield {}
    finally:
        rt.close()
        _runtime = None


mcp = MCPServer("ouroboros", instructions=INSTRUCTIONS, lifespan=_lifespan)

Trajectory = Annotated[Any, Field(description=(
    "What happened. Either one string (a narrated summary) or a list of steps. A step is a "
    "string or an object {type: thought|action|observation, content, tool_name, tool_input, "
    "tool_output, success, error}. Full, partial and narrated trajectories are all accepted."))]
TaskText = Annotated[str, Field(description="The task the agent was solving, as given to it.")]
DeliveryIds = Annotated[Optional[list[str]], Field(
    description="delivery_id values returned by ouro_retrieve / ouro_search_memory for this task.")]
TaskId = Annotated[Optional[str], Field(
    description="Your id for this task. Pass the same id to ouro_distill and ouro_label.")]


@mcp.tool()
async def ouro_retrieve(
    query: Annotated[str, Field(description="What you are about to do: the task or the current sub-goal.")],
    scene: Annotated[str, Field(description=(
        "One sentence on the situation and what must be decided or produced. "
        "Leave scene and keywords empty to let the manager write them."))] = "",
    keywords: Annotated[Optional[list[str]], Field(description=(
        "3-8 searchable terms: entities, actions, error names, domain words."))] = None,
    task: Annotated[str, Field(description="The whole task, when query is only a sub-goal.")] = "",
    tags: Annotated[Optional[dict[str, list[str]]], Field(
        description="Optional {axis: [values]} that softly favors lessons with the same tags.")] = None,
) -> dict:
    """Push the memories and skills relevant to this query (coarse recall, then manager selection).

    Returns `context` (ready to paste into your prompt), the selected `memories` and `skills`,
    and a `delivery_id` to pass to ouro_distill / ouro_label later."""
    return await _call("retrieve", query, scene=scene, keywords=keywords, tags=tags, task=task)


@mcp.tool()
async def ouro_search_memory(
    query: Annotated[str, Field(description="What you need a lesson about, in one sentence.")],
    keywords: Annotated[Optional[list[str]], Field(description="Searchable terms.")] = None,
) -> dict:
    """Pull past lessons on demand mid-task. Returns `context`, `memories` and a `delivery_id`."""
    return await _call("search_memory", query, keywords)


@mcp.tool()
async def ouro_distill(
    task: TaskText,
    trajectory: Trajectory,
    outcome: Annotated[Optional[str], Field(description=(
        "success | failure | partial, your honest assessment. Required unless ground_truth is "
        "given, in which case the judge grades it."))] = None,
    final_answer: Annotated[str, Field(description="The final answer or deliverable.")] = "",
    diagnosis: Annotated[str, Field(description="Why it succeeded or failed, if known.")] = "",
    delivery_ids: DeliveryIds = None,
    ground_truth: Annotated[Optional[str], Field(description=(
        "The correct answer, if known. A failed task with ground truth writes no task-level memory."))] = None,
    verifier_score: Annotated[Optional[dict[str, float]], Field(description=(
        "Objective score {score, max_score}. When given it decides whether a skill may be distilled."))] = None,
    tools: Annotated[Optional[list[dict[str, str]]], Field(description=(
        "Your own tools [{name, description}] so a distilled skill can refer to them."))] = None,
    task_id: TaskId = None,
) -> dict:
    """Distill reusable memories (and a skill, on success) from a finished task's trajectory."""
    return await _call(
        "distill", task, trajectory, outcome=outcome, final_answer=final_answer, diagnosis=diagnosis,
        delivery_ids=delivery_ids, ground_truth=ground_truth, verifier_score=verifier_score,
        tools=tools, task_id=task_id)


@mcp.tool()
async def ouro_label(
    task: TaskText,
    trajectory: Trajectory,
    ground_truth: Annotated[str, Field(description="The correct answer. Labeling is only done against it.")],
    delivery_ids: Annotated[list[str], Field(description="delivery_id values of the assets to label.")],
    final_answer: Annotated[str, Field(description="The answer the agent gave.")] = "",
    task_id: TaskId = None,
) -> dict:
    """Judge the pushed assets against the ground truth: useful / harmful / neutral, with fixes.

    Retirement is not immediate: harmful counts accumulate and the periodic governance
    sweep retires assets whose harm dominates."""
    return await _call("label", task, trajectory, ground_truth, delivery_ids,
                       final_answer=final_answer, task_id=task_id)


@mcp.tool()
async def ouro_govern(
    sweeps: Annotated[Optional[list[str]], Field(description=(
        "Any of merge, governance, bucket, compaction. Empty = all."))] = None,
) -> dict:
    """Run pool maintenance now: merge duplicates, promote/narrow/retire by counters, compact skills."""
    return await _call("govern", sweeps)


@mcp.tool()
async def ouro_pool_status(
    top: Annotated[int, Field(description="How many top memories to list.")] = 10,
    events: Annotated[int, Field(description="How many recent asset events to list.")] = 20,
) -> dict:
    """Pool size, top memories, skills with their useful/harmful counts, recent events."""
    return await _call("status", top=top, events=events)


def main(argv: Optional[list[str]] = None) -> None:
    global _cfg
    ap = argparse.ArgumentParser(prog="ouroboros-mcp")
    ap.add_argument("--config", help="config.yaml path (default: source config, then packaged defaults)")
    ap.add_argument("--pool", help="asset pool name (overrides config)")
    ap.add_argument("--pool-dir", help="pool root dir (overrides config)")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _cfg = load_config(args.config, pool_name=args.pool, pool_dir=args.pool_dir)
    if args.transport == "stdio":
        mcp.run("stdio")
    else:
        mcp.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
