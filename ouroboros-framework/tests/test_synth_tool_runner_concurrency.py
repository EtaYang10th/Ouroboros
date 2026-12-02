"""Concurrency contracts for the task-scoped synthesized-tool runner."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from ouroboros.runtime.synth_tool_runner import SynthToolRunner

_TOOL = """\
import json
import time
from pathlib import Path


def run(label="", delay=0.0):
    events = Path("events.jsonl")
    with events.open("a") as handle:
        handle.write(json.dumps({"event": "start", "label": label, "time": time.time()}) + "\\n")
    time.sleep(delay)
    with events.open("a") as handle:
        handle.write(json.dumps({"event": "end", "label": label, "time": time.time()}) + "\\n")
    return label
"""


def _runner(work_dir: Path, timeout: float = 10) -> SynthToolRunner:
    return SynthToolRunner(
        work_dir,
        timeout=timeout,
        global_limit=8,
        per_task_limit=4,
        terminate_grace=0.2,
    )


async def test_plain_calls_same_task_run_in_parallel(tmp_path):
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL)
    runner = _runner(tmp_path / "work")
    started = time.monotonic()
    try:
        results = await asyncio.gather(*[
            runner.run(
                tool_name="plain",
                code_path=str(tool),
                tool_input={"label": label, "delay": 1},
                task_context={},
            )
            for label in ("a", "b")
        ])
    finally:
        await runner.aclose()

    assert all(result["success"] for result in results)
    assert time.monotonic() - started < 3


async def test_calls_from_different_tasks_run_in_parallel(tmp_path):
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL)
    runners = [_runner(tmp_path / name) for name in ("task-a", "task-b")]
    started = time.monotonic()
    try:
        results = await asyncio.gather(*[
            runner.run(
                tool_name="plain",
                code_path=str(tool),
                tool_input={"label": str(index), "delay": 1},
                task_context={},
            )
            for index, runner in enumerate(runners)
        ])
    finally:
        await asyncio.gather(*(runner.aclose() for runner in runners))

    assert all(result["success"] for result in results)
    assert time.monotonic() - started < 3


async def test_resource_calls_are_fifo(tmp_path):
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL)
    work = tmp_path / "work"
    runner = _runner(work)
    try:
        first = asyncio.create_task(runner.run(
            tool_name="run_bash", code_path=str(tool),
            tool_input={"label": "first", "delay": 0.5}, task_context={},
            resource_key="sandbox:test",
        ))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(runner.run(
            tool_name="run_bash", code_path=str(tool),
            tool_input={"label": "second", "delay": 0}, task_context={},
            resource_key="sandbox:test",
        ))
        await asyncio.gather(first, second)
    finally:
        await runner.aclose()

    events = [json.loads(line) for line in (work / "events.jsonl").read_text().splitlines()]
    assert [(event["event"], event["label"]) for event in events] == [
        ("start", "first"), ("end", "first"), ("start", "second"), ("end", "second")
    ]


async def test_cancel_kills_only_one_call_and_runner_recovers(tmp_path):
    tool = tmp_path / "tool.py"
    tool.write_text(_TOOL)
    runner = _runner(tmp_path / "work")
    try:
        doomed = asyncio.create_task(runner.run(
            tool_name="plain", code_path=str(tool),
            tool_input={"label": "doomed", "delay": 30}, task_context={},
        ))
        sibling = asyncio.create_task(runner.run(
            tool_name="plain", code_path=str(tool),
            tool_input={"label": "sibling", "delay": 0.2}, task_context={},
        ))
        await asyncio.sleep(0.5)
        doomed.cancel()
        try:
            await doomed
        except asyncio.CancelledError:
            pass
        sibling_result = await sibling
        later_result = await runner.run(
            tool_name="plain", code_path=str(tool),
            tool_input={"label": "later", "delay": 0}, task_context={},
        )
    finally:
        await runner.aclose()

    assert sibling_result["success"] and sibling_result["output"] == "sibling"
    assert later_result["success"] and later_result["output"] == "later"
