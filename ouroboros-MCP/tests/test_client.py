"""The optional client keeps task evidence separate from MCP transport details."""
from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys

import pytest
from mcp.types import CallToolResult, TextContent

from ouroboros_mcp import adapters
from ouroboros_mcp._engine.runtime.manager import Manager
from ouroboros_mcp.client import McpToolError, OuroborosClient, open_http_client, open_stdio_client


def _result(data: dict, *, error: bool = False, structured: bool = True) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(text=json.dumps(data))],
        structuredContent=data if structured else None,
        isError=error,
    )


class FakeSession:
    def __init__(self, replies=None):
        self.calls = []
        self.replies = list(replies or [])

    async def call_tool(self, name, arguments, **kwargs):
        self.calls.append((name, arguments, kwargs))
        if not self.replies:
            return _result({"status": "ok"})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


async def test_delivery_ids_are_per_task_ordered_and_deduplicated():
    session = FakeSession([
        _result({"delivery_id": "first", "context": "lesson"}),
        _result({"delivery_id": "first", "context": "same lesson"}, structured=False),
        _result({"delivery_id": "second", "context": "another lesson"}),
        _result({"delivery_id": "other", "context": "unrelated"}),
    ])
    client = OuroborosClient(session)
    a = client.task("task a", task_id="a")
    b = client.task("task b", task_id="b")

    assert (await a.retrieve("query", scene="scene", keywords=["key"]))["context"] == "lesson"
    await a.retrieve("query again")
    await a.search_memory("follow-up")
    await b.retrieve("different task")
    assert a.delivery_ids == ["first", "second"]
    assert b.delivery_ids == ["other"]
    assert session.calls[0][0] == "ouro_retrieve"
    assert session.calls[0][1]["query"] == "query"
    assert session.calls[0][1]["scene"] == "scene"
    assert session.calls[0][1]["keywords"] == ["key"]
    assert session.calls[2][0] == "ouro_search_memory"

    copied = a.delivery_ids
    copied.append("injected")
    assert a.delivery_ids == ["first", "second"]


async def test_real_tool_result_and_error_become_action_and_observation():
    task = OuroborosClient(FakeSession()).task("find result", task_id="case")
    task.add_step("thought", "I need to look this up")
    pending = task.start_tool("lookup", {"q": "alpha"}, description="Search records")
    task.finish_tool(pending, output={"answer": 42})
    task.record_tool("calculate", {"x": 1}, error="division failed")

    steps = task.trajectory
    assert [s["type"] for s in steps] == [
        "thought", "action", "observation", "action", "observation"
    ]
    assert steps[1]["tool_name"] == "lookup"
    assert steps[1]["tool_input"] == {"q": "alpha"}
    assert "42" in steps[2]["content"]
    assert "division failed" in steps[4]["content"]
    assert steps[3]["success"] is False

    steps[2]["content"] = "mutated"
    assert "42" in task.trajectory[2]["content"]
    formatted = Manager._format_trajectory_for_distill(
        None, adapters.to_steps(task.trajectory)
    )
    assert "lookup result:" in formatted
    assert "42" in formatted
    assert "division failed" in formatted


def test_long_tool_output_is_bounded_but_visible_in_observation():
    task = OuroborosClient(FakeSession()).task("inspect log", max_output_chars=20)
    task.record_tool("read_log", {"path": "log"}, output="x" * 100)
    action, observation = task.trajectory
    assert action["tool_output"] == "x" * 20 + "...[truncated]"
    assert action["tool_output"] in observation["content"]


async def test_distillation_uses_finished_answer_full_trajectory_and_task_ids():
    session = FakeSession([
        _result({"delivery_id": "one", "context": "lesson"}),
        _result({"task_memories": ["lesson"]}),
    ])
    task = OuroborosClient(session).task("solve problem", task_id="case-7")
    await task.retrieve("solve problem")
    task.record_tool("search", {"query": "value"}, output={"value": 7})
    with pytest.raises(ValueError):
        await task.distill("success")

    task.finish("The answer is 7")
    await task.distill("success", diagnosis="Checked the source")
    name, args, _ = session.calls[-1]
    assert name == "ouro_distill"
    assert args["task"] == "solve problem"
    assert args["task_id"] == "case-7"
    assert args["delivery_ids"] == ["one"]
    assert args["final_answer"] == "The answer is 7"
    assert args["outcome"] == "success"
    assert args["diagnosis"] == "Checked the source"
    assert [s["type"] for s in args["trajectory"]] == ["action", "observation"]
    assert "7" in args["trajectory"][1]["content"]
    assert not args.get("ground_truth")
    assert all(name != "ouro_label" for name, _, _ in session.calls)
    with pytest.raises(ValueError):
        await task.distill("success")
    assert [name for name, _, _ in session.calls].count("ouro_distill") == 1


async def test_label_requires_explicit_ground_truth_and_prior_delivery():
    session = FakeSession([
        _result({"delivery_id": "one", "context": "lesson"}),
        _result({"status": "reviewed"}),
    ])
    task = OuroborosClient(session).task("solve", task_id="case")
    no_assets = OuroborosClient(FakeSession()).task("solve without assets")
    no_assets.finish("answer")
    with pytest.raises(ValueError):
        await no_assets.label("correct answer")
    await task.retrieve("solve")
    with pytest.raises(ValueError):
        await task.label("correct answer")
    task.finish("answer")
    with pytest.raises(ValueError):
        await task.label(" ")
    await task.label("correct answer")
    name, args, _ = session.calls[-1]
    assert name == "ouro_label"
    assert args["ground_truth"] == "correct answer"
    assert args["delivery_ids"] == ["one"]
    assert args["final_answer"] == "answer"
    assert args["task_id"] == "case"
    with pytest.raises(ValueError):
        await task.label("correct answer")
    assert [name for name, _, _ in session.calls].count("ouro_label") == 1


async def test_mcp_tool_errors_do_not_create_deliveries_or_successful_observations():
    session = FakeSession([_result({"error": "service unavailable"}, error=True)])
    task = OuroborosClient(session).task("solve")
    with pytest.raises(McpToolError):
        await task.retrieve("query")
    assert task.delivery_ids == []
    assert not any(step.get("success") is True for step in task.trajectory)


async def test_finish_waits_for_an_inflight_asset_retrieval():
    class PausedSession:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def call_tool(self, name, arguments, **kwargs):
            self.started.set()
            await self.release.wait()
            return _result({"delivery_id": "late", "context": "useful"})

    session = PausedSession()
    task = OuroborosClient(session).task("long task")
    pending = asyncio.create_task(task.retrieve("slow query"))
    await asyncio.wait_for(session.started.wait(), timeout=5)
    with pytest.raises(ValueError, match="retrieval"):
        task.finish("answer")
    session.release.set()
    await asyncio.wait_for(pending, timeout=5)
    task.finish("answer")
    assert task.delivery_ids == ["late"]


async def test_stdio_client_connects_to_an_independent_mcp_server():
    server = """
from mcp.server.mcpserver import MCPServer
mcp = MCPServer('minimal')
@mcp.tool()
async def ouro_retrieve(query: str, scene: str = '', keywords: list[str] | None = None,
                        tags: dict | None = None, task: str = '') -> dict:
    return {'delivery_id': 'stdio-delivery', 'context': 'from independent server'}
mcp.run('stdio')
"""
    async with open_stdio_client(command=sys.executable, args=["-c", server]) as client:
        task = client.task("generic task")
        reply = await task.retrieve("generic query")
        assert reply["context"] == "from independent server"
        assert task.delivery_ids == ["stdio-delivery"]


async def test_http_client_connects_to_an_independent_mcp_server():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = """
import sys
from mcp.server.mcpserver import MCPServer
mcp = MCPServer('minimal-http')
@mcp.tool()
async def ouro_retrieve(query: str, scene: str = '', keywords: list[str] | None = None,
                        tags: dict | None = None, task: str = '') -> dict:
    return {'delivery_id': 'http-delivery', 'context': query}
mcp.run('streamable-http', host='127.0.0.1', port=int(sys.argv[1]))
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", server, str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        import httpx
        url = f"http://127.0.0.1:{port}/mcp"
        for _ in range(50):
            if proc.poll() is not None:
                pytest.fail(f"HTTP MCP server exited: {proc.stderr.read().decode()}")
            try:
                async with httpx.AsyncClient(timeout=0.2) as probe:
                    await probe.get(url)
                break
            except httpx.ConnectError:
                await asyncio.sleep(0.1)
        else:
            pytest.fail("HTTP MCP server did not start")
        async with open_http_client(url) as client:
            task = client.task("generic HTTP task")
            reply = await task.retrieve("HTTP query")
            assert reply["context"] == "HTTP query"
            assert task.delivery_ids == ["http-delivery"]
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def test_client_import_does_not_require_original_ouroboros_package(tmp_path):
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'ouroboros' or name.startswith('ouroboros.'):
        raise AssertionError('original framework import attempted: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from ouroboros_mcp.client import OuroborosClient, open_stdio_client, open_http_client
assert OuroborosClient and open_stdio_client and open_http_client
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path,
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
