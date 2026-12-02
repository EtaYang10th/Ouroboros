"""Optional, framework-neutral Python client for the Ouroboros MCP server.

Native MCP clients can call the server tools directly. This module helps Python
hosts without built-in MCP support retain delivery IDs and submit observed work.
It never runs the host's tools or infers whether an answer is correct.
"""
from __future__ import annotations

import json
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any


class McpToolError(RuntimeError):
    """The MCP server rejected a tool call."""


class McpProtocolError(RuntimeError):
    """The MCP server returned an unexpected tool result."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(_jsonable(value), ensure_ascii=False)


def _result_dict(result: Any) -> dict:
    if isinstance(result, dict):
        raw = result
    elif hasattr(result, "model_dump"):
        raw = result.model_dump(mode="json", by_alias=True)
    else:
        raise McpProtocolError("MCP tool returned an unsupported result type")
    if not isinstance(raw, dict):
        raise McpProtocolError("MCP tool result must be an object")

    blocks = raw.get("content") or []
    texts = [block.get("text", "") for block in blocks
             if isinstance(block, dict) and block.get("type") == "text"]
    visible = "\n".join(texts).strip()
    if raw.get("isError", raw.get("is_error", False)):
        raise McpToolError(visible or "MCP tool returned an error")

    structured = raw.get("structuredContent", raw.get("structured_content"))
    if structured is None:
        try:
            structured = json.loads(visible)
        except (TypeError, ValueError) as exc:
            raise McpProtocolError("MCP tool returned no JSON object") from exc
    if not isinstance(structured, dict):
        raise McpProtocolError("MCP tool response must be a JSON object")
    return structured


class OuroborosClient:
    """Wrap a connected MCP ClientSession without taking ownership of it."""

    def __init__(self, session: Any, *, timeout: float = 900):
        self.session = session
        self.timeout = float(timeout)
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict:
        result = await self.session.call_tool(
            name, arguments, read_timeout_seconds=self.timeout,
        )
        return _result_dict(result)

    def task(self, task: str, *, task_id: str | None = None,
             max_output_chars: int = 1000) -> EvolutionTask:
        return EvolutionTask(self, task, task_id=task_id,
                             max_output_chars=max_output_chars)


@asynccontextmanager
async def open_stdio_client(command: str = "ouroboros-mcp", args: list[str] | None = None,
                            *, env: dict[str, str] | None = None, cwd: str | None = None,
                            timeout: float = 900):
    """Start and close a stdio MCP server for a Python caller."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=command, args=list(args or []), env=env, cwd=cwd)
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timeout) as session:
            await session.initialize()
            yield OuroborosClient(session, timeout=timeout)


@asynccontextmanager
async def open_http_client(url: str, *, timeout: float = 900):
    """Connect to an existing streamable-HTTP MCP server."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with streamable_http_client(url) as (read, write):
        async with ClientSession(read, write, read_timeout_seconds=timeout) as session:
            await session.initialize()
            yield OuroborosClient(session, timeout=timeout)


class EvolutionTask:
    """Per-task asset IDs and observed trajectory, independent of agent framework."""

    _STEP_KINDS = {"thought", "observation", "reflection"}
    _OUTCOMES = {"success", "failure", "partial"}

    def __init__(self, client: OuroborosClient, task: str, *, task_id: str | None = None,
                 max_output_chars: int = 1000):
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
            raise ValueError("task_id must be a non-empty string")
        if not isinstance(max_output_chars, int) or max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer")
        self.client = client
        self.task = task
        self.task_id = task_id or uuid.uuid4().hex
        self.max_output_chars = max_output_chars
        self._lock = threading.RLock()
        self._delivery_ids: list[str] = []
        self._trajectory: list[dict[str, Any]] = []
        self._tool_descriptions: dict[str, str] = {}
        self._pending: dict[str, int] = {}
        self._inflight_retrievals = 0
        self._finished = False
        self._final_answer = ""
        self._distill_attempted = False
        self._label_attempted = False

    @property
    def delivery_ids(self) -> list[str]:
        with self._lock:
            return list(self._delivery_ids)

    @property
    def trajectory(self) -> list[dict[str, Any]]:
        with self._lock:
            return _jsonable(self._trajectory)

    def _ensure_active(self) -> None:
        if self._finished:
            raise ValueError("task is already finished")

    def _remember_delivery(self, result: dict) -> None:
        delivery_id = result.get("delivery_id")
        if not isinstance(delivery_id, str) or not delivery_id.strip():
            raise McpProtocolError("retrieve response has no delivery_id")
        with self._lock:
            if delivery_id not in self._delivery_ids:
                self._delivery_ids.append(delivery_id)

    async def retrieve(self, query: str, *, scene: str = "", keywords: list[str] | None = None,
                       tags: dict | None = None) -> dict:
        with self._lock:
            self._ensure_active()
            self._inflight_retrievals += 1
        arguments = {"query": query, "scene": scene, "keywords": keywords,
                     "tags": tags, "task": self.task}
        try:
            result = await self.client.call_tool("ouro_retrieve", arguments)
            self._remember_delivery(result)
            return result
        finally:
            with self._lock:
                self._inflight_retrievals -= 1

    async def search_memory(self, query: str, *, keywords: list[str] | None = None) -> dict:
        with self._lock:
            self._ensure_active()
            self._inflight_retrievals += 1
        try:
            result = await self.client.call_tool("ouro_search_memory",
                                                 {"query": query, "keywords": keywords})
            self._remember_delivery(result)
            return result
        finally:
            with self._lock:
                self._inflight_retrievals -= 1

    def add_step(self, kind: str, content: Any) -> None:
        if kind not in self._STEP_KINDS:
            raise ValueError(f"kind must be one of {sorted(self._STEP_KINDS)}")
        with self._lock:
            self._ensure_active()
            self._trajectory.append({"type": kind, "content": _text(content)})

    def start_tool(self, name: str, tool_input: Any, *, description: str = "") -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must be non-empty")
        if not isinstance(description, str):
            raise ValueError("tool description must be a string")
        call_id = uuid.uuid4().hex
        normalized_input = _jsonable(tool_input)
        if not isinstance(normalized_input, dict):
            normalized_input = {"input": normalized_input}
        with self._lock:
            self._ensure_active()
            self._tool_descriptions[name] = description or self._tool_descriptions.get(name, "")
            self._pending[call_id] = len(self._trajectory)
            self._trajectory.append({"type": "action", "content": f"Called {name}",
                                     "tool_name": name, "tool_input": normalized_input})
        return call_id

    def finish_tool(self, call_id: str, *, output: Any = None, error: Any = "",
                    success: bool | None = None) -> None:
        with self._lock:
            self._ensure_active()
            if call_id not in self._pending:
                raise ValueError("unknown or already completed tool call")
            index = self._pending.pop(call_id)
            action = self._trajectory[index]
            name = action["tool_name"]
            value = _text(output)
            error_text = "" if error is None else _text(error)
            if len(value) > self.max_output_chars:
                value = value[:self.max_output_chars] + "...[truncated]"
            if len(error_text) > self.max_output_chars:
                error_text = error_text[:self.max_output_chars] + "...[truncated]"
            tool_success = not bool(error_text) if success is None else bool(success)
            action.update(tool_output=value, success=tool_success, error=error_text)
            summary = (f"{name} result: {value}" if tool_success else
                       f"{name} error: {error_text or 'tool reported failure'}; result: {value}")
            self._trajectory.append({"type": "observation", "content": summary})

    def record_tool(self, name: str, tool_input: Any, *, output: Any = None,
                    error: Any = "", success: bool | None = None,
                    description: str = "") -> None:
        call_id = self.start_tool(name, tool_input, description=description)
        self.finish_tool(call_id, output=output, error=error, success=success)

    def finish(self, final_answer: Any) -> None:
        with self._lock:
            self._ensure_active()
            if self._pending:
                raise ValueError("finish all pending tool calls before ending the task")
            if self._inflight_retrievals:
                raise ValueError("finish all pending asset retrievals before ending the task")
            self._final_answer = _text(final_answer)
            self._finished = True

    def _submission(self) -> dict[str, Any]:
        with self._lock:
            if not self._finished:
                raise ValueError("finish(final_answer) before submitting task feedback")
            return {"task": self.task, "task_id": self.task_id,
                    "trajectory": _jsonable(self._trajectory),
                    "final_answer": self._final_answer,
                    "delivery_ids": list(self._delivery_ids)}

    async def distill(self, outcome: str, *, diagnosis: str = "",
                      verifier_score: dict | None = None) -> dict:
        if outcome not in self._OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(self._OUTCOMES)}")
        arguments = self._submission()
        with self._lock:
            if self._distill_attempted:
                raise ValueError("distill was already attempted for this task")
            self._distill_attempted = True
            arguments.update(outcome=outcome, diagnosis=diagnosis,
                             tools=[{"name": name, "description": description}
                                    for name, description in self._tool_descriptions.items()])
            if verifier_score is not None:
                arguments["verifier_score"] = _jsonable(verifier_score)
        return await self.client.call_tool("ouro_distill", arguments)

    async def label(self, ground_truth: str) -> dict:
        if not isinstance(ground_truth, str) or not ground_truth.strip():
            raise ValueError("label requires verified, non-empty ground_truth")
        arguments = self._submission()
        if not arguments["delivery_ids"]:
            raise ValueError("label requires a prior asset delivery")
        with self._lock:
            if self._label_attempted:
                raise ValueError("label was already attempted for this task")
            self._label_attempted = True
        arguments["ground_truth"] = ground_truth
        return await self.client.call_tool("ouro_label", arguments)
