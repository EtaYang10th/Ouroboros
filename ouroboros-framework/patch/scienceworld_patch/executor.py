"""Task-owned ScienceWorld execution through the native Ouroboros tool loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import socket
import time
from pathlib import Path
from typing import Any, Callable, Optional

from ouroboros.core.schemas import ContentSource, LLMResponse, ToolResult
from ouroboros.evolution.tool_registry import ToolEntry, ToolSource
from ouroboros.runtime.worker import Executor

from .tools.scienceworld_action import DESCRIPTION, INPUT_SCHEMA

logger = logging.getLogger(__name__)


def _create_environment(action_limit: int):
    from scienceworld import ScienceWorldEnv

    class _ManagedScienceWorldEnv(ScienceWorldEnv):
        def close(self) -> None:
            if getattr(self, "_ouroboros_closed", False):
                return
            # SDK __del__ calls close again, including after a failed close.
            self._ouroboros_closed = True
            if getattr(self, "_gateway", None) is not None:
                super().close()

    return _ManagedScienceWorldEnv(envStepLimit=action_limit)


class _TerminalAwareLLM:
    """Stop the existing tool loop without another model request or lost steps."""

    def __init__(self, executor, delegate):
        self._executor = executor
        self._delegate = delegate

    def __getattr__(self, name):
        return getattr(self._delegate, name)

    async def chat(self, *args, **kwargs):
        executor = self._executor
        native_stop = executor.done or executor._error or executor._closing
        budget_stop = not native_stop and kwargs.get("phase") == "executor.forced_final"
        if native_stop or budget_stop:
            if budget_stop:
                executor.stop_reason = "model_step_limit"
                executor._write_state()
            state = executor.get_execution_summary()
            final_state = {
                key: state[key]
                for key in (
                    "backend", "initialized", "native_score", "native_done", "native_success",
                    "terminal", "stop_reason", "action_attempts", "error",
                )
            }
            return LLMResponse(
                content=json.dumps(final_state, ensure_ascii=False),
                model="scienceworld-jvm",
                finish_reason="scienceworld_terminal" if native_stop else "scienceworld_budget",
            )
        return await self._delegate.chat(*args, **kwargs)


class ScienceWorldExecutor(Executor):
    """One simulator per task; concurrent subtasks share a serialized session."""

    def __init__(self, *args, env=None, action_limit: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._env = env
        self._configured_action_limit = action_limit
        self.action_limit = int(200 if action_limit is None else action_limit)
        if self.action_limit < 1:
            raise ValueError("ScienceWorld action_limit must be positive")
        self._native_lock = asyncio.Lock()
        self._native_calls: set[asyncio.Task] = set()
        self._closing = False
        self._initialized = False
        self._initial_observation = ""
        self._info: dict[str, Any] = {}
        self._state_path: Path | None = None
        self._reset_state()
        self._llm = _TerminalAwareLLM(self, self._llm)
        if self._registry.get("scienceworld_action") is None:
            self._registry.register(ToolEntry(
                id="seed_scienceworld_action",
                name="scienceworld_action",
                description=DESCRIPTION,
                source=ToolSource.BUILTIN,
                provenance="base",
                input_schema=INPUT_SCHEMA,
                tags=["scienceworld", "environment", "base"],
            ))

    def _reset_state(self) -> None:
        self.history: list[dict[str, Any]] = []
        self.action_attempts = 0
        self.tool_call_count = 0
        self.native_done = False
        self.done = False
        self.stop_reason = ""
        self._native_score = 0.0
        self._raw_jvm_score = 0.0
        self._error = ""

    def _options(self, context: dict[str, Any] | None = None) -> dict[str, Any]:
        context = self._task_context if context is None else context
        options = context.get("scienceworld") or {}
        return {
            "task_name": options.get("task_name") or context.get("task_name"),
            "variation_id": options.get(
                "variation_id", context.get("variation", context.get("variation_id", 0))
            ),
            "simplification": options.get("simplification", context.get("simplification", "")),
            "action_limit": (
                options.get("action_limit", 200)
                if self._configured_action_limit is None
                else self._configured_action_limit
            ),
        }

    def set_work_dir(self, work_dir: str | Path) -> Path:
        next_directory = Path(work_dir).expanduser()
        if (self._initialized or self._native_calls) and next_directory != self._work_dir:
            raise RuntimeError("reset the ScienceWorld session before changing its work directory")
        previous_path = self._state_path
        directory = super().set_work_dir(work_dir)
        if self._task_context:
            from .evaluation.native_verifier import register_state, unregister_state

            if previous_path is not None:
                unregister_state(self._task_context, previous_path)
            self._state_path = directory / "scienceworld" / "state.json"
            register_state(self._task_context, self._state_path)
            self._write_state()
        return directory

    def set_task_context(self, ctx: dict[str, Any]) -> None:
        next_context = dict(ctx or {})
        if self._initialized or self._native_calls:
            if (
                next_context.get("item_id") != self._task_context.get("item_id")
                or next_context.get("run_id") != self._task_context.get("run_id")
                or self._options(next_context) != self._options()
            ):
                raise RuntimeError("reset the ScienceWorld session before binding another task")
        previous_context, previous_path = self._task_context, self._state_path
        super().set_task_context(ctx)
        self.action_limit = int(self._options()["action_limit"])
        if self.action_limit < 1:
            raise ValueError("ScienceWorld action_limit must be positive")
        self._state_path = self._work_dir / "scienceworld" / "state.json"
        from .evaluation.native_verifier import register_state, unregister_state

        if previous_path is not None:
            unregister_state(previous_context, previous_path)
        register_state(self._task_context, self._state_path)
        self._write_state()

    def terminal_instruction(self) -> str:
        return (
            "ScienceWorld completion is determined by this task's native simulator. "
            "Declare the task complete only when the latest native_score is 100 "
            "and native_done is true. terminal=true alone may mean an action limit, "
            "not success. If the simulator is still active and turns remain, keep "
            "acting rather than submitting a prose plan as a completed task. If "
            "the budget ends, the environment fails, or it terminates without "
            "success, report the observed score, native_done, stop_reason and "
            "unfinished goal honestly. Proposed or unexecuted remedies are "
            "unverified; never claim they worked. After an invalid action, do "
            "not repeat the same command without changing its input or relevant "
            "world state: inspect help or valid with a specific action/object "
            "filter. A truncated valid list is incomplete; narrow the filter. "
            "An unchanged score alone does not imply an invalid action; heating "
            "and waiting can advance the world before a reward appears. Use "
            "look/inventory modes for passive observations without advancing time."
        )

    async def execute(
        self,
        query: str,
        context: str = "",
        available_tools: Optional[list[str]] = None,
        on_step: Optional[Callable[[Any], Any]] = None,
        search_memory: Optional[Callable[[str, list], Any]] = None,
        is_terminal: bool = False,
        extra_steps: int = 0,
    ):
        try:
            await self.initialize()
        except Exception:
            if not self._error and not self._closing:
                raise
        if self.stop_reason == "model_step_limit" and not self.done:
            self.stop_reason = ""
            self._write_state()
        if available_tools is not None:
            available_tools = list(dict.fromkeys([*available_tools, "scienceworld_action"]))
        steps, raw_io = await super().execute(
            query=query,
            context=context,
            available_tools=available_tools,
            on_step=on_step,
            search_memory=search_memory,
            is_terminal=is_terminal,
            extra_steps=extra_steps,
        )
        for turn in raw_io.get("turns", []):
            reason = turn.get("finish_reason")
            if reason in {"scienceworld_terminal", "scienceworld_budget"}:
                turn["content_source"] = "native_environment"
                turn["native_stop"] = reason == "scienceworld_terminal"
                if reason == "scienceworld_budget":
                    turn["budget_stop"] = True
        if (
            raw_io.get("turns") and steps
            and raw_io["turns"][-1].get("content_source") == "native_environment"
        ):
            steps[-1].content_source = ContentSource.TOOL_OUTPUT
        return steps, raw_io

    def _ensure_env(self):
        if self._initialized:
            return self._env
        options = self._options()
        if not options["task_name"]:
            raise ValueError("ScienceWorld task_name is missing from task context")
        try:
            if self._env is None:
                if shutil.which("java") is None:
                    raise RuntimeError("Java is missing from PATH; activate the ouroboros conda environment")
                # The upstream constructor launches Java before opening its socket.
                # Check permission first so a denied socket cannot strand that JVM.
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                        probe.bind(("127.0.0.1", 0))
                except OSError as exc:
                    raise RuntimeError(f"ScienceWorld requires local JVM sockets: {exc}") from exc
                self._env = _create_environment(self.action_limit)
            self._env.load(
                options["task_name"],
                int(options["variation_id"]),
                str(options["simplification"]),
                generateGoldPath=False,
            )
            observation, info = self._env.reset()
            from .config.task_families import canonical_task_name

            if canonical_task_name(info["taskName"]) != canonical_task_name(options["task_name"]):
                raise RuntimeError("ScienceWorld loaded a different task")
            if int(info["variationIdx"]) != int(options["variation_id"]):
                raise RuntimeError("ScienceWorld loaded a different variation")
            if str(info["simplificationStr"]) != str(options["simplification"]):
                raise RuntimeError("ScienceWorld loaded different simplifications")
            self._initial_observation = observation
            self._info = dict(info)
            self._native_score = float(info["score"])
            self._raw_jvm_score = float(self._env.server.getScore())
            self.native_done = bool(self._env.server.getCompleted()) or self._native_score < 0
            self.done = self.native_done
            self._initialized = True
            self._error = ""
            self._write_state()
        except Exception as exc:
            self._initialized = False
            self._error = f"{type(exc).__name__}: {exc}"
            self.stop_reason = "simulator_error"
            self.done = True
            self._close_env()
            self._write_state()
            raise
        return self._env

    async def initialize(self) -> dict[str, Any]:
        """Load the requested task without calling a model or consuming an action."""
        call = asyncio.create_task(self._initialize_native())
        self._native_calls.add(call)
        call.add_done_callback(self._native_calls.discard)
        return await asyncio.shield(call)

    async def _initialize_native(self) -> dict[str, Any]:
        async with self._native_lock:
            if self._closing:
                raise RuntimeError("ScienceWorld executor is closed")
            await asyncio.to_thread(self._ensure_env)
            return self.get_execution_summary()

    async def reference_action_sequence(self) -> list[str]:
        """Generate a current-engine reference for preflight, then reload normally."""
        call = asyncio.create_task(self._reference_action_sequence_native())
        self._native_calls.add(call)
        call.add_done_callback(self._native_calls.discard)
        return await asyncio.shield(call)

    async def _reference_action_sequence_native(self) -> list[str]:
        async with self._native_lock:
            if self._closing:
                raise RuntimeError("ScienceWorld executor is closed")
            return await asyncio.to_thread(self._reference_action_sequence_serial)

    def _reference_action_sequence_serial(self) -> list[str]:
        env = self._ensure_env()
        options = self._options()
        try:
            env.load(
                options["task_name"],
                int(options["variation_id"]),
                str(options["simplification"]),
                generateGoldPath=True,
            )
            actions = list(env.get_gold_action_sequence())
            if not actions or any(
                not isinstance(action, str) or not action.strip() or action.startswith("ERROR:")
                for action in actions
            ):
                raise RuntimeError("ScienceWorld did not generate a valid reference action sequence")
            return actions
        finally:
            # Reference generation can leave the simulator at its winning state.
            self._initialized = False
            self._initial_observation = ""
            self._info = {}
            self._reset_state()
            self._ensure_env()

    async def execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]] = None,
    ) -> ToolResult:
        if tool_name != "scienceworld_action":
            return await super().execute_tool(tool_name, tool_input, search_memory)
        if self._closing:
            return ToolResult(tool_name=tool_name, success=False, output="Simulator is closed.")

        # Keep the lock held when the caller is cancelled during a threaded JVM call.
        call = asyncio.create_task(self._execute_native(tool_input))
        self._native_calls.add(call)
        call.add_done_callback(self._native_calls.discard)
        return await asyncio.shield(call)

    async def _execute_native(self, tool_input: dict[str, Any]) -> ToolResult:
        async with self._native_lock:
            return await asyncio.to_thread(self._execute_serial_native, tool_input)

    def _execute_serial_native(self, tool_input: dict[str, Any]) -> ToolResult:
        started = time.monotonic()
        tool_name = "scienceworld_action"
        self.tool_call_count += 1
        mode = tool_input.get("mode", "step")
        action = tool_input.get("action", "")
        try:
            if not isinstance(mode, str) or mode not in {"step", "look", "inventory", "help", "valid"}:
                raise ValueError(f"Unknown ScienceWorld mode: {mode!r}")
            if not isinstance(action, str):
                raise ValueError("ScienceWorld action must be a string")
            if mode == "step" and not action.strip():
                raise ValueError("ScienceWorld step requires a non-empty action")
        except ValueError as exc:
            self._write_state()
            return ToolResult(tool_name=tool_name, success=False, output=str(exc), error=str(exc))

        if self._error:
            self._write_state()
            return ToolResult(
                tool_name=tool_name, success=False,
                output=f"Simulator error: {self._error}", error=self._error,
            )
        try:
            env = self._ensure_env()
            if mode == "step":
                if self.done:
                    public = {"observation": "Simulator is terminal.", "terminal": True}
                else:
                    self.action_attempts += 1
                    observation, reward, wrapper_done, info = env.step(action)
                    self._info = dict(info)
                    self._native_score = float(info["score"])
                    self._raw_jvm_score = float(env.server.getScore())
                    self.native_done = bool(env.server.getCompleted()) or self._native_score < 0
                    self.done = self.native_done or bool(wrapper_done) or self.action_attempts >= self.action_limit
                    if self.native_done:
                        self.stop_reason = "native_terminal"
                    elif self.done:
                        self.stop_reason = "action_limit"
                    self.history.append({
                        "action": action,
                        "observation": observation,
                        "reward": reward,
                        "score": self._native_score,
                        "raw_jvm_score": self._raw_jvm_score,
                        "native_done": self.native_done,
                        "terminal": self.done,
                        "moves": info.get("moves"),
                    })
                    public = {"observation": observation, "reward": reward, "terminal": self.done}
            elif mode == "look":
                public = {"observation": env.look()}
            elif mode == "inventory":
                public = {"observation": env.inventory()}
            elif mode == "help":
                public = {"templates": env.get_possible_actions()}
            else:
                actions = env.get_valid_action_object_combinations()
                if action:
                    actions = [entry for entry in actions if action.lower() in entry.lower()]
                returned = actions[:60]
                public = {
                    "actions": returned,
                    "matching_count": len(actions),
                    "returned_count": len(returned),
                    "truncated": len(returned) < len(actions),
                }
                if public["truncated"]:
                    public["hint"] = (
                        "Only the first 60 matching actions are shown. Query valid "
                        "again with a more specific action/object filter."
                    )
            public.update({
                "backend": "scienceworld-jvm",
                "native_score": self._native_score,
                "score": self._native_score,
                "raw_jvm_score": self._raw_jvm_score,
                "native_done": self.native_done,
                "terminal": self.done,
                "stop_reason": self.stop_reason,
            })
            self._write_state()
            return ToolResult(
                tool_name=tool_name,
                success=True,
                output=json.dumps(public, ensure_ascii=False),
                execution_time=time.monotonic() - started,
            )
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self.stop_reason = "simulator_error"
            self.done = True
            self._write_state()
            logger.exception("ScienceWorld action failed: mode=%s action=%s", mode, action)
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output=f"Simulator error: {self._error}",
                error=self._error,
                execution_time=time.monotonic() - started,
            )

    def get_native_score(self) -> float:
        """Official Python wrapper score, from -100 through 100."""
        return self._native_score

    def get_native_success(self) -> bool:
        return (
            self._initialized and not self._error
            and self.get_native_score() == 100.0 and self.native_done
        )

    def get_execution_summary(self) -> dict[str, Any]:
        options = self._options()
        return {
            "backend": "scienceworld-jvm",
            "item_id": self._task_context.get("item_id", ""),
            "run_id": self._task_context.get("run_id", ""),
            "task_name": self._info.get("taskName", options["task_name"]),
            "variation_id": self._info.get("variationIdx", options["variation_id"]),
            "simplification": self._info.get("simplificationStr", options["simplification"]),
            "initialized": self._initialized,
            "initial_observation": self._initial_observation,
            "native_score": self._native_score,
            "score": self._native_score,
            "raw_jvm_score": self._raw_jvm_score,
            "native_success": self.get_native_success(),
            "native_done": self.native_done,
            "terminal": self.done,
            "stop_reason": self.stop_reason,
            "action_attempts": self.action_attempts,
            "action_limit": self.action_limit,
            "tool_calls": self.tool_call_count,
            "error": self._error,
            "history": self.history,
            "history_length": len(self.history),
        }

    def _write_state(self) -> None:
        if self._state_path is None:
            return
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        pending = self._state_path.with_suffix(".tmp")
        pending.write_text(json.dumps(self.get_execution_summary(), ensure_ascii=False), encoding="utf-8")
        os.replace(pending, self._state_path)

    def _close_env(self) -> None:
        env, self._env = self._env, None
        if env is None:
            return
        gateway = getattr(env, "_gateway", None)
        process = getattr(gateway, "java_process", None)
        try:
            env.close()
        except Exception as exc:
            logger.warning("ScienceWorld close failed: %s", exc)
        finally:
            if process is not None and process.poll() is None:
                try:
                    process.wait(timeout=5)
                except Exception:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except Exception:
                        process.kill()
                        process.wait(timeout=5)
            temporary = getattr(env, "_obj_tree_tempdir", None)
            if temporary is not None:
                temporary.cleanup()

    async def reset_task_workspaces(self) -> None:
        if self._native_calls:
            await asyncio.gather(*tuple(self._native_calls), return_exceptions=True)
        async with self._native_lock:
            await asyncio.to_thread(self._close_env)
            self._initialized = False
            self._initial_observation = ""
            self._info = {}
            self._reset_state()
            self._write_state()
        await super().reset_task_workspaces()

    async def aclose(self) -> None:
        self._closing = True
        try:
            if self._native_calls:
                await asyncio.gather(*tuple(self._native_calls), return_exceptions=True)
            async with self._native_lock:
                try:
                    await asyncio.to_thread(self._close_env)
                except Exception as exc:
                    logger.warning("ScienceWorld resource cleanup failed: %s", exc)
        finally:
            try:
                await super().aclose()
            finally:
                if self._state_path is not None:
                    from .evaluation.native_verifier import unregister_state

                    unregister_state(self._task_context, self._state_path)
