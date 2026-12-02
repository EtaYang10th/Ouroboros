"""SkillsBench image reads use the shell tool's existing task environment."""

from __future__ import annotations

import ast
import base64
import json
import logging
import os
import re
import stat
from collections import deque
from copy import copy
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

from ouroboros.core.schemas import AgentStep, ContentSource, StepType, ToolResult
from ouroboros.runtime.worker import Executor

from .base_SOP.tools import run_task_bash

logger = logging.getLogger(__name__)

_TEXT_DELIVERY_SUFFIXES = {".md", ".txt", ".json", ".csv", ".yaml", ".yml"}


def _delivery_python(payload: Any, body: str) -> str:
    encoded = base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")
    return (
        "python3 - <<'OURO_DELIVERY_PY'\n"
        "import base64, json\nfrom pathlib import Path\n"
        f"payload = json.loads(base64.b64decode('{encoded}'))\n"
        + body + "\nOURO_DELIVERY_PY"
    )


def _delivery_read_script(paths: list[str]) -> str:
    priority = {".yaml": 0, ".yml": 0, ".csv": 1, ".json": 1, ".py": 2}
    paths = sorted(paths, key=lambda p: priority.get(PurePosixPath(p).suffix.lower(), 3))
    return _delivery_python(paths, """import csv, io, math
remaining = 3000
scan_remaining = 2 * 1024 * 1024
for name in payload:
    path = Path(name)
    if 'oracle' in path.parts or 'verifier' in path.parts:
        continue
    if not path.is_file() or path.suffix.lower() not in {'.md', '.txt', '.json', '.csv', '.yaml', '.yml', '.py'}:
        continue
    try:
        header = '\\nFILE ' + name + '\\n'
        if path.suffix.lower() == '.csv':
            with path.open('rb') as handle:
                data = handle.read(scan_remaining)
            scan_remaining -= len(data)
            truncated = path.stat().st_size > len(data)
            if truncated and b'\\n' in data:
                data = data.rsplit(b'\\n', 1)[0]
            reader = csv.DictReader(io.StringIO(data.decode('utf-8', errors='replace')))
            numeric, rows = {}, 0
            for row in reader:
                rows += 1
                for field, raw in row.items():
                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(value):
                        continue
                    entry = numeric.setdefault(field, {'finite_count': 0, 'min': value,
                        'max': value, 'sum': 0.0, 'last': value})
                    entry['finite_count'] += 1
                    entry['min'], entry['max'] = min(entry['min'], value), max(entry['max'], value)
                    entry['sum'] += value
                    entry['last'] = value
            profile = {'row_count': rows, 'truncated': truncated, 'numeric_fields': {}}
            for field, entry in numeric.items():
                candidate = {'finite_count': entry['finite_count']}
                for key in ('min', 'max', 'last'):
                    candidate[key] = round(entry[key], 8)
                candidate['mean'] = round(entry['sum'] / entry['finite_count'], 8)
                profile['numeric_fields'][field] = candidate
                if len(header) + len(json.dumps(profile, separators=(',', ':'))) > remaining - 80:
                    del profile['numeric_fields'][field]
                    break
            profile['numeric_fields_omitted'] = len(numeric) - len(profile['numeric_fields'])
            text = 'CSV_PROFILE ' + json.dumps(profile, separators=(',', ':'))
        else:
            limit = min(600 if path.suffix.lower() == '.py' else 900, remaining)
            with path.open(encoding='utf-8', errors='replace') as handle:
                text = handle.read(limit)
        piece = (header + text)[:max(0, remaining - 1)]
        print(piece)
        remaining -= len(piece) + 1
        if remaining <= 0:
            break
    except OSError as exc:
        print('READ ERROR ' + name + ': ' + str(exc))
""")


def _delivery_write_script(files: list[dict[str, str]]) -> str:
    return _delivery_python(files, """import os, tempfile
for entry in payload:
    path = Path(entry['path'])
    if path.exists():
        print(json.dumps({'path': str(path), 'already_present': True}))
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.ouro-delivery-', delete=False) as handle:
        handle.write(entry['content'])
        temporary = handle.name
    os.replace(temporary, path)
    readback = path.read_text(encoding='utf-8')
    if readback != entry['content'] or not readback.strip():
        raise RuntimeError('Output readback failed: ' + str(path))
    print(json.dumps({'path': str(path), 'written': True, 'bytes': path.stat().st_size,
                      'readback_matches': True}))
""")


def _unsupported_report_claims(files: list[dict[str, str]]) -> list[str]:
    findings = []
    all_met = re.compile(
        r"\b(?:all|every)\s+(?:targets?|objectives?|goals?|requirements?)\s+"
        r"(?:(?:are|were|have\s+been)\s+)?(?:met|satisfied|achieved)\b|全达标|全部目标达标",
        re.IGNORECASE,
    )
    for entry in files:
        if PurePosixPath(entry["path"]).suffix.lower() != ".md":
            continue
        for line in entry["content"].splitlines():
            reason = ""
            if re.search(r"\bpassed\b", line, re.IGNORECASE):
                reason = "Passed is unsupported by a raw CSV profile; use not verified"
            else:
                match = all_met.search(line)
                negated = match and re.search(r"(?:\bnot\s+|未|不)\s*$", line[:match.start()], re.IGNORECASE)
                if match and not negated:
                    reason = "a raw CSV profile does not verify that all targets were met"
                elif (re.search(r"\bsteady[\s-]*state\b|稳态", line, re.IGNORECASE)
                      and re.search(r"\b(?:mean|average)\b|平均", line, re.IGNORECASE)
                      and not re.search(r"not\s+verified|unverified|not\s+(?:a\s+|the\s+)?steady[\s-]*state|未验证|非稳态", line, re.IGNORECASE)):
                    reason = "whole-file mean/average is not a verified steady-state metric"
            if reason:
                findings.append(f"{entry['path']}: {reason}: {line[:180]}")
    return findings


def _container_path(rootfs: Path, path: str, cwd: str = "/") -> Path:
    """Resolve links with chroot semantics without consulting the host root."""
    requested = PurePosixPath(path)
    pending = deque((requested if requested.is_absolute() else PurePosixPath(cwd) / requested).parts)
    resolved: list[str] = []
    links = 0
    while pending:
        part = pending.popleft()
        if part in ("/", "//", ".", ""):
            continue
        if part == "..":
            if not resolved:
                raise ValueError("image path traverses outside the task rootfs")
            resolved.pop()
            continue
        candidate = rootfs.joinpath(*resolved, part)
        mode = candidate.lstat().st_mode
        if stat.S_ISLNK(mode):
            links += 1
            if links > 40:
                raise ValueError("too many symlinks in image path")
            target = PurePosixPath(os.readlink(candidate))
            if target.is_absolute():
                resolved.clear()
            pending.extendleft(reversed(target.parts))
        else:
            resolved.append(part)
    return rootfs.joinpath(*resolved)


def _read_record(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"invalid workspace record: {path}")
    return value


class SkillsExecutor(Executor):
    """Translate view_images paths into this task's persisted submission."""

    def terminal_instruction(self) -> str:
        """Tell the terminal step how SkillsBench actually grades the task.

        SkillsBench grades the files left in ``run_task_bash``'s environment. A
        final prose answer is only a report; it cannot replace a missing file.
        This is patch-local because the required paths and the sandbox tool are
        properties of this benchmark, not of the Ouroboros core.
        """
        paths = [
            str(path) for path in run_task_bash.required_paths(self._task_context)
            if str(path).strip()
        ]
        listed = ", ".join(paths) if paths else "the output paths named by the task"
        return (
            "== SkillsBench final delivery ==\n"
            "The grader reads the files left in the task environment, not this "
            "message. Before answering, use run_task_bash to write every required "
            f"file at its exact absolute path ({listed}), then use run_task_bash "
            "again to check that each file exists and is readable. If a file is "
            "missing, keep working on the file and verification instead of only "
            "describing the result."
        )

    def final_answer_retries(self) -> int:
        """Allow one bounded repair turn when the terminal answer is premature."""
        return 1

    def _missing_delivery_paths(self) -> Optional[list[str]]:
        """Return missing outputs, or None when there is no task environment."""
        context = self._task_context or {}
        item_id = str(context.get("item_id") or "").strip()
        if not item_id or not context.get("task_dir"):
            return None
        paths = run_task_bash.required_paths(context)
        if not paths:
            return []
        try:
            te = run_task_bash._load_taskenv()
            workspace = run_task_bash.workspace_dir(te, item_id, context)
            rootfs = workspace / "rootfs"
            if not rootfs.is_dir():
                return None
            state = _read_record(workspace / "state.json")
            if (
                state.get("status") not in (None, "ready")
                or state.get("item_id") not in (None, "", item_id)
                or state.get("run_id") not in (None, "", context.get("run_id", ""))
            ):
                return None
            from ouroboros.core import delivery

            return delivery.missing_paths(rootfs, paths)
        except Exception as exc:  # pragma: no cover - task-boundary fallback
            logger.debug("SkillsBench terminal delivery check failed: %s", exc)
            return None

    def reject_final_answer(self, answer: str) -> str:
        """Bounce a terminal answer when required files are absent in the sandbox.

        The check is against the same rootfs that ``run_task_bash`` and the
        offline verifier use. It intentionally does not inspect the host or the
        verifier/oracle directories. If the environment was never created, the
        normal delivery report handles that harness failure; this hook asks for
        one tool turn so a transient omission can still be repaired.
        """
        del answer  # The file state, rather than prose, is the grading contract.
        context = self._task_context or {}
        item_id = str(context.get("item_id") or "").strip()
        task_dir = str(context.get("task_dir") or "").strip()
        paths = run_task_bash.required_paths(context)
        if not item_id or not task_dir or not paths:
            return ""

        missing = self._missing_delivery_paths()
        if missing is None:
            return (
                "SKILLSBENCH_DELIVERY_RETRY\n"
                "No task environment is available yet. Call run_task_bash "
                "once, then create and verify the required output files there."
            )
        if not missing:
            return ""
        rendered = ", ".join(missing)
        return (
            "SKILLSBENCH_DELIVERY_RETRY\n"
            f"missing_required_paths: [{rendered}]\n"
            "The files above are absent in the task environment. Use "
            "run_task_bash now to write them at those exact absolute paths, then "
            "run a final existence/readability check. Do not answer with prose "
            "until the files are present."
        )

    async def _write_text_delivery(
        self, query: str, context: str, missing: list[str], reserved: int,
        steps: list[AgentStep], raw_io: dict[str, Any], on_step,
    ) -> tuple[list[AgentStep], dict[str, Any]]:
        """Ask for file contents once, then mechanically write and read them back."""
        repair: dict[str, Any] = {
            "mode": "text_writer", "reserved_steps": reserved,
            "missing_required_paths": missing, "shell_calls": [],
        }
        raw_io["delivery_repair"] = repair

        def record(step: AgentStep) -> None:
            steps.append(step)
            if on_step is not None:
                try:
                    on_step(step)
                except Exception as exc:
                    logger.debug("Delivery on_step callback failed: %s", exc)

        async def shell(script: str) -> ToolResult:
            result = await self.execute_tool("run_task_bash", {"script": script})
            repair["shell_calls"].append({"script": script, "result": result.model_dump(mode="json")})
            record(AgentStep(
                step_type=StepType.ACTION, tool_name="run_task_bash",
                tool_input={"script": script}, tool_result=result,
                content="run_task_bash(" + json.dumps({"script": script}) + ")",
            ))
            record(AgentStep(
                step_type=StepType.OBSERVATION, content=result.output,
                content_source=ContentSource.TOOL_OUTPUT,
            ))
            return result

        existing = [p for p in run_task_bash.required_paths(self._task_context) if p not in missing]
        summary = await shell(_delivery_read_script(existing))
        if not summary.success or not (summary.output or "").lstrip().startswith("exit code: 0"):
            repair.update(status="read_failed", remaining_missing_paths=self._missing_delivery_paths())
            return steps, raw_io
        schema = {
            "type": "function", "function": {
                "name": "submit_delivery_files",
                "description": "Return substantive contents for the missing task output files.",
                "parameters": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"files": {
                        "type": "array", "maxItems": len(missing),
                        "items": {
                            "type": "object", "additionalProperties": False,
                            "properties": {
                                "path": {"type": "string", "enum": missing},
                                "content": {"type": "string", "minLength": 1},
                            }, "required": ["path", "content"],
                        },
                    }}, "required": ["files"],
                },
            },
        }
        messages = [
            {"role": "system", "content": (
                "Finish the existing task's TEXT output files. Return file contents "
                "through submit_delivery_files; the framework will write and check "
                "them. You cannot run shell commands or do new parameter tuning. "
                "Follow the original instructions and the observed file contents. "
                "The current TOOL_OUTPUT file contents and CSV_PROFILE are the "
                "highest-priority evidence for measured numbers. Earlier MODEL_TEXT, "
                "final answers, and handoffs are unverified narrative; do not use "
                "their numbers when the actual file evidence differs. Task targets "
                "and thresholds are requirements, not measured results. Do not "
                "claim Passed or that all targets were met unless the corresponding "
                "measurement and comparison were actually computed. Generic CSV "
                "min/max/mean/last do not verify other task-specific metrics; label "
                "any metric not actually computed as not verified. Do not invent "
                "results or write empty/placeholder answers. Respect the requested "
                "format and include every missing path. If the available evidence "
                "cannot support a substantive output, return files: []."
            )},
            {"role": "user", "content": (
                "Original task/subtask instructions:\n" + query
                + "\n\nCurrent file evidence — actual TOOL_OUTPUT (bounded excerpts/profiles):\n"
                + (summary.output or "")[:3500]
                + "\n\nEarlier task context and handoffs (narrative, not measured verification):\n" + context
                + "\n\nEarlier TOOL_OUTPUT observations:\n"
                + "\n".join(s.content for s in steps[-8:] if s.step_type == StepType.OBSERVATION and s.content_source == ContentSource.TOOL_OUTPUT)[-4000:]
                + "\n\nEarlier MODEL_TEXT statements (unverified):\n"
                + "\n".join(s.content for s in steps[-8:] if s.step_type == StepType.OBSERVATION and s.content_source == ContentSource.MODEL_TEXT)[-4000:]
                + "\n\nMissing output paths:\n" + json.dumps(missing)
            )},
        ]
        repair["raw_io"] = {"start_input": {"system": messages[0]["content"], "user": messages[1]["content"]}, "turns": []}
        try:
            offset = self._llm.logged_call_count()
        except Exception:
            offset = 0
        kwargs: dict[str, Any] = {
            "max_empty_retries": 0, "phase": "executor.delivery_writer", "max_tokens": 8192,
        }
        if self._thinking_extra_body:
            kwargs["extra_body"] = {"thinking": {"budget_tokens": 4096}}
        repair["writer_attempts"] = []
        for attempt in range(2 if reserved >= 4 else 1):
            try:
                returned = await self._llm.constrained_tool_call(messages, schema, **kwargs)
            except Exception as exc:
                repair.update(status="writer_failed", error=str(exc), remaining_missing_paths=self._missing_delivery_paths())
                return steps, raw_io
            repair["writer_returned"] = returned
            repair["writer_attempts"].append({"messages": list(messages), "returned": returned})
            repair["raw_io"]["turns"].append({
                "assistant_content": "", "tool_calls": [{"name": "submit_delivery_files", "arguments": returned}],
                "tool_results": [],
            })
            try:
                calls = self._llm.recent_calls(offset)
                repair["model_calls"] = calls if isinstance(calls, list) else []
            except Exception:
                repair["model_calls"] = []
            files = returned.get("files") if isinstance(returned, dict) else None
            valid = isinstance(files, list) and bool(files)
            seen: set[str] = set()
            for entry in files if isinstance(files, list) else []:
                if not isinstance(entry, dict):
                    valid = False
                    break
                path, content = entry.get("path"), entry.get("content")
                if (not isinstance(path, str) or path not in missing or path in seen or not isinstance(content, str)
                        or not content.strip() or len(content) > 1_000_000):
                    valid = False
                    break
                seen.add(path)
            if not valid or seen != set(missing):
                repair.update(status="invalid_contents", remaining_missing_paths=self._missing_delivery_paths())
                return steps, raw_io
            record(AgentStep(
                step_type=StepType.THOUGHT, content=json.dumps(returned, ensure_ascii=False),
                content_source=ContentSource.MODEL_TEXT,
            ))
            claims = _unsupported_report_claims(files) if "CSV_PROFILE " in (summary.output or "") else []
            repair["writer_attempts"][-1]["unsupported_claims"] = claims
            if not claims:
                break
            repair["unsupported_claims"] = claims
            if attempt == 1 or reserved < 4:
                repair.update(status="unsupported_claims", remaining_missing_paths=self._missing_delivery_paths())
                return steps, raw_io
            correction = (
                "The proposed report contains unsupported claims:\n" + "\n".join(claims)
                + "\nRevise once. Keep only numbers actually in the CSV_PROFILE "
                "min/max/mean/last or the observed file contents. Do not equate "
                "whole-file mean with steady-state results. Mark derived metrics, "
                "steady-state, rise time, and any uncomputed threshold comparison "
                "as not verified. Do not use Passed or claim all targets met. "
                "Return complete revised file contents for the same required paths."
            )
            messages = messages + [
                {"role": "assistant", "content": json.dumps(returned, ensure_ascii=False)},
                {"role": "user", "content": correction},
            ]
        written = await shell(_delivery_write_script(files))
        remaining = self._missing_delivery_paths()
        repair.update(
            status="written" if (written.success and (written.output or "").lstrip().startswith("exit code: 0") and remaining == []) else "write_failed",
            write_result=written.model_dump(mode="json"),
            remaining_missing_paths=remaining,
        )
        return steps, raw_io

    async def execute(
        self,
        query: str,
        context: str = "",
        available_tools: Optional[list[str]] = None,
        on_step: Optional[Callable[[Any], Any]] = None,
        search_memory: Optional[Callable[[str, list], Any]] = None,
        is_terminal: bool = False,
        extra_steps: int = 0,
    ) -> tuple[list[AgentStep], dict[str, Any]]:
        """Reserve part of the terminal budget for writing missing outputs.

        The core's exhausted-budget fallback has no tools. SkillsBench needs a
        shell to finish its file submission, so four of the existing terminal
        extra steps are held back and used only if the output is still absent.
        The normal tool-call loop, callbacks, and raw I/O capture are reused.
        """
        reserved = (
            min(4, max(0, extra_steps))
            if is_terminal and run_task_bash.required_paths(self._task_context)
            else 0
        )
        steps, raw_io = await super().execute(
            query=query,
            context=context,
            available_tools=available_tools,
            on_step=on_step,
            search_memory=search_memory,
            is_terminal=is_terminal,
            extra_steps=max(0, extra_steps - reserved),
        )
        missing = self._missing_delivery_paths() if reserved else None
        if not missing:
            return steps, raw_io

        if reserved >= 3 and all(PurePosixPath(p).suffix.lower() in _TEXT_DELIVERY_SUFFIXES for p in missing):
            return await self._write_text_delivery(
                query, context, missing, reserved, steps, raw_io, on_step,
            )

        recent = []
        for step in [s for s in steps if s.tool_name == "run_task_bash"][-4:]:
            recent.append({
                "script": (step.tool_input or {}).get("script", ""),
                "result": (getattr(step.tool_result, "output", "") or "")[-1000:],
            })
        repair_context = (
            "Original task/subtask instructions:\n" + query
            + "\n\nOriginal execution context:\n" + context
            + "\n\nThe same task environment and its files are still available. "
            "Recent shell calls from this subtask:\n"
            + json.dumps(recent, ensure_ascii=False, default=str)[-12000:]
        )
        repair_query = (
            "Finish this task's file delivery using the work already done. "
            f"missing_required_paths: {json.dumps(missing)}\n"
            f"You have only {reserved} reserved execution turns for delivery. "
            "Follow this order: (1) If necessary, read the essential inputs, "
            "existing results, or scripts in ONE combined run_task_bash call; "
            "do not spend separate turns listing and then reading each file. "
            "(2) Your next call must write the substantive required outputs. "
            "(3) Check existence, readability, and the output requirements stated "
            "in the original instructions. (4) Use any remaining call only to "
            "correct a delivery or formatting error found by that check. "
            "Use existing results, scripts, and intermediate files in the task "
            "environment to write substantive outputs at the exact requested "
            "paths, then check that each exists and is readable. Do not create "
            "empty files or invented placeholder answers. Do not start new "
            "parameter tuning or a new investigation. Use only run_task_bash "
            "to finish writing and checking."
        )
        # Keep the budget local to this invocation: terminal subtasks can run in
        # parallel on one Executor, so changing self._max_steps is unsafe. Tool
        # execution stays on the original instance and reuses its running worker.
        repair_executor = copy(self)
        repair_executor._max_steps = reserved
        repair_executor.execute_tool = self.execute_tool
        repair_steps, repair_io = await Executor.execute(
            repair_executor,
            query=repair_query,
            context=repair_context,
            available_tools=["run_task_bash"],
            on_step=on_step,
            search_memory=None,
            is_terminal=True,
            extra_steps=0,
        )
        steps.extend(repair_steps)
        raw_io["delivery_repair"] = {
            "reserved_steps": reserved,
            "missing_required_paths": missing,
            "remaining_missing_paths": self._missing_delivery_paths(),
            "raw_io": repair_io,
        }
        return steps, raw_io

    async def aclose(self) -> None:
        """Archive the final submission before stopping task-owned workers."""
        try:
            run_task_bash.archive_workspace(self._task_context)
        except Exception as exc:  # noqa: BLE001 — archival must not lose task results
            logger.warning(
                "Could not archive SkillsBench workspace for item=%s run=%s: %s",
                self._task_context.get("item_id"),
                self._task_context.get("run_id"),
                exc,
            )
        await super().aclose()

    def _image_workspace(self) -> tuple[Path, str]:
        context = self._task_context
        item_id = str(context.get("item_id") or "").strip()
        if not item_id:
            raise ValueError("view_images requires the current SkillsBench item_id")
        te = run_task_bash._load_taskenv()
        workspace = run_task_bash.workspace_dir(te, item_id, context)
        expected = workspace / "rootfs"
        run_id = str(context.get("run_id") or "")
        entry = _read_record(run_task_bash.manifest_path(te, run_id, item_id)) if run_id else {}
        if entry and (entry.get("item_id") != item_id or entry.get("run_id") != run_id):
            raise ValueError("workspace manifest belongs to a different task or run")
        rootfs = Path(str(entry.get("rootfs") or expected))
        if rootfs.absolute() != expected.absolute():
            raise ValueError("workspace manifest points outside this task's run workspace")
        scratch = self._work_dir.resolve(strict=True)
        rootfs = rootfs.resolve(strict=True)
        if rootfs != scratch / workspace.name / "rootfs" or not rootfs.is_dir():
            raise ValueError("task rootfs is outside its current run workspace")
        state = _read_record(workspace / "state.json")
        if state.get("run_id") not in (None, "", run_id):
            raise ValueError("task rootfs belongs to a different run")
        if state.get("item_id") not in (None, "", item_id):
            raise ValueError("task rootfs belongs to a different item")
        if state.get("status") not in (None, "ready"):
            raise ValueError(f"task workspace is not ready: {state.get('status')}")
        cwd = str(state.get("workdir") or entry.get("workdir") or "")
        if not cwd:
            try:
                cwd = _container_path(rootfs, f"/{te.WORKDIR_MARKER}").read_text().strip()
            except FileNotFoundError:
                cwd = te.dockerfile_workdir(context.get("task_dir") or "")
        if not PurePosixPath(cwd).is_absolute():
            raise ValueError("task workspace cwd must be an absolute container path")
        return rootfs, cwd

    def _image_path(self, path: str) -> Path:
        requested = Path(path)
        scratch = self._work_dir.absolute()
        if requested.is_absolute() and requested.is_relative_to(scratch):
            relative = requested.relative_to(scratch)
            workspace_name = "skills-sandbox"
            scope = run_task_bash.run_scope(self._task_context)
            current = f"{workspace_name}-{scope}" if scope else workspace_name
            if relative.parts and relative.parts[0].startswith(workspace_name):
                if relative.parts[0] != current:
                    raise ValueError("image belongs to another run's workspace")
                rootfs, _ = self._image_workspace()
                root_relative = requested.relative_to(scratch / current / "rootfs")
                return _container_path(rootfs, "/" + root_relative.as_posix())
            resolved = requested.resolve(strict=True)
            resolved_scratch = scratch.resolve(strict=True)
            if not resolved.is_relative_to(resolved_scratch):
                raise ValueError("host scratch image escapes the task working area")
            resolved_relative = resolved.relative_to(resolved_scratch)
            if resolved_relative.parts and resolved_relative.parts[0].startswith(workspace_name):
                if resolved_relative.parts[0] != current:
                    raise ValueError("image belongs to another run's workspace")
            return resolved
        rootfs, cwd = self._image_workspace()
        return _container_path(rootfs, path, cwd)

    async def execute_tool(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
        search_memory: Optional[Callable[[str, list], Any]] = None,
    ) -> ToolResult:
        if tool_name != "view_images":
            return await super().execute_tool(tool_name, tool_input, search_memory)
        paths = tool_input.get("paths", [])
        if isinstance(paths, str):
            try:
                value = ast.literal_eval(paths) if paths.strip()[:1] in ("[", "(") else paths
            except (ValueError, SyntaxError):
                value = paths
            paths = list(value) if isinstance(value, (list, tuple)) else [value]
        if not isinstance(paths, list) or not paths:
            return ToolResult(output="Error: 'paths' must be a non-empty list of image paths", success=False)
        accessible: list[str] = []
        errors: list[str] = []
        for path in paths:
            try:
                resolved = self._image_path(str(path))
                if not resolved.is_file():
                    raise ValueError("image path is not a regular file")
                accessible.append(str(resolved))
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append(f"{path}: {exc}")
        if not accessible:
            return ToolResult(
                output=f"Error: no accessible task images: {errors}. "
                "Use run_task_bash to create/check images in the current task environment.",
                success=False,
            )
        result = await super().execute_tool("view_images", {**tool_input, "paths": accessible}, search_memory)
        if errors:
            result.output += f" Skipped {len(errors)} missing or inaccessible task path(s): {errors}."
        return result
