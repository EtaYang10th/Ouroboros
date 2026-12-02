from __future__ import annotations

import sys
import json
import base64
import re
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from patch.skills_patch.executor import (
    SkillsExecutor, _delivery_python, _delivery_read_script, _unsupported_report_claims,
)
from ouroboros.core.schemas import LLMResponse, ToolResult
from ouroboros.runtime.worker import Executor


def _executor(monkeypatch, tmp_path, *, present=(), paths=None):
    """Call the patch hook without constructing a real sandbox or LLM."""
    executor = SkillsExecutor.__new__(SkillsExecutor)
    paths = paths or ["/root/answer.json", "/root/report.txt"]
    rootfs = tmp_path / "rootfs"
    rootfs.mkdir()
    for path in present:
        target = rootfs / str(path).lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("ok", encoding="utf-8")

    class _TaskEnv:
        pass

    monkeypatch.setattr(
        "patch.skills_patch.executor.run_task_bash._load_taskenv",
        lambda: _TaskEnv(),
    )
    monkeypatch.setattr(
        "patch.skills_patch.executor.run_task_bash.workspace_dir",
        lambda _te, _item, _ctx: tmp_path,
    )
    monkeypatch.setattr(
        "patch.skills_patch.executor.run_task_bash.required_paths",
        lambda _ctx: list(paths),
    )
    executor._task_context = {
        "item_id": "demo",
        "task_dir": str(tmp_path / "task"),
        "delivery_contract": {
            "sandbox_tools": ["run_task_bash"],
            "required_paths": list(paths),
        },
    }
    return executor


def test_terminal_prompt_names_the_files_and_requires_verification(monkeypatch, tmp_path):
    executor = _executor(monkeypatch, tmp_path)
    prompt = executor.terminal_instruction()
    assert "/root/answer.json" in prompt
    assert "run_task_bash" in prompt
    assert "exists and is readable" in prompt
    assert executor.final_answer_retries() == 1


def test_delivery_python_uses_the_task_python3_binary():
    assert _delivery_python([], "pass").startswith("python3 - ")


def test_missing_required_paths_produce_structured_repair_request(monkeypatch, tmp_path):
    executor = _executor(monkeypatch, tmp_path, present=["/root/answer.json"])
    message = executor.reject_final_answer("I computed the answer")
    assert "SKILLSBENCH_DELIVERY_RETRY" in message
    assert "missing_required_paths: [/root/report.txt]" in message
    assert "run_task_bash" in message


def test_complete_required_paths_are_accepted(monkeypatch, tmp_path):
    executor = _executor(
        monkeypatch,
        tmp_path,
        present=["/root/answer.json", "/root/report.txt"],
    )
    assert executor.reject_final_answer("done") == ""


def test_unbuilt_environment_gets_one_repair_turn(monkeypatch, tmp_path):
    executor = _executor(monkeypatch, tmp_path)
    (tmp_path / "rootfs").rmdir()
    message = executor.reject_final_answer("done")
    assert "No task environment is available yet" in message


def _shell(script: str) -> LLMResponse:
    return LLMResponse(content="", tool_calls=[{
        "id": "shell",
        "function": {"name": "run_task_bash", "arguments": {"script": script}},
    }])


def _loop(monkeypatch, tmp_path, responses, *, present=(), max_steps=2, paths=None):
    executor = _executor(monkeypatch, tmp_path, present=present, paths=paths)
    context = executor._task_context
    llm = MagicMock()
    llm.chat = AsyncMock(side_effect=responses)
    registry = MagicMock()
    registry.get_openai_tools_schema = MagicMock(return_value=[{
        "type": "function",
        "function": {"name": "run_task_bash"},
    }])
    Executor.__init__(executor, registry=registry, llm_client=llm)
    executor._task_context = context
    executor._max_steps = max_steps

    async def run_tool(_name, args, search_memory=None):
        if args.get("script") == "write":
            for path in executor._task_context["delivery_contract"]["required_paths"]:
                target = tmp_path / "rootfs" / path.lstrip("/")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("real computed output", encoding="utf-8")
        return ToolResult(output="exit code: 0\nobserved task data", success=True)

    executor.execute_tool = AsyncMock(side_effect=run_tool)
    return executor, llm, registry


@pytest.mark.asyncio
async def test_exhausted_terminal_turn_can_write_binary_files_with_reserved_steps(monkeypatch, tmp_path):
    executor, llm, registry = _loop(monkeypatch, tmp_path, [
        _shell("inspect"), _shell("inspect"), LLMResponse(content="computed but not saved"),
        _shell("write"), LLMResponse(content="saved and checked"),
    ], paths=["/root/answer.png", "/root/report.pdf"])
    callback = MagicMock()
    steps, raw_io = await executor.execute(
        "Original instruction: report the measured result and the chosen controller.",
        context="original task", is_terminal=True, extra_steps=4,
        on_step=callback,
    )
    assert raw_io["turns"][-1]["forced_final"] is True
    repair = raw_io["delivery_repair"]
    assert repair["reserved_steps"] == 4
    assert repair["remaining_missing_paths"] == []
    assert "empty files" in repair["raw_io"]["start_input"]["user"]
    assert "original task" in repair["raw_io"]["start_input"]["user"]
    repair_input = repair["raw_io"]["start_input"]["user"]
    assert "Original instruction: report the measured result and the chosen controller." in repair_input
    assert "only 4 reserved execution turns" in repair_input
    assert "ONE combined run_task_bash call" in repair_input
    assert "next call must write" in repair_input
    assert "Check existence, readability" in repair_input
    assert "Do not start new parameter tuning" in repair_input
    assert registry.get_openai_tools_schema.call_args.kwargs["names"] == ["run_task_bash"]
    assert any(s.tool_input == {"script": "write"} for s in steps)
    assert callback.call_count == len(steps)
    assert executor._max_steps == 2
    assert llm.chat.await_count == 5


@pytest.mark.asyncio
async def test_complete_outputs_do_not_start_extra_loop(monkeypatch, tmp_path):
    executor, llm, _ = _loop(
        monkeypatch, tmp_path, [LLMResponse(content="done")],
        present=["/root/answer.json", "/root/report.txt"],
    )
    _, raw_io = await executor.execute("solve", is_terminal=True, extra_steps=4)
    assert "delivery_repair" not in raw_io
    assert llm.chat.await_count == 1


@pytest.mark.asyncio
async def test_unbuilt_environment_does_not_start_extra_loop(monkeypatch, tmp_path):
    executor, llm, _ = _loop(monkeypatch, tmp_path, [
        LLMResponse(content="done"), LLMResponse(content="done"),
    ])
    (tmp_path / "rootfs").rmdir()
    _, raw_io = await executor.execute("solve", is_terminal=True, extra_steps=4)
    assert "delivery_repair" not in raw_io
    assert llm.chat.await_count == 2


@pytest.mark.asyncio
async def test_failed_build_with_partial_rootfs_does_not_start_extra_loop(monkeypatch, tmp_path):
    executor, llm, _ = _loop(monkeypatch, tmp_path, [
        LLMResponse(content="done"), LLMResponse(content="done"),
    ])
    (tmp_path / "state.json").write_text(json.dumps({"status": "failed"}))
    _, raw_io = await executor.execute("solve", is_terminal=True, extra_steps=4)
    assert "delivery_repair" not in raw_io
    assert llm.chat.await_count == 2


@pytest.mark.asyncio
async def test_failed_delivery_repair_is_bounded(monkeypatch, tmp_path):
    executor, llm, _ = _loop(monkeypatch, tmp_path, [
        _shell("inspect"), LLMResponse(content="budget exhausted"),
        *[_shell("inspect") for _ in range(4)], LLMResponse(content="still missing"),
    ], max_steps=1, paths=["/root/answer.png", "/root/report.pdf"])
    _, raw_io = await executor.execute("solve", is_terminal=True, extra_steps=4)
    assert len(raw_io["delivery_repair"]["raw_io"]["turns"]) == 5
    assert raw_io["delivery_repair"]["remaining_missing_paths"] == [
        "/root/answer.png", "/root/report.pdf",
    ]
    assert executor.execute_tool.await_count == 5
    assert llm.chat.await_count == 7
    assert executor._max_steps == 1


def _text_loop(monkeypatch, tmp_path, returned):
    executor, llm, _ = _loop(
        monkeypatch, tmp_path, [LLMResponse(content="Measured result: 1.25")],
        paths=["/root/tuning.yaml", "/root/report.md"],
        present=["/root/tuning.yaml"], max_steps=0,
    )
    (tmp_path / "rootfs/root/tuning.yaml").write_text("measured: 1.25\n")
    llm.constrained_tool_call = AsyncMock(return_value=returned)
    llm.logged_call_count = MagicMock(return_value=0)
    llm.recent_calls = MagicMock(return_value=[{"phase": "executor.delivery_writer", "prompt_tokens": 10}])

    async def real_python_shell(name, args, search_memory=None):
        assert name == "run_task_bash"
        script = args["script"]
        encoded = re.search(r"base64.b64decode\('([^']+)'\)", script).group(1)
        payload = json.loads(base64.b64decode(encoded))
        for index, entry in enumerate(payload):
            if isinstance(entry, str):
                payload[index] = str(tmp_path / "rootfs" / entry.lstrip("/"))
            else:
                entry["path"] = str(tmp_path / "rootfs" / entry["path"].lstrip("/"))
        mapped = base64.b64encode(json.dumps(payload).encode()).decode()
        result = subprocess.run(
            ["bash", "-c", script.replace(encoded, mapped)], capture_output=True,
            text=True, timeout=10,
        )
        return ToolResult(
            output=f"exit code: {result.returncode}\n{result.stdout}{result.stderr}",
            success=result.returncode == 0,
        )

    executor.execute_tool = AsyncMock(side_effect=real_python_shell)
    return executor, llm


@pytest.mark.asyncio
async def test_text_writer_uses_real_evidence_then_writes_quoted_content(monkeypatch, tmp_path):
    content = "# Report\nMeasured: 1.25\nQuotes: ' \" $()\nOURO_DELIVERY_PY\n"
    executor, llm = _text_loop(monkeypatch, tmp_path, {
        "files": [{"path": "/root/report.md", "content": content}],
    })
    callback = MagicMock()
    steps, raw_io = await executor.execute(
        "Write the measured result to /root/report.md", context="actual handoff",
        on_step=callback, is_terminal=True, extra_steps=4,
    )
    repair = raw_io["delivery_repair"]
    assert repair["mode"] == "text_writer"
    assert repair["status"] == "written"
    assert repair["remaining_missing_paths"] == []
    assert "\nFILE " in repair["shell_calls"][0]["result"]["output"]
    assert "\\nFILE " not in repair["shell_calls"][0]["result"]["output"]
    assert (tmp_path / "rootfs/root/report.md").read_text() == content
    writer = llm.constrained_tool_call.await_args
    assert "measured: 1.25" in writer.args[0][1]["content"]
    assert "Write the measured result" in writer.args[0][1]["content"]
    enum = writer.args[1]["function"]["parameters"]["properties"]["files"]["items"]["properties"]["path"]["enum"]
    assert enum == ["/root/report.md"]
    assert writer.kwargs["max_empty_retries"] == 0
    assert llm.constrained_tool_call.await_count == 1
    assert executor.execute_tool.await_count == 2
    assert callback.call_count == len(steps)
    assert repair["model_calls"][0]["prompt_tokens"] == 10
    assert any(s.tool_name == "run_task_bash" and "os.replace" in s.tool_input["script"] for s in steps)


@pytest.mark.parametrize("returned", [
    None, {"files": []}, {"files": [{"path": "/root/report.md", "content": "  "}]},
    {"files": [{"path": "/root/outside.txt", "content": "wrong target"}]},
])
@pytest.mark.asyncio
async def test_invalid_text_contents_do_not_write_or_retry(monkeypatch, tmp_path, returned):
    executor, llm = _text_loop(monkeypatch, tmp_path, returned)
    _, raw_io = await executor.execute("write report", is_terminal=True, extra_steps=4)
    assert raw_io["delivery_repair"]["status"] == "invalid_contents"
    assert not (tmp_path / "rootfs/root/report.md").exists()
    assert not (tmp_path / "rootfs/root/outside.txt").exists()
    assert executor.execute_tool.await_count == 1
    assert llm.constrained_tool_call.await_count == 1


@pytest.mark.asyncio
async def test_csv_profile_scans_past_empty_rows_and_separates_targets_from_measurements(monkeypatch, tmp_path):
    executor, llm = _text_loop(monkeypatch, tmp_path, {
        "files": [{"path": "/root/report.md", "content": "Measured distance error: 7.826; target not verified."}],
    })
    paths = ["/root/tuning.yaml", "/root/simulation.csv", "/root/report.md"]
    executor._task_context["delivery_contract"]["required_paths"] = paths
    monkeypatch.setattr("patch.skills_patch.executor.run_task_bash.required_paths", lambda _ctx: paths)
    (tmp_path / "rootfs/root/simulation.csv").write_text(
        "time,mode,distance_error,distance\n"
        "0,cruise,NaN,NaN\n1,cruise,,\n2,follow,8.0,18.4\n"
        "3,follow,7.826,18.0109\n4,follow,inf,18.5\n"
    )
    query = "Original task: compute the measured performance; target error <0.5 m and write /root/report.md."
    _, raw_io = await executor.execute(query, context="Old model claim: all targets passed.", is_terminal=True, extra_steps=4)
    repair = raw_io["delivery_repair"]
    output = repair["shell_calls"][0]["result"]["output"]
    profile = json.loads(next(line.removeprefix("CSV_PROFILE ") for line in output.splitlines() if line.startswith("CSV_PROFILE ")))
    assert profile["row_count"] == 5 and profile["truncated"] is False
    stats = profile["numeric_fields"]["distance_error"]
    assert stats == {"finite_count": 2, "min": 7.826, "max": 8.0, "last": 7.826, "mean": 7.913}
    assert profile["numeric_fields"]["distance"]["min"] == 18.0109
    inputs = repair["raw_io"]["start_input"]
    assert query in inputs["user"]
    assert "actual TOOL_OUTPUT" in inputs["user"]
    assert "MODEL_TEXT statements (unverified)" in inputs["user"]
    assert "Old model claim: all targets passed." in inputs["user"]
    assert "thresholds are requirements, not measured results" in inputs["system"]
    assert "any metric not actually computed as not verified" in inputs["system"]


def test_csv_profile_scan_and_output_are_bounded(tmp_path):
    source = tmp_path / "large.csv"
    source.write_text("time,value\n" + "\n".join(["3,4.0"] * 400_000))
    result = subprocess.run(["bash", "-c", _delivery_read_script([str(source)])], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0
    assert len(result.stdout) <= 3000
    profile = json.loads(next(line.removeprefix("CSV_PROFILE ") for line in result.stdout.splitlines() if line.startswith("CSV_PROFILE ")))
    assert profile["truncated"] is True
    assert profile["row_count"] < 400_000


def _csv_report_loop(monkeypatch, tmp_path, responses):
    executor, llm = _text_loop(monkeypatch, tmp_path, None)
    paths = ["/root/data.csv", "/root/report.md"]
    executor._task_context["delivery_contract"]["required_paths"] = paths
    monkeypatch.setattr("patch.skills_patch.executor.run_task_bash.required_paths", lambda _ctx: paths)
    (tmp_path / "rootfs/root/data.csv").write_text("time,value\n0,1.4\n1,1.42\n")
    llm.constrained_tool_call = AsyncMock(side_effect=responses)
    return executor, llm


@pytest.mark.asyncio
async def test_csv_report_is_revised_once_before_writing_unsupported_claim(monkeypatch, tmp_path):
    bad = {"files": [{"path": "/root/report.md", "content": "Steady-state mean: 1.42. Passed."}]}
    good = {"files": [{"path": "/root/report.md", "content": "Whole-file mean: 1.41. Steady-state: not verified."}]}
    executor, llm = _csv_report_loop(monkeypatch, tmp_path, [bad, good])
    callback = MagicMock()
    steps, raw_io = await executor.execute("Write report from measurements", is_terminal=True, extra_steps=4, on_step=callback)
    repair = raw_io["delivery_repair"]
    assert repair["status"] == "written"
    assert len(repair["writer_attempts"]) == 2
    assert repair["writer_attempts"][0]["unsupported_claims"]
    assert "Revise once" in repair["writer_attempts"][1]["messages"][-1]["content"]
    assert (tmp_path / "rootfs/root/report.md").read_text() == good["files"][0]["content"]
    assert llm.constrained_tool_call.await_count == 2
    assert executor.execute_tool.await_count == 2
    assert callback.call_count == len(steps)


@pytest.mark.parametrize("reserved", [3, 4])
@pytest.mark.asyncio
async def test_bad_csv_report_is_not_written_or_retried_past_budget(monkeypatch, tmp_path, reserved):
    bad = {"files": [{"path": "/root/report.md", "content": "All targets met. Passed."}]}
    executor, llm = _csv_report_loop(monkeypatch, tmp_path, [bad, bad])
    _, raw_io = await executor.execute("Write report", is_terminal=True, extra_steps=reserved)
    assert raw_io["delivery_repair"]["status"] == "unsupported_claims"
    assert not (tmp_path / "rootfs/root/report.md").exists()
    assert llm.constrained_tool_call.await_count == (2 if reserved == 4 else 1)
    assert executor.execute_tool.await_count == 1


def test_qualified_steady_mean_and_negated_targets_are_allowed():
    files = [{"path": "/root/report.md", "content": (
        "Steady-state not verified (whole-file mean 1.42).\n"
        "This average is not a steady-state measurement.\n"
        "Not all targets met.\n"
    )}]
    assert _unsupported_report_claims(files) == []
