"""Isolated process runner for agent-authored synthesized tools.

Each :class:`SynthToolRunner` owns one task-scoped supervisor process.  Every
tool call is executed in a fresh process group so a timeout or cancellation can
reliably terminate that call and its descendants without disturbing sibling
calls.  Parent/supervisor and supervisor/worker communication uses
length-prefixed JSON over private socket pairs; stdout is never a protocol
channel.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.util
import inspect
import json
import os
import signal
import socket
import struct
import sys
import uuid
import weakref
from pathlib import Path
from typing import Any

_HEADER = struct.Struct("!I")
_MAX_MESSAGE = 64 * 1024 * 1024
_CAPTURE_LIMIT = 1_000_000
_RUNNER_SCRIPT = str(Path(__file__).resolve())

# Privilege-escalation binaries a synthesized tool must never reach. Agent-authored
# code runs as the framework's own user; if that user has passwordless sudo, a tool
# doing `sudo useradd` mutates the HOST, not the task sandbox. System-state changes
# belong to a patch's sandboxed shell tool, which runs inside a user namespace.
_FORBIDDEN_BINARIES = ("sudo", "su", "doas", "pkexec", "sudoedit")
_GLOBAL_LIMITERS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)


def _shim_dir() -> Path:
    """Create (once) a PATH-prefix dir whose sudo/su/... always fail.

    A PATH prefix alone is bypassable via an absolute path, so this is one layer of
    several, not the whole defence. It is the cheapest one and needs no kernel
    feature, so it holds even where user namespaces are unavailable.
    """
    import stat
    import tempfile

    shim = Path(tempfile.gettempdir()) / "sea" / "no_priv_shims"
    shim.mkdir(parents=True, exist_ok=True)
    for name in _FORBIDDEN_BINARIES:
        target = shim / name
        if target.exists():
            continue
        target.write_text(
            "#!/bin/sh\n"
            f'echo "{name}: not permitted in a synthesized tool. System-state changes'
            ' must go through this dataset\'s sandboxed shell tool." >&2\n'
            "exit 126\n"
        )
        target.chmod(target.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return shim


def _worker_env(strip_env: list[str] | None = None) -> dict[str, str]:
    """Environment for a synthesized-tool worker: PATH shimmed, sudo askpass killed.

    ``strip_env`` holds glob patterns of variable names (secrets) to drop.
    """
    import fnmatch

    env = {
        key: value for key, value in os.environ.items()
        if not any(fnmatch.fnmatchcase(key.upper(), p.upper()) for p in strip_env or ())
    }
    try:
        shim = str(_shim_dir())
    except OSError:
        return env
    env["PATH"] = shim + os.pathsep + env.get("PATH", "")
    # Belt and braces: if a tool calls sudo by absolute path, deny non-interactively
    # instead of hanging on a prompt.
    env["SUDO_ASKPASS"] = "/bin/false"
    return env


@contextlib.asynccontextmanager
async def _no_async_lock():
    yield


async def _recv_exact(sock: socket.socket, size: int) -> bytes:
    loop = asyncio.get_running_loop()
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = await loop.sock_recv(sock, remaining)
        if not chunk:
            raise EOFError("IPC peer closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


async def _recv_json(sock: socket.socket) -> dict[str, Any]:
    size = _HEADER.unpack(await _recv_exact(sock, _HEADER.size))[0]
    if size > _MAX_MESSAGE:
        raise ValueError(f"IPC message too large: {size}")
    value = json.loads((await _recv_exact(sock, size)).decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("IPC message must be a JSON object")
    return value


async def _send_json(sock: socket.socket, value: dict[str, Any], lock: asyncio.Lock) -> None:
    payload = json.dumps(value, ensure_ascii=False).encode("utf-8")
    if len(payload) > _MAX_MESSAGE:
        raise ValueError(f"IPC message too large: {len(payload)}")
    async with lock:
        await asyncio.get_running_loop().sock_sendall(sock, _HEADER.pack(len(payload)) + payload)


def _error_result(message: str) -> dict[str, Any]:
    return {"output": message, "success": False, "error": ""}


def _extract_self_reported_errors(result: Any) -> list[str]:
    """Read explicit failure fields without interpreting ordinary business values."""
    signals: list[str] = []
    get_field = result.get if isinstance(result, dict) else lambda key: getattr(result, key, None)
    for field in ("error", "errors"):
        errors = get_field(field)
        if not errors:
            continue
        if isinstance(errors, (list, tuple)):
            signals.extend(str(error) for error in errors if error)
        else:
            signals.append(str(errors))
    for flag in ("success", "ok"):
        if get_field(flag) is False:
            signals.append(f"{flag}=False")
    status = get_field("status")
    if isinstance(status, str) and status.strip().lower() == "error":
        signals.append("status=error")
    return signals


def _trim_capture(path: Path) -> None:
    try:
        if path.stat().st_size > _CAPTURE_LIMIT:
            with path.open("rb") as source:
                data = source.read(_CAPTURE_LIMIT)
            path.write_bytes(data + b"\n[output truncated]\n")
    except OSError:
        pass


def _worker_result(request: dict[str, Any]) -> dict[str, Any]:
    name = str(request["tool_name"])
    code_path = Path(str(request["code_path"]))
    tool_input = request.get("tool_input") or {}
    task_context = request.get("task_context") or {}
    if not code_path.is_file():
        return _error_result(f"Error: tool code not found at {code_path}")
    try:
        spec = importlib.util.spec_from_file_location(f"_ouro_synth_{uuid.uuid4().hex}", code_path)
        if spec is None or spec.loader is None:
            return _error_result(f"Error: could not load tool '{name}'")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        operation = request.get("operation")
        if operation in ("cleanup", "reset"):
            hook_name = "cleanup_workspace" if operation == "cleanup" else "reset_workspace"
            hook = getattr(module, hook_name, None)
            if hook is not None:
                hook(task_context)
            return {"output": "", "success": True, "error": ""}
        run = getattr(module, "run", None)
        if run is None:
            return _error_result("Error: tool has no run() function")
        extra: dict[str, Any] = {}
        try:
            if "task_context" in inspect.signature(run).parameters:
                extra["task_context"] = task_context
        except (TypeError, ValueError):
            pass
        if hasattr(module, "Input"):
            result = run(module.Input(**tool_input), **extra)
        else:
            result = run(**tool_input, **extra)
        errors = _extract_self_reported_errors(result)
        return {
            "output": str(result),
            "success": not errors,
            "error": "; ".join(errors)[:1000] if errors else "",
        }
    except BaseException as exc:  # worker must flatten all tool failures
        return _error_result(f"Error executing tool '{name}': {exc}")


async def _worker_main(fd: int) -> None:
    sock = socket.socket(fileno=fd)
    sock.setblocking(False)
    send_lock = asyncio.Lock()
    request = await _recv_json(sock)
    work_dir = Path(str(request["work_dir"]))
    tmp_dir = work_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(work_dir)
    for key in ("TMPDIR", "TEMP", "TMP"):
        os.environ[key] = str(tmp_dir)
    request_id = str(request["request_id"])
    stdout_path = tmp_dir / f"synth-{request_id}.stdout.log"
    stderr_path = tmp_dir / f"synth-{request_id}.stderr.log"
    with (
        stdout_path.open("w", encoding="utf-8", errors="replace") as stdout_file,
        stderr_path.open("w", encoding="utf-8", errors="replace") as stderr_file,
        contextlib.redirect_stdout(stdout_file),
        contextlib.redirect_stderr(stderr_file),
    ):
        result = _worker_result(request)
    _trim_capture(stdout_path)
    _trim_capture(stderr_path)
    await _send_json(
        sock,
        {"type": "result", "request_id": request_id, "result": result},
        send_lock,
    )
    sock.close()


async def _terminate_process_group(proc: asyncio.subprocess.Process, grace: float) -> None:
    if proc.returncode is not None:
        await proc.wait()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(proc.wait(), timeout=max(0.0, grace))
        return
    except asyncio.TimeoutError:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    await proc.wait()


class _Supervisor:
    def __init__(self, sock: socket.socket, per_task_limit: int, grace: float):
        self.sock = sock
        self.send_lock = asyncio.Lock()
        self.limit = asyncio.Semaphore(max(1, per_task_limit))
        self.grace = grace
        self.workers: dict[str, asyncio.subprocess.Process] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.resource_locks: dict[str, asyncio.Lock] = {}
        self.closing = False

    async def run(self) -> None:
        try:
            while not self.closing:
                message = await _recv_json(self.sock)
                kind = message.get("type")
                request_id = str(message.get("request_id", ""))
                if kind == "call":
                    task = asyncio.create_task(self._serve_call(message))
                    self.tasks[request_id] = task
                    task.add_done_callback(lambda _, rid=request_id: self.tasks.pop(rid, None))
                elif kind == "cancel":
                    await self._cancel(request_id)
                    await _send_json(
                        self.sock,
                        {
                            "type": "result",
                            "request_id": request_id,
                            "result": _error_result("Synthesized tool call cancelled"),
                        },
                        self.send_lock,
                    )
                elif kind == "close":
                    self.closing = True
        except (EOFError, ConnectionError, OSError):
            self.closing = True
        finally:
            await asyncio.gather(
                *(self._cancel(rid) for rid in list(self.tasks)),
                return_exceptions=True,
            )
            self.sock.close()

    async def _cancel(self, request_id: str) -> None:
        proc = self.workers.get(request_id)
        if proc is not None:
            await _terminate_process_group(proc, self.grace)
        task = self.tasks.get(request_id)
        if task is not None and task is not asyncio.current_task():
            task.cancel()

    async def _serve_call(self, request: dict[str, Any]) -> None:
        request_id = str(request["request_id"])
        resource_key = request.get("resource_key")
        resource_lock = (
            self.resource_locks.setdefault(str(resource_key), asyncio.Lock())
            if resource_key
            else _no_async_lock()
        )
        try:
            async with self.limit:
                async with resource_lock:
                    result = await self._launch_worker(request)
            await _send_json(
                self.sock,
                {"type": "result", "request_id": request_id, "result": result},
                self.send_lock,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            await _send_json(
                self.sock,
                {"type": "result", "request_id": request_id, "result": _error_result(str(exc))},
                self.send_lock,
            )

    async def _launch_worker(self, request: dict[str, Any]) -> dict[str, Any]:
        request_id = str(request["request_id"])
        parent_sock, child_sock = socket.socketpair()
        parent_sock.setblocking(False)
        child_sock.set_inheritable(True)
        prefix = [str(part) for part in request.get("isolation_prefix") or []]
        proc = await asyncio.create_subprocess_exec(
            *prefix,
            sys.executable,
            _RUNNER_SCRIPT,
            "--worker-fd",
            str(child_sock.fileno()),
            pass_fds=(child_sock.fileno(),),
            start_new_session=True,
            env=_worker_env(request.get("strip_env")),
        )
        child_sock.close()
        self.workers[request_id] = proc
        lock = asyncio.Lock()
        try:
            await _send_json(parent_sock, request, lock)
            response = await _recv_json(parent_sock)
            await proc.wait()
            return response.get("result") or _error_result("Synthesized worker returned no result")
        finally:
            parent_sock.close()
            self.workers.pop(request_id, None)
            if proc.returncode is None:
                await _terminate_process_group(proc, self.grace)


async def _supervisor_main(fd: int, per_task_limit: int, grace: float) -> None:
    sock = socket.socket(fileno=fd)
    sock.setblocking(False)
    await _Supervisor(sock, per_task_limit, grace).run()


class SynthToolRunner:
    """Async parent-side client for one task-scoped synthesized-tool supervisor."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        timeout: float,
        global_limit: int,
        per_task_limit: int,
        terminate_grace: float,
    ):
        self.work_dir = Path(work_dir)
        self.timeout = timeout
        self.global_limit = max(1, global_limit)
        self.per_task_limit = max(1, per_task_limit)
        self.terminate_grace = max(0.0, terminate_grace)
        self._sock: socket.socket | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()
        self._start_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._closed = False

    @property
    def supervisor_pid(self) -> int | None:
        """Supervisor PID for diagnostics/tests; None before lazy startup."""
        return self._proc.pid if self._proc is not None else None

    async def run(
        self,
        *,
        tool_name: str,
        code_path: str,
        tool_input: dict[str, Any],
        task_context: dict[str, Any],
        resource_key: str | None = None,
        operation: str = "call",
        isolate: bool = False,
    ) -> dict[str, Any]:
        """Run one call. ``isolate`` hides host directories from the worker
        (see ouroboros.core.host_isolation); used for agent-authored tools."""
        if self._closed:
            return _error_result("Error: synthesized tool runner is closed")
        limiter = self._global_limiter()
        async with limiter:
            await self._ensure_started()
            request_id = uuid.uuid4().hex
            loop = asyncio.get_running_loop()
            future: asyncio.Future[dict[str, Any]] = loop.create_future()
            self._pending[request_id] = future
            prefix: list[str] = []
            strip_env: list[str] = []
            if isolate:
                from ouroboros.core import host_isolation

                policy = host_isolation.policy()
                try:
                    prefix = policy.wrap(
                        [], extra_allow=[str(self.work_dir), code_path, _RUNNER_SCRIPT],
                    )
                except RuntimeError as exc:
                    return _error_result(f"Error: {exc}")
                strip_env = list(policy.strip_env) if policy.enabled else []
            request = {
                "type": "call",
                "isolation_prefix": prefix,
                "strip_env": strip_env,
                "request_id": request_id,
                "tool_name": tool_name,
                "code_path": code_path,
                "tool_input": tool_input,
                "task_context": task_context,
                "work_dir": str(self.work_dir),
                "resource_key": resource_key,
                "operation": operation,
            }
            try:
                assert self._sock is not None
                try:
                    await _send_json(self._sock, request, self._send_lock)
                except (TypeError, ValueError) as exc:
                    return _error_result(
                        f"Error: synthesized tool request is not JSON serializable: {exc}"
                    )
                return await asyncio.wait_for(asyncio.shield(future), timeout=self.timeout)
            except asyncio.TimeoutError:
                await self._send_cancel(request_id)
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(
                        asyncio.shield(future), timeout=self.terminate_grace + 2
                    )
                return _error_result(
                    f"Error: tool '{tool_name}' did not finish within {self.timeout:g}s "
                    "and was killed (timeout). Simplify or split the work into "
                    "smaller/faster steps and try again."
                )
            except asyncio.CancelledError:
                await self._send_cancel(request_id)
                with contextlib.suppress(asyncio.TimeoutError, asyncio.CancelledError):
                    await asyncio.wait_for(
                        asyncio.shield(future), timeout=self.terminate_grace + 2
                    )
                raise
            finally:
                pending = self._pending.pop(request_id, None)
                if pending is not None and not pending.done():
                    pending.cancel()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        sock, proc = self._sock, self._proc
        if sock is not None:
            with contextlib.suppress(Exception):
                await _send_json(sock, {"type": "close"}, self._send_lock)
        if proc is not None and proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=self.terminate_grace + 1)
            except asyncio.TimeoutError:
                await _terminate_process_group(proc, self.terminate_grace)
        if self._reader is not None:
            self._reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._reader
        if sock is not None:
            sock.close()
        self._fail_pending("Synthesized tool runner closed")
        self._sock = None
        self._proc = None

    def _global_limiter(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        limiter = _GLOBAL_LIMITERS.get(loop)
        if limiter is None:
            limiter = asyncio.Semaphore(self.global_limit)
            _GLOBAL_LIMITERS[loop] = limiter
        return limiter

    async def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        async with self._start_lock:
            if self._proc is not None and self._proc.returncode is None:
                return
            self._fail_pending("Synthesized tool supervisor exited")
            parent_sock, child_sock = socket.socketpair()
            parent_sock.setblocking(False)
            child_sock.set_inheritable(True)
            self.work_dir.mkdir(parents=True, exist_ok=True)
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                _RUNNER_SCRIPT,
                "--supervisor-fd",
                str(child_sock.fileno()),
                "--per-task-limit",
                str(self.per_task_limit),
                "--terminate-grace",
                str(self.terminate_grace),
                pass_fds=(child_sock.fileno(),),
                start_new_session=True,
            )
            child_sock.close()
            self._sock = parent_sock
            self._proc = proc
            self._reader = asyncio.create_task(self._read_responses(parent_sock, proc))

    async def _read_responses(
        self, sock: socket.socket, proc: asyncio.subprocess.Process
    ) -> None:
        reason = "Synthesized tool supervisor exited"
        try:
            while True:
                message = await _recv_json(sock)
                request_id = str(message.get("request_id", ""))
                future = self._pending.get(request_id)
                if future is not None and not future.done():
                    future.set_result(message.get("result") or _error_result(reason))
        except (EOFError, ConnectionError, OSError, ValueError) as exc:
            reason = f"{reason}: {exc}"
        finally:
            await proc.wait()
            self._fail_pending(reason)

    async def _send_cancel(self, request_id: str) -> None:
        if self._sock is not None:
            with contextlib.suppress(Exception):
                await _send_json(
                    self._sock,
                    {"type": "cancel", "request_id": request_id},
                    self._send_lock,
                )

    def _fail_pending(self, message: str) -> None:
        for future in list(self._pending.values()):
            if not future.done():
                future.set_result(_error_result(message))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--supervisor-fd", type=int)
    parser.add_argument("--worker-fd", type=int)
    parser.add_argument("--per-task-limit", type=int, default=4)
    parser.add_argument("--terminate-grace", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.worker_fd is not None:
        asyncio.run(_worker_main(args.worker_fd))
    elif args.supervisor_fd is not None:
        asyncio.run(
            _supervisor_main(args.supervisor_fd, args.per_task_limit, args.terminate_grace)
        )
    else:
        raise SystemExit("one IPC fd argument is required")


if __name__ == "__main__":
    main()
