"""Code execution sandbox with subprocess isolation.

Provides safe execution of Python code with:
- Subprocess isolation (no shared memory with host)
- Configurable timeout with forced kill
- stdout/stderr capture and truncation
- Execution time measurement
- GPU detection with CUDA_VISIBLE_DEVICES assignment and CPU fallback
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ouroboros.core.config import get_settings
from ouroboros.core import host_isolation

logger = logging.getLogger(__name__)

# Deployment/environment constants (NOT runtime-tunable, NOT in config/dashboard).
# These are fixed properties of WHERE the framework runs, not WHAT it does:
#   - which python interpreter executes sandboxed code,
#   - where agent-generated intermediate files (frames/audio/scratch) are cached,
#   - the nvidia-smi GPU-probe subprocess timeout.
# Override the cache root via the OURO_SANDBOX_CACHE_DIR env var if a deployment
# needs a different location; the others are hard-coded by design.
_SANDBOX_PYTHON_PATH = "python"
_SANDBOX_CACHE_DIR = os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache")
_GPU_DETECT_TIMEOUT_S = 5
_PROCESS_GROUP_TERMINATE_GRACE_S = 1.0


async def _terminate_process_group(process: asyncio.subprocess.Process) -> None:
    """Stop a timed-out sandbox command and every child it left running."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    await asyncio.sleep(_PROCESS_GROUP_TERMINATE_GRACE_S)

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await process.wait()


@dataclass
class ExecutionResult:
    """Result of a sandboxed code execution."""

    success: bool
    stdout: str
    stderr: str
    exit_code: int
    execution_time: float  # seconds
    timed_out: bool = False


def _detect_gpus() -> list[int]:
    """Detect available CUDA GPUs. Returns list of device indices.

    Always returns a list, never raises: a probe failure must not stop the run.
    But it must not be INVISIBLE either. An empty result makes every execution
    set ``CUDA_VISIBLE_DEVICES=""`` (see ``execute``), so a probe that fails for
    a fixable reason — a permission error, a driver fault, a timeout, an
    nvidia-smi output format we no longer parse — silently downgrades a whole
    batch to CPU, and the only evidence is the wall clock afterwards.

    Only ``FileNotFoundError`` is silent, because "nvidia-smi is not installed"
    is the ordinary state of a CPU-only box and not a fault. Everything else logs
    what went wrong, and a non-zero exit code carries nvidia-smi's own stderr,
    which is where the actionable reason lives.
    """
    import subprocess as _sp
    cmd = ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"]
    try:
        result = _sp.run(
            cmd, capture_output=True, text=True, timeout=_GPU_DETECT_TIMEOUT_S,
        )
    except FileNotFoundError:
        # No nvidia-smi: a CPU-only host. Expected, not a failure.
        return []
    except _sp.TimeoutExpired:
        # Distinct from "no GPU": the driver answered too slowly (or hung), so
        # cards may well be present and are about to be left unused.
        logger.warning(
            "GPU detection TIMED OUT after %ss (%s). Treating this host as "
            "CPU-only; GPUs may be present but will not be used.",
            _GPU_DETECT_TIMEOUT_S, " ".join(cmd),
        )
        return []
    except OSError as e:
        logger.warning(
            "GPU detection could not run nvidia-smi (%s: %s). Treating this host "
            "as CPU-only.", type(e).__name__, e,
        )
        return []

    if result.returncode != 0:
        logger.warning(
            "GPU detection FAILED: nvidia-smi exited %s. stderr=%r. Treating "
            "this host as CPU-only; if it has GPUs they will sit idle.",
            result.returncode, (result.stderr or "").strip()[:500],
        )
        return []

    out = (result.stdout or "").strip()
    if not out:
        logger.warning(
            "GPU detection got EMPTY output from nvidia-smi (exit 0). Treating "
            "this host as CPU-only."
        )
        return []

    lines = [ln.strip() for ln in out.split("\n") if ln.strip()]
    gpus = [int(ln) for ln in lines if ln.isdigit()]
    unparsed = [ln for ln in lines if not ln.isdigit()]
    if unparsed:
        # An output format change is exactly the failure that used to vanish:
        # nvidia-smi succeeds, nothing parses, and the host looks CPU-only.
        logger.warning(
            "GPU detection could not parse %d of %d nvidia-smi output line(s): "
            "%r. Detected %d GPU(s); any unparsed device will not be used.",
            len(unparsed), len(lines), unparsed[:8], len(gpus),
        )
    return gpus


class GPUAllocator:
    """Simple round-robin GPU allocator for parallel sandbox executions."""

    def __init__(self, gpu_ids: list[int]):
        self._gpu_ids = gpu_ids
        self._counter = 0
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return len(self._gpu_ids) > 0

    async def allocate(self) -> Optional[int]:
        """Get next GPU id (round-robin). Returns None if no GPUs."""
        if not self._gpu_ids:
            return None
        async with self._lock:
            gpu_id = self._gpu_ids[self._counter % len(self._gpu_ids)]
            self._counter += 1
            return gpu_id


class Sandbox:
    """Isolated Python code execution environment.

    Executes code in a subprocess with timeout protection and output truncation.
    Each execution runs in a fresh temporary file to avoid state leakage.
    Automatically detects GPUs and assigns CUDA_VISIBLE_DEVICES per execution.
    Falls back to CPU if no GPU is available.

    Usage:
        sandbox = Sandbox()
        result = await sandbox.execute("print('hello world')")
        assert result.success
        assert result.stdout.strip() == "hello world"
    """

    # Class-level GPU allocator (shared across all Sandbox instances)
    _gpu_allocator: Optional[GPUAllocator] = None
    _gpu_detected: bool = False

    @classmethod
    def _ensure_gpu_detection(cls) -> None:
        """Detect GPUs once at class level."""
        if not cls._gpu_detected:
            gpu_ids = _detect_gpus()
            cls._gpu_allocator = GPUAllocator(gpu_ids)
            cls._gpu_detected = True
            if gpu_ids:
                logger.info(f"Sandbox: detected {len(gpu_ids)} GPU(s): {gpu_ids}")
            else:
                logger.info("Sandbox: no GPU detected, will use CPU fallback")

    def __init__(
        self,
        timeout: Optional[int] = None,
        max_output_length: Optional[int] = None,
        python_path: Optional[str] = None,
        work_dir: Optional[str] = None,
    ):
        settings = get_settings()
        self._timeout = timeout or settings.worker.sandbox.timeout
        self._max_output_length = max_output_length or settings.worker.sandbox.max_output_length
        self._python_path = python_path or _SANDBOX_PYTHON_PATH
        self._cache_root = Path(_SANDBOX_CACHE_DIR).expanduser()
        # Worker pins a task directory before execution; standalone sandboxes
        # also need private scratch and package directories.
        self._work_dir = (
            Path(work_dir).expanduser() if work_dir
            else self._cache_root / "standalone" / uuid.uuid4().hex
        )
        self._ensure_gpu_detection()

    @property
    def cache_root(self) -> Path:
        """Root directory under which all intermediate files are confined."""
        return self._cache_root

    @property
    def work_dir(self) -> Path:
        """Current working directory for executed code (cwd + tmp root)."""
        return self._work_dir

    @property
    def pkg_dir(self) -> Path:
        """Isolated dir where agent-installed pip packages land.

        Any `pip install` the agent runs is redirected here via PIP_TARGET
        instead of mutating the base env. Prepended to the SANDBOX subprocess
        PYTHONPATH (never the framework main process path), so core deps can't be
        shadowed or downgraded. Cleared by --reset along with the cache root.
        """
        return self._work_dir / "_pkgs"

    def _apply_pip_isolation(self, env: dict[str, str]) -> None:
        """Mutate a subprocess env so pip installs are confined to pkg_dir and
        importable from there. A directory failure must abort the operation
        before pip can fall back to modifying the framework environment.
        """
        try:
            pkg = self.pkg_dir
            pkg.mkdir(parents=True, exist_ok=True)
            env["PIP_TARGET"] = str(pkg)
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = str(pkg) + (os.pathsep + existing if existing else "")
        except OSError as e:
            raise RuntimeError(f"Sandbox: could not set up pip isolation dir: {e}") from e

    def set_work_dir(self, work_dir: str | Path) -> Path:
        """Set the working directory for subsequent executions.

        Executed code runs with this as cwd, and TMPDIR/TEMP/TMP point to a
        `.tmp` subdir under it. This confines every relative path and every
        `tempfile.*` call made by agent code to a known, isolated location.
        """
        self._work_dir = Path(work_dir).expanduser()
        return self._work_dir

    async def execute(
        self,
        code: str,
        timeout: Optional[int] = None,
        extra_env: Optional[dict[str, str]] = None,
    ) -> ExecutionResult:
        """Execute Python code in an isolated subprocess.

        Args:
            code: Python source code to execute.
            timeout: Override default timeout (seconds).
            extra_env: Additional environment variables for the subprocess.

        Returns:
            ExecutionResult with stdout, stderr, exit_code, and timing info.
        """
        effective_timeout = timeout or self._timeout

        # Ensure the isolated work_dir and its private tmp subdir exist.
        # All relative paths and tempfile.* calls in executed code resolve here.
        work_dir = self._work_dir
        tmp_dir = work_dir / ".tmp"
        try:
            tmp_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.warning(f"Sandbox: could not create work_dir {work_dir}: {e}; falling back to default tmp")
            work_dir = None
            tmp_dir = None

        # Write code to a temporary file inside the work_dir's tmp (so even the
        # script artifact stays inside the cache root rather than system /tmp).
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, prefix="ouro_sandbox_",
            dir=str(tmp_dir) if tmp_dir else None,
        ) as f:
            f.write(code)
            script_path = f.name

        try:
            start_time = time.monotonic()

            # Build subprocess environment
            env = os.environ.copy()
            if tmp_dir is not None:
                # Redirect tempfile/NamedTemporaryFile/mkdtemp inside executed
                # code into the per-task cache, instead of the host's TMPDIR.
                env["TMPDIR"] = str(tmp_dir)
                env["TEMP"] = str(tmp_dir)
                env["TMP"] = str(tmp_dir)
            # Confine any `pip install` the agent code runs to an isolated pkg
            # dir (PIP_TARGET) importable only from this subprocess.
            self._apply_pip_isolation(env)
            isolation = host_isolation.policy()
            env = isolation.env(env)
            if extra_env:
                env.update(extra_env)
            try:
                argv = isolation.wrap(
                    [self._python_path, script_path],
                    extra_allow=[str(work_dir)] if work_dir else [],
                    cwd=str(work_dir) if work_dir else "",
                )
            except RuntimeError as exc:
                return ExecutionResult(
                    success=False, stdout="", stderr=str(exc), exit_code=1,
                    execution_time=0.0, timed_out=False,
                )

            # GPU allocation: assign a GPU via CUDA_VISIBLE_DEVICES
            # If no GPU available, set to empty string (forces CPU)
            if self._gpu_allocator and self._gpu_allocator.available:
                gpu_id = await self._gpu_allocator.allocate()
                if gpu_id is not None:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            else:
                # No GPU: force CPU mode for torch/whisper etc.
                env.setdefault("CUDA_VISIBLE_DEVICES", "")

            # Child processes may inherit stdout/stderr. Waiting for pipe EOF can
            # then time out after the Python process itself has already exited.
            with (
                tempfile.TemporaryFile(dir=str(tmp_dir) if tmp_dir else None) as stdout_file,
                tempfile.TemporaryFile(dir=str(tmp_dir) if tmp_dir else None) as stderr_file,
            ):
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    env=env,
                    cwd=str(work_dir) if work_dir else None,
                    start_new_session=True,
                )

                timed_out = False
                deadline = start_time + effective_timeout
                while process.returncode is None and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                if process.returncode is None:
                    timed_out = True
                    await _terminate_process_group(process)

                stdout_file.seek(0)
                stderr_file.seek(0)
                stdout_bytes = stdout_file.read()
                stderr_bytes = (
                    f"Execution timed out after {effective_timeout}s".encode()
                    if timed_out else stderr_file.read()
                )

            execution_time = time.monotonic() - start_time

            # Decode and truncate output
            stdout = self._truncate(stdout_bytes.decode("utf-8", errors="replace"))
            stderr = self._truncate(stderr_bytes.decode("utf-8", errors="replace"))

            exit_code = process.returncode or 0

            return ExecutionResult(
                success=(exit_code == 0 and not timed_out),
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                execution_time=execution_time,
                timed_out=timed_out,
            )

        finally:
            # Clean up temp file
            try:
                Path(script_path).unlink()
            except OSError:
                pass

    def _truncate(self, text: str) -> str:
        """Truncate output to max_output_length."""
        if len(text) > self._max_output_length:
            return text[: self._max_output_length] + "\n... [truncated]"
        return text

    async def execute_with_test(
        self,
        code: str,
        test_code: str,
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        """Execute code followed by test assertions.

        Useful for tool synthesis verification: run the tool code,
        then run test cases against it.

        Args:
            code: The main code (e.g. tool implementation).
            test_code: Test code that imports/uses the main code.
            timeout: Override default timeout.

        Returns:
            ExecutionResult from running the combined code.
        """
        combined = f"{code}\n\n# --- Test Cases ---\n{test_code}"
        return await self.execute(combined, timeout=timeout)
