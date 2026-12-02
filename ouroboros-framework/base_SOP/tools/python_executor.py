"""Seed spec: python_executor (native builtin).

Metadata-only. Execution is engine-native (sandbox subprocess pinned to the
per-task work_dir), so there is no run() here — the engine dispatches it in
runtime/worker.py::Executor.execute_tool.
"""

__TOOL_META__ = {
    "name": "python_executor",
    "description": (
        "Execute Python code in a sandboxed environment. Use for computation, "
        "data processing, file manipulation, or installing packages via subprocess."
    ),
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {"code": "str - Python code to execute"},
    "dependencies": [],
    "tags": ["base", "builtin"],
}
