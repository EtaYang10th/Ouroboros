"""Seed spec: file_write (native builtin). Metadata-only; engine-executed."""

__TOOL_META__ = {
    "name": "file_write",
    "description": (
        "Write content to a file inside your working directory. Creates parent "
        "directories if needed. Writes are confined to your working area; to "
        "change files inside a task environment, use that environment's own "
        "shell tool instead."
    ),
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {
        "path": (
            "str - Path to write. Prefer a RELATIVE path (resolved against your "
            "working directory). An absolute path is only accepted if it is "
            "inside your working area or /tmp."
        ),
        "content": "str - Content to write",
    },
    "dependencies": [],
    "tags": ["base", "builtin"],
}
