"""Seed spec: file_read (native builtin). Metadata-only; engine-executed."""

__TOOL_META__ = {
    "name": "file_read",
    "description": "Read the contents of a file at the given path.",
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {"path": "str - Absolute file path to read"},
    "dependencies": [],
    "tags": ["base", "builtin"],
}
