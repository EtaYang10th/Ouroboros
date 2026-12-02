"""Seed spec: pip_install (native builtin). Metadata-only; engine-executed."""

__TOOL_META__ = {
    "name": "pip_install",
    "description": (
        "Install a Python package using pip. Use when you need a library that "
        "isn't available."
    ),
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {"package": "str - Package name (e.g. 'requests', 'pandas')"},
    "dependencies": [],
    "tags": ["base", "builtin"],
}
