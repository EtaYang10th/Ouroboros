"""Seed spec: web_fetch (native builtin). Metadata-only; engine-executed."""

__TOOL_META__ = {
    "name": "web_fetch",
    "description": (
        "Fetch the content of a web page by URL. Returns the page text "
        "(truncated to 5000 chars)."
    ),
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {"url": "str - URL to fetch"},
    "dependencies": [],
    "tags": ["base", "builtin"],
}
