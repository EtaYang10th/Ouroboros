"""Seed spec: web_search (native builtin). Metadata-only; engine-executed.

Carries a ``preflight`` probe (see ouroboros.runtime.tool_hooks): this tool has
external dependencies, and an expired key or exhausted quota discovered on task 1
of 600 fills the memory pool with "tool unavailable" lessons. The probe lives HERE
because the backend ladder is this tool's own business -- the harness should not
have to know that Brave falls back to SerpAPI falls back to DuckDuckGo.
"""

__TOOL_META__ = {
    "name": "web_search",
    "description": (
        "Search the web for information. Returns top results with titles, "
        "snippets, and URLs."
    ),
    "source": "builtin",
    "provenance": "base",
    "native": True,
    "input_schema": {"query": "str - Search query"},
    "dependencies": [],
    "tags": ["base", "builtin"],
}

_PROBE_TIMEOUT = 10


def preflight() -> dict:
    """Whether ANY of this tool's search backends answers.

    Mirrors the engine's own ladder (BuiltinTools._exec_web_search): Brave, then
    SerpAPI, then a keyless DuckDuckGo scrape. Reporting ok=True as soon as one
    answers is the honest verdict -- the tool works -- while the detail names the
    ones that did not, so a degraded-but-usable state is visible without being an
    error.
    """
    import os

    import requests

    issues: list[str] = []

    brave_key = os.environ.get("BRAVE_SEARCH_KEY", "").strip()
    if brave_key:
        try:
            resp = requests.get(
                "https://api.search.brave.com/res/v1/web/search",
                params={"q": "test", "count": 1},
                headers={"X-Subscription-Token": brave_key, "Accept": "application/json"},
                timeout=_PROBE_TIMEOUT,
            )
            if resp.status_code == 200:
                return {"ok": True, "detail": "Brave"}
            issues.append(f"Brave HTTP {resp.status_code} (quota/key issue)")
        except Exception as e:  # noqa: BLE001
            issues.append(f"Brave unreachable: {e}")
    else:
        issues.append("BRAVE_SEARCH_KEY not set")

    serp_key = os.environ.get("SERP_API_KEY", "").strip()
    if serp_key:
        try:
            resp = requests.get(
                "https://serpapi.com/search",
                params={"q": "test", "api_key": serp_key, "num": 1},
                timeout=_PROBE_TIMEOUT,
            )
            if resp.status_code == 200:
                return {"ok": True, "detail": f"SerpAPI fallback ({'; '.join(issues)})"}
            issues.append(f"SerpAPI HTTP {resp.status_code}")
        except Exception as e:  # noqa: BLE001
            issues.append(f"SerpAPI unreachable: {e}")

    try:
        resp = requests.get(
            "https://duckduckgo.com/html/?q=test",
            headers={"User-Agent": "Ouroboros-Agent/1.0"},
            timeout=_PROBE_TIMEOUT,
        )
        if resp.status_code == 200:
            return {"ok": True, "detail": f"DuckDuckGo fallback ({'; '.join(issues)})"}
        issues.append(f"DuckDuckGo HTTP {resp.status_code}")
    except Exception as e:  # noqa: BLE001
        issues.append(f"DuckDuckGo unreachable: {e}")

    return {"ok": False, "detail": "; ".join(issues)}
