"""Pytest configuration and shared fixtures."""

import pytest


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--run-qdrant",
        action="store_true",
        default=False,
        help="Run tests that require a Qdrant instance",
    )
    parser.addoption(
        "--run-sandbox",
        action="store_true",
        default=False,
        help="Run tests that build/enter a real userns+chroot sandbox (minutes on "
        "a cold rootfs cache)",
    )
    parser.addoption(
        "--run-llm",
        action="store_true",
        default=False,
        help="Run tests that require LLM API access",
    )
    parser.addoption(
        "--run-embedding",
        action="store_true",
        default=False,
        help="Run tests that load the local sentence-transformers model",
    )
    parser.addoption(
        "--run-appworld",
        action="store_true",
        default=False,
        help="Run tests that need a live AppWorld environment server pool "
        "(start it with patch/appworld_patch/serve_envs.py start)",
    )


SANDBOX_ENV_FLAG = "OURO_TESTS_RUN_SANDBOX"
#: Same reason as SANDBOX_ENV_FLAG: the AppWorld live-layer probe runs at module
#: import (it opens sockets to the server pool), which is before a marker can
#: skip it, so the probe reads this env var to short-circuit.
APPWORLD_ENV_FLAG = "OURO_TESTS_RUN_APPWORLD"


def pytest_configure(config):
    """Register custom markers."""
    # Published as an env var because the sandbox probes live at test-module
    # import time (they fork `unshare`, and one of them can pull a rootfs image).
    # pytest_configure runs before collection, so the probes can read this and
    # short-circuit instead of paying for a capability nobody asked to exercise.
    import os

    if config.getoption("--run-sandbox"):
        os.environ[SANDBOX_ENV_FLAG] = "1"
    else:
        os.environ.pop(SANDBOX_ENV_FLAG, None)

    if config.getoption("--run-appworld"):
        os.environ[APPWORLD_ENV_FLAG] = "1"
    else:
        os.environ.pop(APPWORLD_ENV_FLAG, None)

    config.addinivalue_line("markers", "qdrant: requires running Qdrant instance")
    config.addinivalue_line("markers", "llm: requires LLM API access")
    config.addinivalue_line(
        "markers",
        "sandbox: builds or enters a real userns+chroot rootfs (slow: image pull, "
        "apt/uv layers). Kept out of the default run so the suite stays a fast "
        "logic gate; enable with --run-sandbox before touching sandbox code.",
    )
    config.addinivalue_line(
        "markers",
        "embedding: loads the local sentence-transformers model (downloads ~80MB "
        "on a cold cache)",
    )
    config.addinivalue_line(
        "markers",
        "appworld: needs a live AppWorld environment server pool. Kept out of the "
        "default run because each world costs ~5s of app loading and the pool must "
        "be started separately; enable with --run-appworld.",
    )


def pytest_collection_modifyitems(config, items):
    """Skip tests based on markers and CLI options."""
    if not config.getoption("--run-qdrant"):
        skip_qdrant = pytest.mark.skip(reason="Need --run-qdrant option to run")
        for item in items:
            if "qdrant" in item.keywords:
                item.add_marker(skip_qdrant)

    if not config.getoption("--run-llm"):
        # By default, skip LLM tests unless explicitly enabled
        # But allow them to run if OURO_LLM_API_KEY is set
        import os
        if not os.environ.get("OURO_LLM_API_KEY"):
            skip_llm = pytest.mark.skip(
                reason="Need --run-llm option or OURO_LLM_API_KEY env var"
            )
            for item in items:
                if "llm" in item.keywords:
                    item.add_marker(skip_llm)

    if not config.getoption("--run-embedding"):
        skip_embedding = pytest.mark.skip(reason="Need --run-embedding option to run")
        for item in items:
            if "embedding" in item.keywords:
                item.add_marker(skip_embedding)

    if not config.getoption("--run-sandbox"):
        skip_sandbox = pytest.mark.skip(reason="Need --run-sandbox option to run")
        for item in items:
            if "sandbox" in item.keywords:
                item.add_marker(skip_sandbox)

    if not config.getoption("--run-appworld"):
        skip_appworld = pytest.mark.skip(reason="Need --run-appworld option to run")
        for item in items:
            if "appworld" in item.keywords:
                item.add_marker(skip_appworld)


@pytest.fixture(autouse=True)
async def _reap_executor_fixtures(request):
    """Close every Executor a test received as a fixture argument.

    An Executor forks a long-lived synthesized-tool supervisor on first use.
    Only `aclose()` reaps it; otherwise asyncio's waitpid thread blocks forever
    and pytest-asyncio HANGS closing the loop in teardown — an unbounded stall,
    not a slow test. Two files (e.g. lifelong_run_sql) each cost
    ~175s of wall clock this way before pytest-timeout was in play.

    The guard lives here rather than in each file because the `executor` fixture
    is copy-pasted across seven test modules; a per-file `aclose` only fixes the
    copies that remember it.
    """
    yield
    for value in list(getattr(request.node, "funcargs", {}).values()):
        aclose = getattr(value, "aclose", None)
        if aclose is None or not hasattr(value, "set_task_context"):
            continue
        try:
            await aclose()
        except Exception:  # teardown must not mask the test's own failure
            pass


@pytest.fixture(autouse=True)
def _unfreeze_assets():
    """Force asset-freeze switches OFF for the duration of each test.

    default.yaml ships with tools/skills frozen (a deliberate runtime choice to
    converge the asset pool). The existing unit tests assert the UNFROZEN evolve
    behavior (packing skills, forging tools, distilling memory), so we neutralize
    the freeze here and let tests that specifically exercise freezing opt back in
    by setting `manager._freeze` explicitly. Restores the original config after.
    """
    from ouroboros.core.config import FreezeAssetsConfig, get_settings

    settings = get_settings()
    original = settings.manager.evolution.freeze_assets
    settings.manager.evolution.freeze_assets = FreezeAssetsConfig(
        tools=False, skills=False, memory=False
    )
    try:
        yield
    finally:
        settings.manager.evolution.freeze_assets = original
