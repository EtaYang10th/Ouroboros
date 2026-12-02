"""Every PAST mock service must land on its SLOT's port, not a hardcoded default.

Two of the eighteen upstream ``server.py`` files read their own env var instead of
``PORT``: ``x`` reads ``X_PORT`` (default 3300) and ``slack`` reads ``SLACK_PORT``
(default 3100). Setting only ``PORT`` therefore pins every slot's ``x_mock`` to one
port, and under ``--parallel N`` the second slot that wants one dies with EADDRINUSE
while the lease pool still reports the slot healthy. That surfaced as six episodes
of the ``x_engagement`` family scoring ``no-service-lease`` rather than as any
visible service error, which is why this is pinned by a test.

The test reads the upstream sources so it fails if upstream normalizes those two
onto ``PORT`` (alias becomes dead weight) OR if another service adopts a private
port variable (alias table becomes incomplete).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

FRAMEWORK = Path(__file__).resolve().parents[3]
if str(FRAMEWORK) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK))


def _load_runner():
    """Load service_runner by path, the way the seed tool does."""
    path = FRAMEWORK / "patch" / "past_patch" / "service_runner.py"
    spec = importlib.util.spec_from_file_location("_past_service_runner", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_past_service_runner"] = module
    spec.loader.exec_module(module)
    return module


runner = _load_runner()

#: service_pool lives next to service_runner and is loaded BY PATH there (the patch
#: dir is not importable as a package from a synthesized tool's subprocess), so the
#: tests reach it through the runner's own memoized accessor rather than importing it.
service_pool = runner._pool()

#: ``port=int(os.environ.get("<VAR>", "<default>"))`` at the bottom of a server.py.
_PORT_VAR = re.compile(r'os\.environ\.get\(\s*"([A-Z_]*PORT)"')


def _repo_mock_services():
    repo = runner.repo_dir() / "mock_services"
    if not repo.is_dir():
        pytest.skip(f"PAST-Bench repo not present at {repo}")
    return repo


def _port_vars(server_py: Path) -> list[str]:
    """Port env vars named in a server.py, in source order."""
    return _PORT_VAR.findall(server_py.read_text(encoding="utf-8", errors="replace"))


def test_alias_table_covers_every_service_that_ignores_PORT():
    """The whole point: a service reading only its private var must have an alias."""
    repo = _repo_mock_services()
    missing = {}
    for d in sorted(repo.iterdir()):
        server = d / "server.py"
        if not server.is_file():
            continue
        names = _port_vars(server)
        if not names or "PORT" in names:
            continue  # honors PORT (possibly with a private fallback)
        # Reads ONLY a private var. Find the patch's service name for this dir.
        svc = next(
            (s for s, sub in runner.SERVICE_DIRS.items() if sub == d.name),
            d.name,
        )
        alias = runner._PORT_ENV_ALIASES.get(svc)
        if alias not in names:
            missing[svc] = names
    assert not missing, (
        "these services ignore PORT and have no matching alias in "
        f"_PORT_ENV_ALIASES, so every slot would share one port: {missing}"
    )


def test_known_offenders_are_still_offenders():
    """If upstream normalizes these onto PORT, the alias is dead weight and this
    test says so rather than leaving a misleading comment in place."""
    repo = _repo_mock_services()
    for svc, var in runner._PORT_ENV_ALIASES.items():
        sub = runner.SERVICE_DIRS.get(svc, svc)
        server = repo / sub / "server.py"
        if not server.is_file():
            pytest.skip(f"{sub}/server.py not present")
        names = _port_vars(server)
        assert var in names, (
            f"{sub}/server.py no longer reads {var} (reads {names}); "
            f"drop the {svc!r} entry from _PORT_ENV_ALIASES"
        )


def test_every_slot_gets_a_distinct_x_mock_port():
    """The pool's arithmetic must already separate the slots; the alias is what
    makes the process honor it."""
    ports = [service_pool.slot_ports(s)["x_mock"] for s in service_pool.all_slots()]
    assert len(set(ports)) == len(ports), f"slot x_mock ports collide: {ports}"
    assert 3300 not in ports, "a slot port equals the hardcoded upstream default"


def test_spawn_env_sets_both_PORT_and_the_alias(monkeypatch):
    """Behavioural check on the spawn path: capture the env service_runner builds.

    Guards the ordering bug this would otherwise have — setting the alias before
    ``env.update(env_extra)`` would let a fixture's env clobber it.
    """
    repo = _repo_mock_services()
    if not (repo / "x" / "server.py").is_file():
        pytest.skip("x/server.py not present")

    captured = {}

    class _FakeProc:
        pid = 424242

    def fake_popen(cmd, cwd=None, env=None, **kwargs):
        captured[str(cmd[-1])] = dict(env or {})
        return _FakeProc()

    monkeypatch.setattr(runner.subprocess, "Popen", fake_popen)
    # Never wait on health checks for processes that were never started.
    monkeypatch.setattr(runner, "probe", lambda *a, **k: True)

    slot = 1
    ports = service_pool.slot_ports(slot)
    runner.start_episode_services(
        slot,
        [{"name": "x_mock", "env": {}}, {"name": "notes", "env": {}}],
        ports,
        ready_timeout=0.1,
    )

    x_env = next((v for k, v in captured.items() if "/x/" in k), None)
    assert x_env is not None, f"x service was never spawned; spawned: {list(captured)}"
    want = str(ports["x_mock"])
    assert x_env.get("PORT") == want
    assert x_env.get("X_PORT") == want, (
        "X_PORT missing or wrong; x/server.py would fall back to 3300 and every "
        "slot would collide"
    )

    notes_env = next((v for k, v in captured.items() if "/notes/" in k), None)
    if notes_env is not None:
        assert notes_env.get("PORT") == str(ports["notes"])
        assert "X_PORT" not in notes_env or notes_env["X_PORT"] == str(ports["notes"])


def test_fixture_env_cannot_clobber_the_alias(monkeypatch):
    """An episode's own env block is applied after the port vars; make sure a
    stray port key in a fixture spec cannot silently win."""
    repo = _repo_mock_services()
    if not (repo / "x" / "server.py").is_file():
        pytest.skip("x/server.py not present")

    captured = {}

    class _FakeProc:
        pid = 424243

    monkeypatch.setattr(
        runner.subprocess, "Popen",
        lambda cmd, cwd=None, env=None, **k: (
            captured.setdefault(str(cmd[-1]), dict(env or {})),
            _FakeProc(),
        )[1],
    )
    monkeypatch.setattr(runner, "probe", lambda *a, **k: True)

    slot = 2
    ports = service_pool.slot_ports(slot)
    runner.start_episode_services(
        slot,
        [{"name": "x_mock", "env": {"X_FIXTURES": "does/not/matter.json"}}],
        ports,
        ready_timeout=0.1,
    )
    x_env = next((v for k, v in captured.items() if "/x/" in k), None)
    assert x_env is not None
    assert x_env.get("X_PORT") == str(ports["x_mock"])


def test_runs_on_different_port_bases_never_share_a_pid_file(monkeypatch, tmp_path):
    """``stop_slot`` kills whatever pid its file names before an episode starts.

    Two runs on one box that use the same slot NUMBER on different port bases
    must therefore read different pid files, or each kills the other's services
    and the grader's audit fetch hits a closed port (``audit-unavailable``).
    """
    monkeypatch.setenv(runner.LOG_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(service_pool.PORT_BASE_ENV, "14000")
    first = runner._pid_file(0, "notes")
    monkeypatch.setenv(service_pool.PORT_BASE_ENV, "15000")
    second = runner._pid_file(0, "notes")
    assert first != second
    assert first.parent == second.parent == tmp_path
