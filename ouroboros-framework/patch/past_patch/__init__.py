"""past_patch — the PAST-Bench self-evolve domain patch for Ouroboros.

PAST-Bench's self-evolve suite is 26 FAMILIES / 204 ordered episodes over mock
work systems (notes, kb, helpdesk, config, plonk, x). A family is a sequence, not
a bag: an early episode teaches a convention, a later one tests whether it was
retained AND whether a one-off exception was correctly NOT retained. So the
interesting failure is not "can the agent share a note" but "does the agent's
memory help or hurt it three episodes later" — which is the same question
Ouroboros's evolution loop exists to answer.

WHAT THIS PATCH CONTRIBUTES
---------------------------
- ``dataloader/past_loader.py`` — episodes as Tasks in ``episode_order``, reading
  nothing from the ``expectations.json`` / ``grader.py`` that ship beside each one.
- ``base_SOP/tools/past_service_call.py`` — the one action available: call this
  episode's service tools.
- ``service_pool.py`` + ``service_runner.py`` + ``serve_services.py`` — the port
  pool and process management that make concurrency possible (see below).
- ``dispatch_log.py`` — the episode's own record of the calls it made, which is
  the only path by which per-call evidence reaches the verifier.
- ``verifier_adapter.py`` — the benchmark's own grader as the loop's objective
  anchor.
- ``pool_snapshot.py`` — asset snapshot / rollback, so a family's ``from_anchor``
  branch starts from the state its ``continue`` branch produced.
- ``prompts.py`` — five prompt hooks, chiefly to stop the aggregator paraphrasing
  a final answer that is graded on exact substrings.

WHY A SERVICE POOL, IN ONE PARAGRAPH
------------------------------------
Each mock service holds its fixture in module-level globals and reads its fixture
PATH at import, so ``POST /reset`` restores the fixture the process was born with
and cannot switch to another. Episodes within one family deliberately use
different fixtures. Therefore one episode needs its own service processes, started
with its own fixture — and a sandboxed tool cannot host them, because a seed tool's
``run()`` executes in a per-call subprocess whose children die with it. The pool of
port blocks plus a file lease plus per-episode process replacement is that
arrangement. ``runtime.max_parallel_tasks`` must never exceed the slot count, which
is why config.yaml says so next to the number.

The verifier is registered defensively: if the upstream grading modules cannot be
imported, the Judge falls back to trajectory-only grading for this dataset rather
than the run failing to start. A missing anchor is worse grading; a failed import
would be no run at all.
"""

from pathlib import Path

from ouroboros.core import patch as _patch

from .prompts import ADDENDUMS

# Resolve patch-local resource paths relative to THIS file (CWD-independent).
_HERE = Path(__file__).resolve().parent

_CFG = _patch.load_patch_config(__file__)


def _build_verifier():
    try:
        from .verifier_adapter import PastVerifier

        return PastVerifier()
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"past_patch: objective verifier unavailable ({exc}); the Judge "
            f"stays trajectory-only for this dataset."
        )
        return None


_patch.register_addendums(
    "past",
    ADDENDUMS,
    seed_dir=str(_HERE / "base_SOP"),
    verifier=_build_verifier(),
    config_overrides=_CFG.get("config_overrides", {}),
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
)
