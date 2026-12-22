"""appworld_patch — the AppWorld domain patch for Ouroboros.

AppWorld (ACL'24 best resource paper) is 9 simulated apps, 457 APIs and ~100
simulated people, with tasks that require writing interactive Python against
those APIs. Grading is state-based: per-task unit tests compare the app databases
before and after and assert both that the requested change happened and that
nothing else did.

WHAT THIS PATCH CONTRIBUTES
---------------------------
- ``dataloader/appworld_loader.py`` — task ids + specs.json into Tasks, reading
  nothing from the ``ground_truth/`` directory that ships beside every task.
- ``base_SOP/tools/run_appworld_code.py`` — the one action available: execute
  Python in this task's live environment.
- ``verifier_adapter.py`` — the benchmark's own evaluator as the loop's objective
  anchor.
- ``env_pool.py`` + ``serve_envs.py`` — the server pool that makes concurrency
  possible at all (see below).
- ``prompts.py`` — four prompt hooks, chiefly to stop the Judge reading a
  described action as a performed one.

WHY A SERVER POOL, IN ONE PARAGRAPH
-----------------------------------
AppWorld pins the simulated clock with freezegun, which is process-wide, so one
process can hold exactly one task's world. Ouroboros runs tasks concurrently, and
its seed tools execute in a fresh subprocess per call. Both facts point the same
way: the world must live in a separate, long-lived server process, and each
concurrent task needs its own. The pool of ``appworld serve environment`` servers
plus a file-based lease is that arrangement. ``runtime.max_parallel_tasks`` must
therefore never exceed the pool size, which is why config.yaml says so next to
the number.

The verifier is registered defensively: if the environment client cannot be
built, the Judge falls back to trajectory-only grading for this dataset rather
than the run failing to start. A missing anchor is worse grading; a failed import
would be no run at all.
"""

from pathlib import Path

from ouroboros.core import patch as _patch
from ouroboros.runtime import run_via as _run_via

from .prompts import ADDENDUMS

# Resolve patch-local resource paths relative to THIS file (CWD-independent).
_HERE = Path(__file__).resolve().parent

_CFG = _patch.load_patch_config(__file__)


def _build_verifier():
    try:
        from .verifier_adapter import AppWorldVerifier

        return AppWorldVerifier()
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"appworld_patch: objective verifier unavailable ({exc}); the Judge "
            f"stays trajectory-only for this dataset."
        )
        return None


def _build_executor():
    try:
        from .executor import AppWorldExecutor

        return AppWorldExecutor
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"appworld_patch: AppWorldExecutor unavailable ({exc}); "
            f"using core Executor."
        )
        return None


def _build_answer_extractor():
    import os

    flag = os.environ.get("OURO_APPWORLD_ANSWER_EXTRACTION", "").strip().lower()
    enabled = flag in ("1", "true", "on") if flag else bool(
        _CFG.get("answer_extraction", {}).get("enabled", False)
    )
    if not enabled:
        return None
    try:
        from .answer_extraction import AnswerExtractor

        mode = _CFG.get("answer_extraction", {}).get("mode", "numeric")
        return AnswerExtractor(numeric_only=mode != "llm")
    except Exception as exc:  # noqa: BLE001
        import logging

        logging.getLogger(__name__).warning(
            f"appworld_patch: answer extraction unavailable ({exc})"
        )
        return None


def _appworld_syntax_check(source: str) -> tuple[bool, str]:
    """AppWorld's own import/function rules, applied to a forged tool's source."""
    from appworld.common.safety_guard import SafetyGuard

    return SafetyGuard().is_syntax_safe(source)


def _appworld_forge_source(step):
    """The code cell a successful run_appworld_code call executed."""
    if getattr(step, "tool_name", None) != "run_appworld_code":
        return []
    tool_input = getattr(step, "tool_input", None) or {}
    code = tool_input.get("code", "") if isinstance(tool_input, dict) else ""
    return [(code, "run_appworld_code")] if code else []


_patch.register_addendums(
    "appworld",
    ADDENDUMS,
    seed_dir=str(_HERE / "base_SOP"),
    verifier=_build_verifier(),
    answer_reviewer=_build_answer_extractor(),
    executor_class=_build_executor(),
    config_overrides=_CFG.get("config_overrides", {}),
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
    tool_runners={"run_appworld_code": _run_via.RunVia(
        wrap=lambda program: {"code": program}, extra_globals="apis",
        check=_appworld_syntax_check,
    )},
    forge_source=_appworld_forge_source,
)
