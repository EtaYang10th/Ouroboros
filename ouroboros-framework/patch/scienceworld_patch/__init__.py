"""ScienceWorld's loader, native action capability, and objective scoring."""

from pathlib import Path

from ouroboros.core import patch as _patch

from .config import get_scienceworld_config
from .dataloader import ScienceWorldDataset
from .evaluation.native_verifier import ScienceWorldVerifier
from .executor import ScienceWorldExecutor
from .grounded_memory import (
    DISTILL_DISCIPLINE, GRADE_DISCIPLINE, ScienceWorldManager, install as _install_grounded_memory,
)
from .native_judge import install as _install_native_judge
from .tools import create_scienceworld_tool

_HERE = Path(__file__).resolve().parent
_CFG = _patch.load_patch_config(__file__)
_OVERRIDES = _CFG.get("config_overrides", {})
_OVERRIDES["base_sop"] = {"dir": str(_HERE), "enabled": True}
_RUNTIME_OVERRIDES = _patch.AttributeOverrides()
_PLANNER_KEYWORD_EXAMPLES = (
    "Use exact simulator object/action names and discriminating conditions "
    "(property/value, units, order, polarity, destination); omit generic terms "
    "and non-equivalent synonyms."
)
def _activate_runtime() -> None:
    from ouroboros.runtime.worker import Planner

    original = Planner._enforce_layer_width

    def enforce_serial_width(self, subtasks):
        if len(subtasks) > 1:
            keywords = list(dict.fromkeys(keyword for subtask in subtasks for keyword in subtask.keywords))
            tags = {}
            for subtask in subtasks:
                for axis, values in subtask.tags.items():
                    tags[axis] = list(dict.fromkeys([*tags.get(axis, []), *values]))
            merged = subtasks[0].model_copy(update={
                "description": "Complete these steps in order in the same ScienceWorld session:\n" + "\n".join(
                    f"{index}. {subtask.description}" for index, subtask in enumerate(subtasks, 1)
                ),
                "keywords": keywords,
                "tags": tags,
                "completed": all(subtask.completed for subtask in subtasks),
            })
            subtasks = [merged]
        return original(self, subtasks)

    _RUNTIME_OVERRIDES.replace(Planner, "_enforce_layer_width", enforce_serial_width)
    _install_grounded_memory(_RUNTIME_OVERRIDES)
    _install_native_judge(_RUNTIME_OVERRIDES)


_patch.register_addendums(
    "scienceworld",
    {
        "distill_examples": DISTILL_DISCIPLINE,
        "judge_grade_examples": GRADE_DISCIPLINE,
        "planner_keyword_examples": _PLANNER_KEYWORD_EXAMPLES,
    },
    seed_dir=str(_HERE),
    verifier=ScienceWorldVerifier(),
    executor_class=ScienceWorldExecutor,
    manager_class=ScienceWorldManager,
    config_overrides=_OVERRIDES,
    dashboard_port=int(_CFG.get("dashboard_port", 0) or 0),
    tmux_session=str(_CFG.get("tmux_session", "") or ""),
    activation_hook=_activate_runtime,
    deactivation_hook=_RUNTIME_OVERRIDES.restore,
)

__all__ = ["get_scienceworld_config", "ScienceWorldDataset", "ScienceWorldExecutor", "ScienceWorldVerifier", "create_scienceworld_tool"]
