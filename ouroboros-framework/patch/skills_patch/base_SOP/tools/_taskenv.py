#!/usr/bin/env python3
"""SkillsBench's view of the framework's Dockerfile replay engine.

The engine itself is :mod:`ouroboros.core.taskenv`; what stays here is the one
dataset-specific fact it needs — the NAMESPACE, which names SkillsBench's rootfs
cache directory and its prepared base images.

This file is kept as a module rather than folded away because both consumers load
it BY PATH (``run_task_bash.py`` and ``verify_skills.py`` each ``_load()`` this
exact filename), and because the namespace must stay ``skillsbench``: that is the
directory name the existing rootfs cache under ``/tmp/sea/cache`` was published
with, and renaming it would orphan every already-built environment rather than
reuse it.

Every public name of the core module is re-exported, including the underscore ones
the callers reach for (``_HOST_PID_VIEW_ITEMS``, ``_parse_env``, ``_do_copy``,
``_copy_from_image``, ``_PREP_PIP``), so a caller written against the original
single-file module keeps working unchanged.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[4]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

from ouroboros.core import taskenv as _core  # noqa: E402

#: SkillsBench's cache/base-image namespace. Frozen by the 14G of rootfs already
#: published under this name; see the module docstring.
NAMESPACE = "skillsbench"

# Re-export the whole module surface, underscore names included: `import *` skips
# those, and the callers do read them (run_task_bash reads _HOST_PID_VIEW_ITEMS,
# the tests read _PREP_PIP / _parse_env / _do_copy / _copy_from_image).
_SHIM_OWN = frozenset(globals())
for _name in dir(_core):
    if not _name.startswith("__") and _name not in _SHIM_OWN:
        globals()[_name] = getattr(_core, _name)
del _name

# The three namespace-taking entry points, bound to SkillsBench's namespace so a
# caller cannot accidentally publish into (or read from) the default one.
taskenv_cache_dir = partial(_core.taskenv_cache_dir, namespace=NAMESPACE)
ensure_prepared_base = partial(_core.ensure_prepared_base, namespace=NAMESPACE)
ensure_task_rootfs = partial(_core.ensure_task_rootfs, namespace=NAMESPACE)
