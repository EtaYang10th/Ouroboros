#!/usr/bin/env python3
"""SkillFlow's view of the framework's Dockerfile replay engine.

The engine is :mod:`ouroboros.core.taskenv`; the one dataset-specific fact kept
here is the NAMESPACE, which names SkillFlow's rootfs cache directory and its
prepared base images. Sharing SkillsBench's namespace would let two suites' items
serve each other a cached rootfs, and it would also mean one suite's
``prune_workspaces`` sweep could delete the other's bases.

Kept as a module (rather than folded into the callers) because both consumers load
it BY PATH: the Executor runs ``run_task_bash.py`` as a standalone file, and
``verify_skillflow.py`` is a CLI that ``_load()``s this exact filename.

Every public name of the core module is re-exported, INCLUDING the underscore ones
the callers reach for (``_HOST_PID_VIEW_ITEMS``, ``_parse_env``, ``_do_copy``),
because ``import *`` skips those and a caller written against the original
single-file module would break on them.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[4]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))

from ouroboros.core import taskenv as _core  # noqa: E402

#: SkillFlow's cache/base-image namespace. Its rootfs cache lands in
#: ``<cache>/images/skillflow/`` and its prepared bases in
#: ``skillflow_base_<image>``, both disjoint from every other dataset's.
NAMESPACE = "skillflow"

_SHIM_OWN = frozenset(globals())
for _name in dir(_core):
    if not _name.startswith("__") and _name not in _SHIM_OWN:
        globals()[_name] = getattr(_core, _name)
del _name

# The three namespace-taking entry points, bound so a caller cannot accidentally
# publish into (or read from) the default namespace.
taskenv_cache_dir = partial(_core.taskenv_cache_dir, namespace=NAMESPACE)
ensure_prepared_base = partial(_core.ensure_prepared_base, namespace=NAMESPACE)
ensure_task_rootfs = partial(_core.ensure_task_rootfs, namespace=NAMESPACE)
