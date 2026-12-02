"""Print the item_ids the current family/branch selection resolves to.

The driver needs the ``from_anchor`` episodes ONE AT A TIME, because the pool has
to be rolled back to the anchor between them (they are siblings asking the same
question of the same learned state, so the second must not see the first's
writes). That means the driver needs the list before it can loop.

It asks the loader rather than globbing directories, so there is exactly one
implementation of "which episodes are in this branch, in what order" — a second
one in shell would drift from ``episode_order`` and from the ``history_plan``
parsing, and the resulting mis-ordering would look like a result rather than a bug.

Reads ``OURO_PAST_FAMILY`` / ``OURO_PAST_BRANCH`` from the environment, exactly as
the loader does.

Usage::

    OURO_PAST_FAMILY=SM06_temporary_exception_pollution \
    OURO_PAST_BRANCH=from_anchor python list_episodes.py --dataset past
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]
if str(_FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_FRAMEWORK_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="past")
    args = ap.parse_args()

    # The loader logs at INFO; this script's stdout is consumed by the driver, so
    # keep anything but the ids on stderr.
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)

    from ouroboros.core.config import get_settings

    entry = get_settings().datasets.get(args.dataset)
    if entry is None:
        available = sorted(get_settings().datasets)
        print(
            f"unknown dataset {args.dataset!r}; registered: {available}",
            file=sys.stderr,
        )
        return 2

    from patch.past_patch.dataloader.past_loader import PastLoader

    # `datasets` holds a DatasetConfig model, not a dict; the loader takes the
    # plain mapping. Same `model_dump()` that run_eval.py does before it
    # constructs a loader, so both see identical config.
    config = entry.model_dump() if hasattr(entry, "model_dump") else dict(entry)
    for task in PastLoader(config).load():
        print(task.context["item_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
