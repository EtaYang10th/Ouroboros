"""Base class for all dataset loaders in the Ouroboros framework.

Each dataset loader must implement the `load()` method which returns
a list of Task objects ready for the Worker.
"""

from __future__ import annotations

import logging
import random as _random
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

from ouroboros.core.schemas import Task

logger = logging.getLogger(__name__)


class BaseDataLoader(ABC):
    """Abstract base class for dataset loaders.

    Subclasses implement `load()` to parse a specific dataset format
    and return Task objects.
    """

    # Candidate keys (priority order) that identify a single case inside a
    # Task's context. Item retrieval (`--item`) filters on the first of these
    # that is present, OR on the dataset's configured `id_field` if it names a
    # context key. A dataset whose tasks expose none of these does NOT support
    # item retrieval — the framework refuses `--item` for it rather than
    # silently returning nothing. This is generic: it works for any dataset
    # that carries a per-case identifier, not just one domain.
    ITEM_ID_KEYS: tuple[str, ...] = ("item_id", "index", "id")

    # Default seed for random sampling. See `_sample_seed` in __init__.
    DEFAULT_SAMPLE_SEED: int = 0

    # Config key -> default directory name, for caches this loader keeps BESIDE
    # its data file (derived data such as fetched media). Declaring them is what
    # lets `data_plane_overrides` PIN the caches when only the data file is
    # swapped: otherwise a new data file silently starts a fresh empty cache
    # next to itself and every existing cache entry stops being reused. Empty
    # for loaders that cache nothing.
    CACHE_DIR_KEYS: dict[str, str] = {}

    def __init__(self, config: dict[str, Any]):
        """Initialize with dataset config from datasets.yaml.

        Args:
            config: The dataset entry dict from configs/datasets.yaml.
        """
        self._config = config
        # Layout: <root>/ouroboros/dataloader/base.py -> <root>/configs
        self._config_dir = Path(__file__).resolve().parent.parent.parent / "configs"
        # Seed for the `random=True` sample. A fixed default (not the global
        # random state) is what makes `--limit N --random` reproducible: the
        # same seed must always select the same N cases, or two runs of the same
        # command are not comparable. Overridable via set_sample_seed().
        self._sample_seed: int = self.DEFAULT_SAMPLE_SEED

    def _resolve_path(self, relative_path: str) -> Path:
        """Resolve a path relative to the configs/ directory."""
        return (self._config_dir / relative_path).resolve()

    @classmethod
    def configs_dir(cls) -> Path:
        """The configs/ directory that registered paths resolve against."""
        return Path(__file__).resolve().parent.parent.parent / "configs"

    @classmethod
    def data_plane_overrides(
        cls,
        config: dict[str, Any],
        data_file: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Config patch that swaps this dataset's DATA FILE, caches unchanged.

        Only the data plane moves: the dataset name, its asset pool, its patch
        and its loader all stay exactly as registered, so pointing a run at a
        different CSV accumulates into the SAME pool rather than forking one.

        `data_file` is already-resolved (CWD-relative at the CLI, not
        configs/-relative like the registered value) and is written back as an
        absolute path so the loader's configs/-relative resolution is a no-op.

        Cache dirs are the subtle half. This loader's caches default to sitting
        beside its data file (`CACHE_DIR_KEYS`), so swapping the file alone
        would start a fresh EMPTY cache next to the new file and throw away
        every existing entry. Swapping the data file therefore PINS the caches
        to the registered dataset's own dirs; `cache_dir` overrides them
        explicitly when a run really does want separate caches.
        """
        overrides: dict[str, Any] = {}
        if data_file is None and cache_dir is None:
            return overrides

        original = config.get("csv_path")
        if data_file is not None:
            if not original:
                raise ValueError(
                    "This dataset registers no `csv_path`, so its data file "
                    "cannot be overridden."
                )
            overrides["csv_path"] = str(Path(data_file).resolve())

        for key, default_name in cls.CACHE_DIR_KEYS.items():
            if cache_dir is not None:
                overrides[key] = str(Path(cache_dir).resolve() / default_name)
            elif data_file is not None and not config.get(key):
                # Registered default (beside the ORIGINAL data file) made
                # explicit, so the new data file does not move it.
                base = (cls.configs_dir() / str(original)).resolve().parent
                overrides[key] = str(base / default_name)
        return overrides

    def active_extra_sources(self) -> list[dict[str, Any]]:
        """Return this dataset's declared `extra_sources`.

        Every declared source is returned: a dataset is evaluated as ONE whole
        set, so there is no gate to apply. Loaders decide how to consume the
        returned dicts.
        """
        return [
            src for src in (self._config.get("extra_sources") or [])
            if isinstance(src, dict)
        ]

    @abstractmethod
    def load(
        self,
        limit: Optional[int] = None,
        random: bool = False,
    ) -> list[Task]:
        """Load tasks from the dataset.

        Args:
            limit: Maximum number of tasks to return. None means all.
            random: If True, shuffle before applying limit.

        Returns:
            List of Task objects ready for the Worker.
        """
        ...

    def set_sample_seed(self, seed: Optional[int]) -> None:
        """Set the seed used by `random=True` sampling (None keeps the default)."""
        if seed is not None:
            self._sample_seed = int(seed)

    @property
    def sample_seed(self) -> int:
        """The seed this loader will use for `random=True` sampling."""
        return self._sample_seed

    def _apply_limit_and_random(
        self, tasks: list[Task], limit: Optional[int], random: bool
    ) -> list[Task]:
        """Apply random shuffle and limit to a task list.

        The shuffle uses a DEDICATED ``random.Random(seed)`` rather than the
        global module state, so the same seed always samples the same cases.
        With the global state the sample changed on every invocation, which made
        any `--limit N --random` result impossible to reproduce or compare.
        """
        if random:
            tasks = tasks.copy()
            _random.Random(self._sample_seed).shuffle(tasks)
        if limit is not None and limit > 0:
            tasks = tasks[:limit]
        return tasks

    def supports_item_retrieval(self, tasks: list[Task]) -> Optional[str]:
        """Return the context key usable for item retrieval, or None.

        A dataset supports `--item` only if its tasks actually expose a
        non-empty identifier under one of the candidate keys. Inspecting real
        tasks (rather than trusting config alone) keeps this honest: a loader
        that declares `id_field` but never fills it won't falsely advertise
        support.
        """
        if not tasks:
            return None
        configured = self._config.get("id_field")
        candidates: list[str] = []
        if configured:
            candidates.append(configured)
        for k in self.ITEM_ID_KEYS:
            if k not in candidates:
                candidates.append(k)
        for key in candidates:
            if any(str(t.context.get(key, "")).strip() for t in tasks):
                return key
        return None

    def filter_by_items(
        self, tasks: list[Task], items: list[str]
    ) -> tuple[list[Task], list[str]]:
        """Keep only tasks whose identifier is in `items` (preserving item order).

        Returns (filtered_tasks, missing_items). Raises ValueError if this
        dataset doesn't support item retrieval (no identifier on its tasks),
        so the caller can fail loudly instead of silently running nothing.
        """
        key = self.supports_item_retrieval(tasks)
        if key is None:
            raise ValueError(
                "This dataset does not support item retrieval: its tasks carry "
                f"no identifier under any of {self.ITEM_ID_KEYS} "
                f"(nor a populated id_field). --item is not applicable here."
            )

        # Normalize requested ids; preserve the user-requested order and drop
        # blanks/dupes while keeping first occurrence.
        wanted: list[str] = []
        seen: set[str] = set()
        for raw in items:
            s = str(raw).strip()
            if s and s not in seen:
                seen.add(s)
                wanted.append(s)

        by_id: dict[str, Task] = {}
        for t in tasks:
            tid = str(t.context.get(key, "")).strip()
            if tid and tid not in by_id:
                by_id[tid] = t

        selected: list[Task] = []
        missing: list[str] = []
        for wid in wanted:
            if wid in by_id:
                selected.append(by_id[wid])
            else:
                missing.append(wid)
        if missing:
            logger.warning(
                "Item retrieval: %d/%d requested ids not found in dataset: %s",
                len(missing), len(wanted), missing,
            )
        return selected, missing
