"""Task adapters for RL environments.

Turns raw benchmark rows into the plain env task dicts the environments consume.
Unlike a pure-inference dataloader (which lives in its dataset's patch), the RL
adapter DOES read the grading column — because in RL the ENVIRONMENT holds the
grader (to compute reward), whereas in inference the grader is kept OFFLINE and
never touches the agent. The eval script stays inside the env and is never shown
to the agent, so there is still no answer leak into the model's context.

DATASET-AGNOSTIC. Nothing here is tied to one benchmark: the parquet location,
the column names, the item-id prefix and the excluded-skill list all come from a
:class:`ParquetTaskSpec`, which the owning patch's ``rl.yaml`` ``dataset:`` block
fills in (overridable from ``configs/rl.yaml``).
No benchmark's identity is a default anywhere in this module — the three fields
that decide WHICH rows get selected are required, and the rest default to
neutral, benchmark-free values (see :class:`ParquetTaskSpec`).

This module imports only pyarrow (already used by the inference loader) — no
rLLM/veRL/vLLM.
"""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_FRAMEWORK_ROOT = Path(__file__).resolve().parents[2]


#: Fields with no safe default: each one changes WHICH rows end up in the
#: training set, so guessing them would silently train on the wrong data. They
#: must be supplied by the owning patch's ``rl.yaml`` ``dataset:`` block (or
#: overridden in ``configs/rl.yaml``).
REQUIRED_SPEC_FIELDS = ("parquet_root", "subset", "item_id_prefix")

#: What each required key means, quoted verbatim in the error message so the
#: operator does not have to come read this file to know what to write.
_FIELD_HELP = {
    "parquet_root": "directory holding the subset dirs (relative => framework root)",
    "subset": "subdirectory under parquet_root holding the parquet file",
    "item_id_prefix": "namespace for row ids, e.g. '<prefix>:12'",
}


class MissingDatasetConfig(ValueError):
    """A required RL ``dataset:`` key is absent.

    Raised instead of falling back to any built-in value: a wrong-but-plausible
    default here selects a different benchmark's rows and the run completes
    normally, so the mistake surfaces only after training.
    """


def _missing_keys_message(missing: list[str]) -> str:
    """Actionable text naming the absent keys and where they belong."""
    lines = [f"    {k}: <{_FIELD_HELP.get(k, 'value')}>" for k in missing]
    return (
        "RL config is missing required dataset key(s): "
        + ", ".join(missing)
        + ".\nThese decide WHICH rows RL trains on, so there is no default — a "
        "guess would silently train on the wrong data.\nThe dataset block belongs "
        "to the benchmark, so it lives in the patch named by `patch:` in "
        "configs/rl.yaml — add under the top-level `dataset:` block of "
        "patch/<patch>_patch/rl.yaml (or override it in configs/rl.yaml):"
        "\n\n  dataset:\n"
        + "\n".join(lines)
    )


@dataclass
class ParquetTaskSpec:
    """Where the task rows live and which columns carry what.

    Every field is data, not code: a new benchmark is a new ``dataset:`` block in
    THAT benchmark's patch (``patch/<name>_patch/rl.yaml``), not an edit to this
    module. No benchmark's identity appears as a default here.

    The defaulting rule follows one line: **a field that can change WHICH rows
    are selected has no default; a field that only says HOW to read a column
    does.** Guessing the former means silently training on the wrong data, which
    is worse than a crash; guessing the latter fails loudly on a missing column.

    REQUIRED (see :data:`REQUIRED_SPEC_FIELDS`) — ``None`` here means "not
    configured", and :meth:`from_config` refuses to build such a spec:

    - ``parquet_root`` / ``subset``: with ``parquet_name``, the file to read, at
      ``<parquet_root>/<subset>/<parquet_name>``. A relative ``parquet_root``
      resolves against the framework root.
    - ``item_id_prefix``: namespaces the row index into an item id,
      ``"<item_id_prefix>:<row index>"``. Must match the prefix the offline
      trajectories use, or history lookup finds nothing and every task silently
      reads as "difficulty unknown".

    NEUTRAL DEFAULTS — safe because the default cannot mis-select rows:

    - ``excluded_skills``: rows declaring any of these are dropped OUTRIGHT.
      Rationale is generic — a sandbox has fidelity limits, and a task whose
      grader checks something the sandbox cannot emulate (e.g. real file
      ownership under a single-UID namespace) would train the model to satisfy
      the sandbox's defect rather than the task. WHICH skills those are is
      dataset knowledge, so the list lives in config; empty (the default) means
      "drop nothing", which never loses data.
    - ``history_traj_dirs``: offline trajectory dumps used to ESTIMATE per-task
      success rate for difficulty banding. Relative paths resolve against the
      framework root. Empty (the default) means "no history", a documented
      degradation: every task bands as unknown difficulty and ordering falls back
      to parquet order.
    - ``parquet_name`` / ``*_column`` / ``*_key``: the file name and the source
      column for each field of the env task dict (the eval script is nested,
      hence ``eval_*_key``). These are column-naming conventions, not dataset
      identity — a wrong one yields empty strings on every row, which is obvious
      immediately, so defaults here keep ``rl.yaml`` from needing eight
      boilerplate entries.
    """

    parquet_root: Optional[str] = None
    subset: Optional[str] = None
    parquet_name: str = "train-00000-of-00001.parquet"

    index_column: str = "sample_index"
    instruction_column: str = "instruction"
    init_column: str = "initialization_command_item"
    init_key: str = "script"
    eval_column: str = "evaluation_info"
    eval_item_key: str = "evaluation_command_item"
    eval_script_key: str = "script"
    skills_column: str = "skill_list"

    item_id_prefix: Optional[str] = None
    excluded_skills: frozenset[str] = frozenset()
    history_traj_dirs: tuple[str, ...] = ()

    @classmethod
    def from_config(cls, data: Optional[dict[str, Any]]) -> "ParquetTaskSpec":
        """Build from a ``configs/rl.yaml`` ``dataset:`` mapping.

        Raises :class:`MissingDatasetConfig` naming every absent required key.
        There is deliberately no fallback: a spec built from an empty config
        would read some other benchmark's rows, and RL would train to completion
        before anyone noticed.
        """
        data = dict(data or {})
        known = {f for f in cls.__dataclass_fields__}  # noqa: F821
        unknown = set(data) - known
        if unknown:
            logger.warning(
                "rl.yaml dataset: ignoring unknown key(s) %s.", sorted(unknown)
            )
        kwargs: dict[str, Any] = {k: v for k, v in data.items() if k in known}
        if "excluded_skills" in kwargs and kwargs["excluded_skills"] is not None:
            kwargs["excluded_skills"] = frozenset(
                str(s) for s in kwargs["excluded_skills"]
            )
        if "history_traj_dirs" in kwargs and kwargs["history_traj_dirs"] is not None:
            kwargs["history_traj_dirs"] = tuple(
                str(d) for d in kwargs["history_traj_dirs"]
            )
        spec = cls(**kwargs)
        spec.require_complete()
        return spec

    def require_complete(self) -> None:
        """Raise unless every :data:`REQUIRED_SPEC_FIELDS` key is set.

        Called by :meth:`from_config` so a config-built spec can never be
        half-configured, and callable directly by anything that builds a spec by
        hand and wants the same guarantee.
        """
        missing = [
            f for f in REQUIRED_SPEC_FIELDS
            if not str(getattr(self, f) or "").strip()
        ]
        if missing:
            raise MissingDatasetConfig(_missing_keys_message(missing))

    def resolved_parquet_root(self) -> Path:
        """Absolute parquet root (relative paths resolve against the framework root)."""
        if not self.parquet_root:
            raise MissingDatasetConfig(_missing_keys_message(["parquet_root"]))
        p = Path(self.parquet_root).expanduser()
        return p if p.is_absolute() else (_FRAMEWORK_ROOT / p).resolve()

    def resolved_history_dirs(self) -> list[Path]:
        """Absolute history trajectory dirs."""
        out = []
        for d in self.history_traj_dirs or ():
            p = Path(d).expanduser()
            out.append(p if p.is_absolute() else (_FRAMEWORK_ROOT / p))
        return out


def _parse_struct(val: Any) -> Any:
    """Parse a parquet cell that may be a Python-repr string into dict/list."""
    if isinstance(val, (dict, list)) or val is None:
        return val
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return val
    return val


def _require_selection_keys(spec: ParquetTaskSpec, *, root_supplied: bool) -> None:
    """Check the row-selecting keys this call actually depends on.

    ``parquet_root`` is exempt when the caller passes an explicit root (a test
    staging a temporary parquet); the other two always matter because they name
    the subdirectory to read and the id namespace written into every task.
    """
    needed = [f for f in REQUIRED_SPEC_FIELDS if f != "parquet_root" or not root_supplied]
    missing = [f for f in needed if not str(getattr(spec, f) or "").strip()]
    if missing:
        raise MissingDatasetConfig(_missing_keys_message(missing))


def load_parquet_tasks(
    spec: ParquetTaskSpec,
    *,
    limit: Optional[int] = None,
    parquet_root: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Load benchmark rows from parquet as env task dicts, per ``spec``.

    Each task dict has: item_id, instruction, init_script, eval_script,
    skill_list. The eval script is held by the env and never shown to the agent.

    ``spec`` is REQUIRED — there is no built-in fallback layout, because a
    fallback would quietly read a different benchmark's rows.

    ``parquet_root`` overrides ``spec.parquet_root`` (used by tests that stage a
    temporary parquet). Returns [] (with a warning) when the file is absent, so a
    caller in a data-less environment fails soft rather than crashing.
    """
    import pyarrow.parquet as pq

    _require_selection_keys(spec, root_supplied=parquet_root is not None)
    root = Path(parquet_root) if parquet_root else spec.resolved_parquet_root()
    pq_path = root / spec.subset / spec.parquet_name
    if not pq_path.is_file():
        logger.warning("%s parquet not found at %s.", spec.subset, pq_path)
        return []

    tasks: list[dict[str, Any]] = []
    for row in pq.read_table(pq_path).to_pylist():
        init = _parse_struct(row.get(spec.init_column)) or {}
        eval_info = _parse_struct(row.get(spec.eval_column)) or {}
        eval_item = eval_info.get(spec.eval_item_key, {}) or {}
        skills = _parse_struct(row.get(spec.skills_column)) or []
        tasks.append({
            "item_id": f"{spec.item_id_prefix}:{row.get(spec.index_column)}",
            "instruction": row.get(spec.instruction_column, "") or "",
            "init_script": init.get(spec.init_key, "") or "",
            "eval_script": eval_item.get(spec.eval_script_key, "") or "",
            "skill_list": list(skills) if isinstance(skills, list) else [],
        })
    if limit is not None and limit > 0:
        tasks = tasks[:limit]
    logger.info("Loaded %d %s RL tasks from %s.", len(tasks), spec.subset, pq_path)
    return tasks


def _touches_excluded(task: dict[str, Any], spec: ParquetTaskSpec) -> bool:
    """True iff the task declares a skill the sandbox cannot faithfully grade."""
    skills = task.get("skill_list") or []
    if not isinstance(skills, list):
        return False
    return bool(set(skills) & set(spec.excluded_skills or ()))


def estimate_success_rates(
    spec: ParquetTaskSpec,
    traj_dirs: Optional[list[Path]] = None,
) -> dict[str, float]:
    """Estimate per-task historical success rate from offline attempt trajectories.

    Reads every ``*.json`` under the given dirs, groups by ``item_id`` and returns
    ``{item_id: mean(success)}`` where each file's ``outcome == "success"`` counts
    as 1 and anything else as 0 (mirrors calc_metrics' notion of success). Returns
    ``{}`` when no trajectories are found — callers then fall back to the hard
    skill filter only. No rLLM/veRL/vLLM import; pure stdlib + json.

    ``spec`` is REQUIRED: the glob is namespaced by ``spec.item_id_prefix``, and a
    guessed prefix would match another benchmark's dumps (or nothing at all, which
    reads as "no history" and quietly disables difficulty banding).
    """
    import glob
    import json
    from collections import defaultdict

    if not str(spec.item_id_prefix or "").strip():
        raise MissingDatasetConfig(_missing_keys_message(["item_id_prefix"]))
    dirs = traj_dirs if traj_dirs is not None else spec.resolved_history_dirs()
    outcomes: dict[str, list[int]] = defaultdict(list)
    for d in dirs:
        for fp in glob.glob(str(Path(d) / f"{spec.item_id_prefix}*.json")):
            try:
                j = json.load(open(fp, encoding="utf-8"))
            except Exception as e:  # noqa: BLE001 — a bad dump must not break selection
                logger.warning("Could not read history trajectory %s: %s.", fp, e)
                continue
            iid = j.get("item_id")
            if not iid:
                continue
            outcomes[str(iid)].append(1 if j.get("outcome") == "success" else 0)
    return {iid: sum(v) / len(v) for iid, v in outcomes.items() if v}


def select_milestone_tasks(
    spec: ParquetTaskSpec,
    *,
    limit: Optional[int] = None,
    band: tuple[float, float] = (0.2, 0.8),
    require_band: bool = False,
    parquet_root: Optional[Path] = None,
    traj_dirs: Optional[list[Path]] = None,
) -> list[dict[str, Any]]:
    """Select a training set: drop ungradeable tasks, then order by informativeness.

    Filtering, in order:
      1. HARD: drop tasks declaring a skill in ``spec.excluded_skills`` (the
         sandbox cannot faithfully grade them, so they would train the model to
         satisfy the sandbox's defect). Always applies.
      2. DIFFICULTY BAND (best-effort): using historical attempt trajectories to
         estimate each task's success rate, prefer tasks whose estimated rate is
         inside ``band`` (default 0.2-0.8) — the informative middle where GRPO
         gets both 0 and 1 rewards in a group. Tasks with NO history are kept as
         "unknown difficulty" candidates unless ``require_band=True``.

    ``require_band=True`` keeps ONLY tasks with history strictly inside the band
    (small, high-signal set). ``require_band=False`` (default) keeps every
    gradeable task, sorted so band-matching tasks come first, then unknown, then
    out-of-band — so ``limit`` picks the most informative tasks first.

    Expect few tasks to have offline history, and fewer still to land strictly
    inside the band, so ``require_band`` yields a small set. The default keeps the
    hard skill filter authoritative and uses the band only to ORDER candidates.

    ``spec`` is REQUIRED (see :func:`load_parquet_tasks`).
    """
    lo, hi = band
    all_tasks = load_parquet_tasks(spec, limit=None, parquet_root=parquet_root)
    faithful = [t for t in all_tasks if not _touches_excluded(t, spec)]

    rates = estimate_success_rates(spec, traj_dirs)

    def bucket(task: dict[str, Any]) -> int:
        """0 = in-band (best), 1 = unknown difficulty, 2 = out-of-band."""
        iid = str(task.get("item_id", ""))
        if iid not in rates:
            return 1
        return 0 if lo <= rates[iid] <= hi else 2

    tagged = [(bucket(t), t) for t in faithful]
    if require_band:
        tagged = [(b, t) for (b, t) in tagged if b == 0]
    # Stable sort by bucket so in-band tasks lead, unknown next, out-of-band last.
    tagged.sort(key=lambda bt: bt[0])
    selected = [t for (_b, t) in tagged]

    logger.info(
        "RL task selection: %d total, %d gradeable (dropped %d excluded-skill), "
        "%d with history, %d in band %s; require_band=%s.",
        len(all_tasks), len(faithful), len(all_tasks) - len(faithful),
        sum(1 for t in faithful if str(t.get("item_id")) in rates),
        sum(1 for (b, _t) in tagged if b == 0), band, require_band,
    )
    if limit is not None and limit > 0:
        selected = selected[:limit]
    return selected
