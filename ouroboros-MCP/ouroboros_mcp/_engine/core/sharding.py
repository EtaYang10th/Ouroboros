"""Run one eval across several OS processes instead of one GIL-bound process.

WHY THIS EXISTS. The eval harness is a single asyncio process, so every task's
HTTP response parsing, prompt assembly and embedding share one GIL. Measured on
the seed-2.0-lite endpoint: at 3 tasks in flight a stream generated 42 tok/s; at
128 tasks in flight the SAME endpoint gave 5.2 tok/s, while an unrelated 32-way
client hitting that endpoint concurrently still saw 61 tok/s. The endpoint was
never the constraint -- the process was pinned at 100% of ONE core out of 256,
with ~41% of samples inside the LLM client's pydantic/isinstance response
construction. Adding asyncio concurrency past that point buys nothing, because
the loop cannot drain the responses it already has.

Sharding splits the task list across processes, so N cores do that parsing work
instead of one. It is deliberately a FRAMEWORK capability, not a dataset patch:
the bottleneck is in the harness, identical for every dataset (lifelong, skills, ...).

WHAT SHARDING BREAKS, AND WHAT THIS MODULE DOES ABOUT IT. The asset stores are
already cross-process safe -- `store_file` takes a real flock and merges rather
than overwrites. What is NOT safe is everything that lived in process memory:

  * the completed-task counter behind the periodic sweeps. It was a plain
    write_text of an in-memory int, so N processes would each keep a private
    count, and `count % interval == 0` would fire an arbitrary number of times
    (possibly zero). Since one of those sweeps BULK DELETES assets, that is a
    correctness bug, not a cosmetic one. `bump_completed` moves the whole
    read-increment-write under the cross-process lock and returns which sweeps
    the caller won the right to run, so a given multiple of an interval is
    claimed exactly once across all shards.

  * `eval.csv`, written with a whole-file overwrite from an in-memory list. N
    shards would clobber each other down to whichever finished last. Shards
    write `eval.shard<i>.csv` and `merge_shard_csvs` concatenates them.

Deliberately NOT solved here, and accepted: the optimistic-concurrency checks
inside SkillPacker and MemoryVault's duplicate-content guard are in-process
dicts. Across shards they degrade to last-write-wins on a single skill body and
to occasionally storing two memories with the same text. The flock underneath
keeps files intact; the cost is redundant assets, not corruption. Governance's
own dedup pass is what reconciles them later.

DEPLOYMENT PRECONDITION. `vector_store.path` must be empty (server mode).
Embedded Qdrant takes an exclusive file lock, so a second shard cannot even
start. `OURO_LOCK_DIR` must resolve to the same LOCAL disk for every shard --
flock returns ENOSYS on the network mount, and `store_file` degrades to
atomic-write-only with a single warning if it cannot lock, which under sharding
would silently drop the guarantee this module depends on. `preflight` checks
both and refuses rather than degrading.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, TypeVar

from ouroboros_mcp._engine.core.store_file import (
    cross_process_lock,
    lock_root,
    merge_write_json,
    read_json,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

# Env var carrying the shard identity into a child process. The parent sets it;
# run_eval reads it. An env var rather than only a CLI flag so anything the
# child spawns (and any log line) can see which shard it belongs to.
ENV_SHARD_INDEX = "OURO_SHARD_INDEX"
ENV_SHARD_COUNT = "OURO_SHARD_COUNT"
ENV_RUN_ID = "OURO_RUN_ID"

# The sweeps whose cadence is keyed on the shared completed-task counter. Named
# here so `bump_completed` returns a fixed, checkable set of keys rather than
# ad-hoc strings at each call site.
SWEEP_KINDS: tuple[str, ...] = ("merge", "governance", "compaction", "bucket")


@dataclass(frozen=True)
class ShardIdentity:
    """Which slice of one logical run this process is responsible for.

    `count == 1` is the unsharded case and every code path must behave exactly
    as it did before sharding existed -- that is what keeps this a no-op for
    every caller that does not opt in.
    """

    index: int = 0
    count: int = 1
    run_id: str = ""

    @property
    def enabled(self) -> bool:
        return self.count > 1

    @property
    def suffix(self) -> str:
        """Filename suffix for per-shard outputs ('' when unsharded)."""
        return f".shard{self.index}" if self.enabled else ""

    def label(self) -> str:
        return f"shard {self.index + 1}/{self.count}" if self.enabled else "single process"

    @classmethod
    def from_env(cls) -> "ShardIdentity":
        """Recover the identity a parent process put in the environment."""
        try:
            count = max(1, int(os.environ.get(ENV_SHARD_COUNT, "1")))
            index = max(0, int(os.environ.get(ENV_SHARD_INDEX, "0")))
        except ValueError:
            return cls()
        return cls(index=min(index, count - 1), count=count,
                   run_id=os.environ.get(ENV_RUN_ID, ""))

    def env(self) -> dict[str, str]:
        """Environment additions that carry this identity to a child process."""
        return {
            ENV_SHARD_INDEX: str(self.index),
            ENV_SHARD_COUNT: str(self.count),
            ENV_RUN_ID: self.run_id,
        }


def select_shard(items: Sequence[T], shard: ShardIdentity) -> list[T]:
    """Take this shard's slice, striding rather than slicing into blocks.

    Stride (`items[i::count]`) not contiguous blocks, because task cost is
    correlated with position for any dataset whose CSV carries an ordering
    (by date, by category, by difficulty). A block split would hand one shard
    all the expensive rows and leave another idle; a stride interleaves them, so
    every shard gets a comparable mix and they finish at roughly the same time.

    Every item lands in exactly one shard, so no two processes write the same
    trajectory file.
    """
    if not shard.enabled:
        return list(items)
    return list(items[shard.index::shard.count])


@dataclass
class SweepClaims:
    """Which periodic sweeps this caller won the right to run.

    Returned by `bump_completed` instead of having each caller re-derive
    `count % interval == 0`: the decision has to happen under the same lock as
    the increment, or two shards landing on the same multiple would both act.
    """

    count: int = 0
    claimed: frozenset[str] = field(default_factory=frozenset)

    def __contains__(self, kind: str) -> bool:
        return kind in self.claimed

    @property
    def any(self) -> bool:
        return bool(self.claimed)


def _sweep_state_path(sea_dir: Path) -> Path:
    return Path(sea_dir) / "sweep_state.json"


def load_completed_count(path: Path) -> int:
    """Read the cross-run completed-task counter.

    0 when absent (fresh pool / post --reset) or unreadable. Never raises: a bad
    counter file must not block a run.
    """
    try:
        data = read_json(path, default={})
        if isinstance(data, dict):
            return max(0, int(data.get("completed_count", 0)))
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not read {path}: {e}; starting at 0.")
    return 0


def bump_completed(
    path: Path,
    intervals: dict[str, int],
    *,
    skip: Iterable[str] = (),
) -> SweepClaims:
    """Increment the shared counter by one and claim any sweeps it just triggered.

    The increment is a read-modify-write under `cross_process_lock`, so the
    counter is the true total across shards rather than N private tallies. The
    `% interval` test runs against the value THIS call produced, inside the same
    lock, which is what makes a claim exclusive: if shard A takes the counter
    from 49 to 50, only A sees 50, so only A runs the 50-interval sweep.

    `intervals` maps a name in `SWEEP_KINDS` to its cadence; 0/absent disables
    that sweep. `skip` suppresses a claim whose sweep is frozen by config while
    still counting the task.

    Never raises. If the counter cannot be persisted the run continues with the
    in-file value it managed to read -- losing a claim delays a sweep, which is
    strictly better than failing the task that triggered it.
    """
    unknown = set(intervals) - set(SWEEP_KINDS)
    if unknown:
        # A typo'd key would silently never fire. Loud, but not fatal.
        logger.warning(f"bump_completed: unknown sweep kind(s) {sorted(unknown)}; ignored.")

    skip_set = set(skip)
    claimed: set[str] = set()
    new_count = 0

    def _mutate(current: Any) -> dict:
        nonlocal new_count, claimed
        doc = dict(current) if isinstance(current, dict) else {}
        try:
            previous = max(0, int(doc.get("completed_count", 0)))
        except (TypeError, ValueError):
            previous = 0
        new_count = previous + 1
        claimed = {
            kind
            for kind, interval in intervals.items()
            if kind in SWEEP_KINDS
            and kind not in skip_set
            and interval
            and new_count % int(interval) == 0
        }
        doc["completed_count"] = new_count
        return doc

    try:
        merge_write_json(Path(path), _mutate, default={"completed_count": 0})
    except Exception as e:  # noqa: BLE001
        logger.warning(f"Could not update {path}: {e}; sweep cadence may slip.")
        return SweepClaims(count=new_count, claimed=frozenset())

    return SweepClaims(count=new_count, claimed=frozenset(claimed))


def shard_csv_path(base: Path, shard: ShardIdentity) -> Path:
    """Where THIS shard writes its metrics rows.

    Unsharded runs keep writing `eval.csv` exactly as before, so nothing
    downstream (calc_metrics, the dashboard) has to learn about shards for the
    common case.
    """
    base = Path(base)
    if not shard.enabled:
        return base
    return base.with_name(f"{base.stem}{shard.suffix}{base.suffix}")


def merge_shard_csvs(base: Path, count: int, *, keep_parts: bool = True) -> Optional[Path]:
    """Concatenate `eval.shard*.csv` into `eval.csv`, header once.

    Called by the PARENT after every shard exits, so a partially finished run
    still leaves each shard's own file readable. Returns the merged path, or
    None when no shard file was produced (every shard died before writing).

    Parts are kept by default: they are the per-shard provenance of a run, they
    are small, and deleting them would make a crashed shard's rows unrecoverable.
    """
    base = Path(base)
    parts = [
        p for p in (
            base.with_name(f"{base.stem}.shard{i}{base.suffix}") for i in range(count)
        ) if p.is_file()
    ]
    if not parts:
        return None

    header: Optional[str] = None
    body: list[str] = []
    for part in parts:
        lines = part.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        if header is None:
            header = lines[0]
        elif lines[0] != header:
            # Columns are derived from the same code in every shard, so a
            # mismatch means the shards did not run the same build. Surface it
            # rather than writing a CSV whose rows do not line up.
            logger.warning(
                f"merge_shard_csvs: header mismatch in {part.name}; "
                "rows kept but columns may not align across shards."
            )
        body.extend(lines[1:])

    if header is None:
        return None
    base.parent.mkdir(parents=True, exist_ok=True)
    base.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")
    logger.info(f"Merged {len(parts)} shard CSV(s) -> {base} ({len(body)} row(s)).")
    if not keep_parts:
        for part in parts:
            try:
                part.unlink()
            except OSError:
                pass
    return base


def preflight(shard_count: int) -> list[str]:
    """Refuse to shard when the deployment cannot support it.

    Returns a list of blocking problems (empty == safe). These are checked
    because each one degrades SILENTLY: embedded Qdrant fails only in the second
    process, and an unusable flock leaves one warning line and then behaves as
    if the lock were held. Under sharding both produce wrong results rather than
    an error, so they are converted into a refusal up front.
    """
    problems: list[str] = []
    if shard_count <= 1:
        return problems

    from ouroboros_mcp._engine.core.config import get_settings

    settings = get_settings()
    if getattr(settings.vector_store, "path", ""):
        problems.append(
            f"vector_store.path is set ({settings.vector_store.path!r}); that is "
            "EMBEDDED Qdrant, which takes an exclusive file lock and would let "
            "only one shard start. Sharding needs server mode (path: \"\")."
        )

    # Prove the lock actually works here rather than trusting the mount layout:
    # this is the guarantee the shared counter rests on.
    probe = lock_root() / ".shard_preflight"
    try:
        probe.parent.mkdir(parents=True, exist_ok=True)
        with cross_process_lock(probe) as locked:
            if not locked:
                problems.append(
                    f"cross-process locking is unavailable under {lock_root()} "
                    "(flock returned an error). The shared completed-task counter "
                    "and asset stores would lose mutual exclusion. Point "
                    "OURO_LOCK_DIR at a LOCAL disk (e.g. /tmp/sea/locks)."
                )
    except OSError as e:
        problems.append(f"cannot create a lock file under {lock_root()}: {e}")

    return problems
