#!/usr/bin/env bash
# Run PAST-Bench families: branch-ordered within a family, families in parallel.
#
# WHY A DRIVER RATHER THAN `run_eval.py --dataset past`
# ----------------------------------------------------
# A family is an ordered experiment with THREE pool-state arms, and one of them
# cannot be expressed by ordering alone:
#
#   fresh        empty pool
#   continue     pool carried forward
#   from_anchor  pool as it was after a named episode
#
# The `from_anchor` episodes are SIBLINGS, not a sequence: SM06's two eval_near
# episodes both ask what the agent learned in `update_or_stabilize`, so the second
# must not see what the first wrote. Restoring the anchor between them is the only
# way to give them the same starting point.
#
# And the restore MUST happen between PROCESSES, not inside a run: a live
# MemoryVault serves its snapshot cache by a generation counter an out-of-band
# Qdrant replacement does not bump, and the tool/skill stores only refresh once
# per task. See pool_snapshot.py. So one family = several sequential run_eval invocations with
# snapshot operations in the gaps.
#
# WHY NOT --shards
# ----------------
# `select_shard` is a STRIDE split, so it would scatter one family's 8 episodes
# across 8 processes and destroy every within-family dependency.
#
# Usage:
#   ./run_families.sh                          # all 26 families, 4 at a time
#   ./run_families.sh --families SM06_temporary_exception_pollution
#   ./run_families.sh --parallel 2 --limit-episodes 8
#   ./run_families.sh --dry-run

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK_ROOT="$(cd "$HERE/../.." && pwd)"
PROJECT_ROOT="$(cd "$FRAMEWORK_ROOT/../.." && pwd)"
TASKS_ROOT="$PROJECT_ROOT/dataset/past_bench/repo/self-evolve-tasks-v2"

DATASET="past"
PARALLEL=4
FAMILIES=""
DRY_RUN=0
FRESH_PER_FAMILY=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --families) FAMILIES="$2"; shift 2 ;;
    --parallel) PARALLEL="$2"; shift 2 ;;
    --dataset)  DATASET="$2";  shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    # Wipe the dataset's pool before each family. Upstream's own protocol: a
    # family measures within-family learning, so cross-family carryover is a
    # confound. Default OFF here because the shared-pool arm is what shows
    # cross-family transfer, which is Ouroboros's own question.
    --fresh-per-family) FRESH_PER_FAMILY=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [ ! -d "$TASKS_ROOT" ]; then
  echo "ERROR: PAST-Bench tasks not found at $TASKS_ROOT" >&2
  exit 1
fi

# Slot count must cover the parallel families: each concurrent family holds one
# service slot for its current episode. Under-provisioning does not fail loudly —
# a task that cannot lease reports "no services available" and scores nothing —
# so it is enforced here.
export OURO_PAST_SLOTS="${OURO_PAST_SLOTS:-$PARALLEL}"
if [ "$OURO_PAST_SLOTS" -lt "$PARALLEL" ]; then
  echo "ERROR: OURO_PAST_SLOTS=$OURO_PAST_SLOTS < --parallel $PARALLEL." >&2
  echo "       Each concurrent family needs its own service slot." >&2
  exit 1
fi

if [ -z "$FAMILIES" ]; then
  FAMILIES="$(cd "$TASKS_ROOT" && for d in */*/; do
    [ -f "$d/family.yaml" ] && basename "$d"
  done | sort | tr '\n' ' ')"
fi

echo "families : $(echo "$FAMILIES" | wc -w)"
echo "parallel : $PARALLEL (slots: $OURO_PAST_SLOTS)"
echo "dataset  : $DATASET"

# One family, all branches, in order. Exported for xargs.
run_family() {
  local family="$1"
  local log_dir="${OURO_PAST_DRIVER_LOG_DIR:-/tmp/sea/past_driver_logs}"
  mkdir -p "$log_dir"
  local log="$log_dir/$family.log"

  {
    echo "=== $family : start $(date -Is) ==="

    if [ "$FRESH_PER_FAMILY" = "1" ]; then
      echo "--- resetting pool ---"
      python "$FRAMEWORK_ROOT/scripts/run_eval.py" \
        --dataset "$DATASET" --reset --yes --limit 0 || true
    fi

    # The anchor name is per family, so two families running concurrently cannot
    # overwrite each other's saved state.
    local anchor="${family}__anchor"

    # 1. fresh: episodes that must start from an empty-ish pool (cold + controls).
    #    Run first because a `continue` episode's writes would otherwise be
    #    visible to them.
    for branch in fresh continue; do
      echo "--- branch $branch ---"
      # shellcheck disable=SC2086 - EXTRA_ARGS_STR is intentionally word-split:
      # it carries operator-supplied run_eval flags, and an array cannot cross
      # the `export -f` boundary into the xargs subshell.
      OURO_PAST_FAMILY="$family" OURO_PAST_BRANCH="$branch" \
        python "$FRAMEWORK_ROOT/scripts/run_eval.py" \
          --dataset "$DATASET" $EXTRA_ARGS_STR \
        || echo "WARN: $family/$branch exited non-zero"
    done

    # 2. Save the post-learn state. This is the point every from_anchor sibling
    #    forks from, and it is taken here — between processes — for the reasons
    #    in pool_snapshot.py.
    echo "--- saving anchor $anchor ---"
    python "$HERE/pool_snapshot.py" save "$anchor" --dataset "$DATASET" \
      || { echo "ERROR: could not save anchor for $family; skipping from_anchor"; exit 1; }

    # 3. Each from_anchor episode gets the SAME starting pool, restored before it.
    #    One invocation per episode, because the restore has to land between them.
    local episodes
    episodes="$(OURO_PAST_FAMILY="$family" OURO_PAST_BRANCH=from_anchor \
      python "$HERE/list_episodes.py" --dataset "$DATASET" 2>/dev/null)"
    for ep in $episodes; do
      echo "--- from_anchor episode $ep ---"
      python "$HERE/pool_snapshot.py" restore "$anchor" --dataset "$DATASET" \
        || { echo "ERROR: restore failed before $ep; stopping $family"; exit 1; }
      # shellcheck disable=SC2086 - see the note in the branch loop above.
      OURO_PAST_FAMILY="$family" OURO_PAST_BRANCH=from_anchor \
        python "$FRAMEWORK_ROOT/scripts/run_eval.py" \
          --dataset "$DATASET" --item "$ep" $EXTRA_ARGS_STR \
        || echo "WARN: $family/$ep exited non-zero"
    done

    echo "=== $family : done $(date -Is) ==="
  } >>"$log" 2>&1
  echo "$family done (log: $log)"
}
export -f run_family
export FRAMEWORK_ROOT HERE DATASET FRESH_PER_FAMILY
export EXTRA_ARGS_STR="${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"

if [ "$DRY_RUN" = "1" ]; then
  echo "--- dry run: families that would be run ---"
  for f in $FAMILIES; do echo "  $f"; done
  exit 0
fi

cd "$FRAMEWORK_ROOT" || exit 1
echo "$FAMILIES" | tr ' ' '\n' | grep -v '^$' \
  | xargs -P "$PARALLEL" -I{} bash -c 'run_family "$@"' _ {}

echo "all families finished; logs under /tmp/sea/past_driver_logs"
