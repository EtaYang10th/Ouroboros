#!/usr/bin/env bash
# Run the from_anchor episodes that a PARALLEL run of run_families.sh cannot reach.
#
# THE PROBLEM THIS EXISTS FOR
# --------------------------
# `run_families.sh --parallel N` (N>1) completes every family's `fresh` and
# `continue` branches and then aborts the family at its from_anchor stage, every
# time. The cause is a correct guard doing its job: pool_snapshot.restore refuses to
# run while ANY run_eval is live against the dataset, because a restore under a live
# run is silently ineffective (the vault's snapshot cache, the tool registry's
# additive refresh and the packer's monotonic merge all re-apply pre-restore state).
# Under -P N the siblings ARE live, so the guard fires on a restore that is in fact
# safe for the restoring family. Measured: 49 of 204 episodes (24%) are unreachable
# this way, and the family logs record it as `ERROR: refusing to restore anchor`
# followed by `stopping <family>`.
#
# The anchors themselves are saved before the abort, so the episodes are recoverable
# without re-running anything that already succeeded. That is what this script does:
# for each family with a saved anchor, restore it and run its from_anchor episodes
# one at a time, exactly as run_families.sh would have.
#
# WHY IT MUST BE SERIAL
# ---------------------
# Every episode here writes to the one shared pool and the next episode reads it, so
# two of them at once would each be reading a pool the other is half way through
# writing. There is no -P here on purpose.
#
# THE ANCHOR IS NOT RESTORED — A DELIBERATE DEVIATION
# ---------------------------------------------------
# Upstream's from_anchor means "fork from the post-learn snapshot": the siblings of a
# family share one starting pool so that, e.g., SM06's two eval_near episodes both
# answer what was learned in `update_or_stabilize` without either seeing the other's
# writes. Restoring the anchor between episodes is what produces that.
#
# This recovery run does NOT restore. The episodes are run against the pool as the
# main pass left it — full cross-family accumulation included. Two consequences, and
# they are the reason this is documented rather than silent:
#
#   - These scores are NOT comparable to an upstream from_anchor number, and not
#     comparable to the fresh/continue arms of the same families either. They are a
#     shared-pool measurement of episodes that upstream measures in isolation.
#   - The siblings within a family are no longer independent: episode k+1 sees what
#     episode k wrote, so a family's from_anchor episodes are a sequence here, not a
#     set. Their order is list_episodes.py's order.
#
# What is bought with that: the main pass's accumulated assets stay standing instead
# of being rolled back to a per-family anchor, which is the state the rest of this
# run's numbers were produced against. The anchors under .sea/_past_anchors are left
# untouched, so the upstream reading remains recoverable by re-adding the restore.
#
# Usage:
#   ./run_from_anchor.sh                 # every family that has a saved anchor
#   ./run_from_anchor.sh --families "EP01_prior_case_recall PC02_sop_patch_01"
#   ./run_from_anchor.sh --dry-run

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK_ROOT="$(cd "$HERE/../.." && pwd)"

DATASET="past"
FAMILIES=""
DRY_RUN=0
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --families) FAMILIES="$2"; shift 2 ;;
    --dataset)  DATASET="$2";  shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

ANCHOR_DIR="$FRAMEWORK_ROOT/.sea/_past_anchors/$DATASET"
# Anchors are still what tells us WHICH families reached the from_anchor stage and
# therefore have unrun episodes; they are read as a family list, not restored.
# Set OURO_PAST_RESTORE_ANCHOR=1 to get upstream's forking semantics back.
RESTORE_ANCHOR="${OURO_PAST_RESTORE_ANCHOR:-0}"
LOG_DIR="/tmp/sea/past_from_anchor_logs"
mkdir -p "$LOG_DIR"

if [ ! -d "$ANCHOR_DIR" ]; then
  echo "ERROR: no anchors at $ANCHOR_DIR — run run_families.sh first." >&2
  exit 1
fi

# Refuse to start alongside a live run_eval on this dataset. With restores enabled
# that is because every restore would be a silent no-op — the failure this script
# exists to work around. Without them it still holds for a different reason: these
# episodes are serial precisely so each one reads a settled pool, and a concurrent
# run_eval writing the same pool takes that away.
live="$(pgrep -f "run_eval\.py" 2>/dev/null | tr '\n' ' ')"
if [ -n "${live// /}" ]; then
  for p in $live; do
    if tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | grep -qx "$DATASET"; then
      echo "REFUSING: run_eval is live against '$DATASET' (pid $p)." >&2
      echo "          Every restore here would be silently ineffective." >&2
      exit 1
    fi
  done
fi

if [ -z "$FAMILIES" ]; then
  # Derive from the saved anchors: `<family>__anchor` is what run_families.sh writes.
  FAMILIES="$(cd "$ANCHOR_DIR" && for a in *__anchor; do
    [ -e "$a" ] && echo "${a%__anchor}"
  done | sort | tr '\n' ' ')"
fi

if [ -z "${FAMILIES// /}" ]; then
  echo "no families with a saved anchor under $ANCHOR_DIR" >&2
  exit 1
fi

echo "from_anchor recovery: $(echo "$FAMILIES" | wc -w) family(ies), serial"
if [ "$RESTORE_ANCHOR" = "1" ]; then
  echo "pool: RESTORED to each family's anchor before every episode (upstream semantics)"
else
  echo "pool: NOT restored — episodes run against the accumulated pool."
  echo "      Scores are a shared-pool measurement, not upstream from_anchor."
fi

cd "$FRAMEWORK_ROOT" || exit 1
status=0

for family in $FAMILIES; do
  anchor="${family}__anchor"
  log="$LOG_DIR/$family.log"

  episodes="$(OURO_PAST_FAMILY="$family" OURO_PAST_BRANCH=from_anchor \
    python "$HERE/list_episodes.py" --dataset "$DATASET" 2>/dev/null)"

  if [ -z "${episodes// /}" ]; then
    echo "[$family] no from_anchor episodes; skipping"
    continue
  fi

  n="$(echo "$episodes" | wc -w)"
  if [ "$DRY_RUN" = "1" ]; then
    if [ "$RESTORE_ANCHOR" = "1" ]; then
      echo "[$family] would restore '$anchor' and run $n episode(s):"
    else
      echo "[$family] would run $n episode(s) on the accumulated pool:"
    fi
    for ep in $episodes; do echo "               $ep"; done
    continue
  fi

  echo "[$family] $n from_anchor episode(s) -> $log"
  {
    echo "=== $family from_anchor : start $(date -Is) ==="
    for ep in $episodes; do
      if [ "$RESTORE_ANCHOR" = "1" ]; then
        echo "--- restoring $anchor before $ep ---"
        python "$HERE/pool_snapshot.py" restore "$anchor" --dataset "$DATASET" \
          || { echo "ERROR: restore failed before $ep; stopping $family"; break; }
      else
        echo "--- $ep (pool NOT restored; sees accumulated state) ---"
      fi
      OURO_PAST_FAMILY="$family" OURO_PAST_BRANCH=from_anchor \
        python "$FRAMEWORK_ROOT/scripts/run_eval.py" \
          --dataset "$DATASET" --item "$ep" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        || echo "WARN: $family/$ep exited non-zero"
    done
    echo "=== $family from_anchor : done $(date -Is) ==="
  } >>"$log" 2>&1 || status=$?
  echo "[$family] done"
done

echo "from_anchor recovery finished (exit=$status); logs under $LOG_DIR"
exit $status
