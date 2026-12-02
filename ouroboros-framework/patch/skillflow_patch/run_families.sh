#!/usr/bin/env bash
# SkillFlow driver: one PROCESS per family, families in parallel, rungs serial.
#
# The protocol this implements: a family is 8-9 variants of one workflow ordered
# easiest-to-hardest, and the question is whether the easy rungs produce something
# reusable for the hard ones. So within a family the tasks must run IN ORDER and
# ONE AT A TIME (asset writes are synchronous, so rung N sees rung N-1's skills as
# soon as it starts), while different families are independent and can run at once.
#
# Why not --shards: select_shard takes a STRIDE of the task list (items[i::count]),
# which scatters one family's 9 rungs across 9 processes. It is the right tool for
# a flat dataset and the wrong one here.
#
# Why not --resume: it skips items whose trajectory records a success, which puts a
# HOLE in the middle of a family — rung 5 would then run against a pool built by a
# different run's rungs 1-4. The correct granularity for a re-run is the WHOLE
# family, which is what this script's unit already is.
#
# Usage (from anywhere):
#   patch/skillflow_patch/run_families.sh                    # all families, 6 at a time
#   patch/skillflow_patch/run_families.sh -j 3 OCR-Data-Extraction
#   patch/skillflow_patch/run_families.sh --fresh-per-family # upstream: empty pool per family
#   patch/skillflow_patch/run_families.sh --dry-run
#   patch/skillflow_patch/run_families.sh -- --frozen        # args after -- go to run_eval
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/../.." && pwd)"
TASKS_ROOT="${OURO_SKILLFLOW_TASKS_ROOT:-${FRAMEWORK}/../../dataset/skillflow/_hf/test_tasks}"
# Overridable so the no-asset control arm (`skillflow_noassets`, same tasks and
# patch, its own empty `.sea/` pool) routes its trajectories, driver logs and
# --dataset flag to ONE place. Passing --dataset through `--` would change only
# the flag, leaving RESULTS_DIR pointed at the evolved run's folder.
DATASET="${OURO_SKILLFLOW_DATASET:-skillflow}"
RESULTS_DIR="${FRAMEWORK}/results/${DATASET}"
RUN_TAG="${OURO_SKILLFLOW_RUN_TAG:-}"
LOG_ROOT="${OURO_SKILLFLOW_LOG_ROOT:-/tmp/ouro_skillflow_logs/${DATASET}}"
if [[ -n "${RUN_TAG}" && ! "${RUN_TAG}" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "error: OURO_SKILLFLOW_RUN_TAG must contain only letters, digits, _ or -" >&2
  exit 2
fi
if [[ -n "${RUN_TAG}" ]]; then
  RESULTS_DIR="${RESULTS_DIR}/${RUN_TAG}"
  LOG_ROOT="${LOG_ROOT}/${RUN_TAG}"
fi

# ── one family, in this process (the recursive branch xargs invokes) ──────────
# Split out as a subcommand rather than an exported bash function so the child
# gets its arguments as arguments, not as flattened exported strings.
if [[ "${1:-}" == "--__one-family" ]]; then
  family="$2"
  dry_run="$3"
  shift 3
  extra_args=("$@")

  family_dir="${TASKS_ROOT}/${family}"

  # The rung order, as item_ids, straight out of the ranking file. Passed to
  # --item explicitly rather than relying on load order alone: it makes this
  # process's sequence auditable from the command line, and --item preserves the
  # requested order (filter_by_items iterates the WANTED list).
  #
  # A ranked task with no directory is dropped here AND reported, so this view
  # agrees with the loader's (which refuses such a family by default; see
  # OURO_SKILLFLOW_ALLOW_INCOMPLETE).
  items="$(python3 - "${family_dir}" "${family}" <<'PY'
import json, sys
from pathlib import Path
family_dir, family = Path(sys.argv[1]), sys.argv[2]
ranking = family_dir / "ALL_TASK_DIFFICULTY_RANKING.json"
try:
    names = [str(n) for n in json.loads(ranking.read_text())]
except Exception as exc:
    print(f"cannot read {ranking}: {exc}", file=sys.stderr)
    raise SystemExit(1)
present = [n for n in names if (family_dir / n).is_dir()]
missing = [n for n in names if n not in present]
if missing:
    print(f"WARNING {family}: {len(missing)} ranked task(s) have no directory: "
          f"{', '.join(missing)} -- the difficulty sequence will have a hole in it",
          file=sys.stderr)
print(",".join(f"{family}__{n}" for n in present))
PY
)" || { echo "[${family}] SKIPPED: unreadable ranking file"; exit 1; }

  if [[ -z "${items}" ]]; then
    echo "[${family}] SKIPPED: no task directories present"
    exit 1
  fi

  n_items="$(awk -F, '{print NF}' <<<"${items}")"
  traj="trajectories_${family}"
  if [[ -n "${RUN_TAG}" ]]; then
    traj="${RUN_TAG}/${family}"
  fi

  if [[ "${dry_run}" == "1" ]]; then
    echo "[${family}] would run ${n_items} rung(s) -> ${traj}"
    echo "             ${items}"
    exit 0
  fi

  echo "[${family}] starting ${n_items} rung(s) in difficulty order -> ${traj}"
  log="${LOG_ROOT}/${family}.driver.log"
  mkdir -p "${LOG_ROOT}"
  OURO_SKILLFLOW_FAMILY="${family}" OURO_EVAL_CSV_ROOT="${LOG_ROOT}" \
    python3 "${FRAMEWORK}/scripts/run_eval.py" \
      --dataset "${DATASET}" \
      --item "${items}" \
      --traj-dirname "${traj}" \
      ${extra_args[@]+"${extra_args[@]}"} \
      >"${log}" 2>&1
  rc=$?
  echo "[${family}] exit=${rc} (log: ${LOG_ROOT}/${family}.driver.log)"
  exit $rc
fi

# ── supervisor ───────────────────────────────────────────────────────────────
# Parallel families. Bound by LLM request rate rather than by disk: each live task
# holds one ~0.75GB rootfs clone, so 6 concurrent families is about 5GB in flight
# against 2.2T of /tmp.
JOBS="${OURO_SKILLFLOW_JOBS:-6}"
FRESH_PER_FAMILY=0
DRY_RUN=0
EXTRA_ARGS=()
FAMILIES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --fresh-per-family) FRESH_PER_FAMILY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    -*) EXTRA_ARGS+=("$1"); shift ;;
    *) FAMILIES+=("$1"); shift ;;
  esac
done

if [[ ! -d "${TASKS_ROOT}" ]]; then
  echo "error: SkillFlow tasks root not found: ${TASKS_ROOT}" >&2
  exit 1
fi

if [[ ${#FAMILIES[@]} -eq 0 ]]; then
  # Every directory carrying a ranking file. A family without one cannot be run in
  # order, so it is not a family as far as this driver is concerned.
  while IFS= read -r f; do FAMILIES+=("$f"); done < <(
    find "${TASKS_ROOT}" -mindepth 2 -maxdepth 2 \
      -name ALL_TASK_DIFFICULTY_RANKING.json -printf '%h\n' \
      | xargs -r -n1 basename | sort
  )
fi

if [[ ${#FAMILIES[@]} -eq 0 ]]; then
  echo "error: no families found under ${TASKS_ROOT}" >&2
  exit 1
fi

mkdir -p "${RESULTS_DIR}" "${LOG_ROOT}"

# `--fresh-per-family` is the upstream reading: each family starts from an empty
# pool, so a gain measured inside a family cannot have come from another family's
# assets. The default shares one accumulating pool, which is the condition this
# framework is built for. Both are runnable; the main table should say which.
#
# It cannot run concurrently: --reset wipes .sea/skillflow and this dataset's
# Qdrant collection, which every other live family is writing to. (The rootfs
# cache is NOT wiped — that is --reset-all — so a reset costs no rebuilds.)
if [[ "${FRESH_PER_FAMILY}" == "1" && "${JOBS}" != "1" ]]; then
  echo "note: --fresh-per-family resets the shared asset pool between families," \
       "so they cannot run concurrently. Forcing -j 1." >&2
  JOBS=1
fi

echo "SkillFlow driver: ${#FAMILIES[@]} family(ies), ${JOBS} at a time, pool=$(
  [[ "${FRESH_PER_FAMILY}" == "1" ]] && echo per-family || echo shared)"

if [[ "${FRESH_PER_FAMILY}" == "1" ]]; then
  # Serial by construction (JOBS forced to 1 above), so the reset can be the
  # first thing each family does. `--item __skillflow_reset_only__` makes
  # run_eval reset and then exit before running anything: the reset happens in
  # main() before the eval, and an item list matching nothing stops there.
  # (`--limit 0` would NOT work: the limit is only applied when > 0.)
  status=0
  for family in "${FAMILIES[@]}"; do
    if [[ "${DRY_RUN}" == "1" ]]; then
      echo "[${family}] would reset the ${DATASET} pool first"
    else
      python3 "${FRAMEWORK}/scripts/run_eval.py" --dataset "${DATASET}" \
        --reset --yes --item __skillflow_reset_only__ \
        >"${LOG_ROOT}/${family}.reset.log" 2>&1 || true
    fi
    "${BASH_SOURCE[0]}" --__one-family "${family}" "${DRY_RUN}" \
      ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} || status=$?
  done
else
  printf '%s\n' "${FAMILIES[@]}" \
    | xargs -r -P "${JOBS}" -I{} "${BASH_SOURCE[0]}" \
        --__one-family {} "${DRY_RUN}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  status=$?
fi

echo "driver finished (exit=${status}). Grade each family with:"
echo "  python3 patch/skillflow_patch/verify_skillflow.py \\"
echo "      --traj results/${DATASET}/trajectories_<family>"
exit $status
