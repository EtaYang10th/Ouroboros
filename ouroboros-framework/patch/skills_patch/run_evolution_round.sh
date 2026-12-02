#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/../.." && pwd)"
PYTHON="${OURO_SKILLS_PYTHON:-${CONDA_ROOT:+${CONDA_ROOT}/envs/ouroboros/bin/python}}"
PYTHON="${PYTHON:-$(command -v python || true)}"
TAG="${1:-withskill_round2}"
DATASET="${OURO_SKILLS_DATASET:-skills}"
FROZEN_ARGS=()
if [[ "${OURO_SKILLS_FROZEN:-0}" == "1" ]]; then
  FROZEN_ARGS=(--frozen)
fi
RESUME=0
DRY_RUN=0
RELEASE_FILE_CACHE=0
TOTAL_STOP_PERCENT="${SKILLS_TOTAL_MEMORY_STOP_PERCENT:-90}"
REQUESTED_JOBS="${SKILLS_JOBS:-}"
if [[ $# -gt 0 ]]; then shift; fi
for arg in "$@"; do
  case "${arg}" in
    --resume) RESUME=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --release-file-cache) RELEASE_FILE_CACHE=1 ;;
    *) echo "usage: $0 [run-tag] [--resume] [--dry-run] [--release-file-cache]" >&2; exit 2 ;;
  esac
done

if [[ ! -x "${PYTHON}" ]]; then
  echo "ouroboros Python is unavailable: ${PYTHON}; set OURO_SKILLS_PYTHON" >&2
  exit 2
fi

if [[ ! "${TAG}" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "run tag must contain only letters, digits, _ or -" >&2
  exit 2
fi
if [[ ! "${DATASET}" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "dataset must contain only letters, digits, _ or -" >&2
  exit 2
fi
if [[ ! "${TOTAL_STOP_PERCENT}" =~ ^([7-9][0-9]|100)$ ]]; then
  echo "SKILLS_TOTAL_MEMORY_STOP_PERCENT must be between 70 and 100" >&2
  exit 2
fi
if [[ -n "${REQUESTED_JOBS}" && ! "${REQUESTED_JOBS}" =~ ^[1-8]$ ]]; then
  echo "SKILLS_JOBS must be between 1 and 8" >&2
  exit 2
fi
TRAJ="trajectories_${TAG}"
if [[ -e "${FRAMEWORK}/results/${DATASET}/${TRAJ}" && "${RESUME}" == 0 ]]; then
  echo "trajectory directory already exists: results/${DATASET}/${TRAJ}" >&2
  exit 2
fi
cd "${FRAMEWORK}"
export OURO_SKILL_MODE=with-skill
# Completed failures count as completed too; run_eval --resume only skips successes.
PLAN="$("${PYTHON}" - "${TRAJ}" "${RESUME}" "${DATASET}" <<'PY'
import json
import os
import sys
from pathlib import Path
from ouroboros.core.config import get_settings
from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader, RUN_ID_ENV

dataset = sys.argv[3]
traj = Path('results') / dataset / sys.argv[1]
finished = set()
run_ids = set()
if sys.argv[2] == '1':
    for path in traj.glob('*.json'):
        if '.attempt' in path.stem:
            continue
        data = json.loads(path.read_text())
        context = data.get('context', {})
        if data.get('item_id') != path.stem or context.get('skill_mode') != 'with-skill':
            raise SystemExit(f'Incompatible trajectory: {path}')
        rid = context.get('run_id')
        if not rid:
            raise SystemExit(f'Missing run ID: {path}')
        run_ids.add(rid)
        finished.add(path.stem)
    if len(run_ids) > 1:
        raise SystemExit('Multiple run IDs in this round; refusing an ambiguous resume')
if run_ids:
    os.environ[RUN_ID_ENV] = run_ids.pop()
elif sys.argv[2] == '1' and traj.is_dir():
    raise SystemExit(f'Cannot recover a run ID from {traj}; refusing a new identity')
loader = SkillsBenchLoader(get_settings().datasets[dataset].model_dump())
tasks = loader.load()
print(loader._run_id)
for task in tasks:
    iid = task.context['item_id']
    if iid not in finished:
        print(iid)
PY
)"
mapfile -t PLAN_LINES <<< "${PLAN}"
export OURO_SKILLS_RUN_ID="${PLAN_LINES[0]}"
ITEMS=("${PLAN_LINES[@]:1}")
echo "run_id=${OURO_SKILLS_RUN_ID} remaining=${#ITEMS[@]} resume=${RESUME}"
if [[ "${DRY_RUN}" == 1 ]]; then
  printf '%s\n' "${ITEMS[@]}"
  exit 0
fi
RESULTS="${FRAMEWORK}/results/${DATASET}"
TRAJ_DIR="${RESULTS}/${TRAJ}"
STATUS_ROOT="${OURO_SKILLS_STATUS_ROOT:-/tmp/ouro_skills_status/${DATASET}/${TAG}}"
STATUS="${STATUS_ROOT}/${TAG}.status"
RESOURCE_STATUS="${STATUS_ROOT}/${TAG}.resources"
OVERLAY="${STATUS_ROOT}/${TAG}.resource_overlay.yaml"
CACHE_LOG="${STATUS_ROOT}/${TAG}.file_cache.log"
CACHE_STATUS="${STATUS_ROOT}/${TAG}.file_cache.status.json"
mkdir -p "${RESULTS}" "${STATUS_ROOT}"
LOCK_NAME="skillsbench_${TAG}"
if [[ "${DATASET}" != skills ]]; then
  LOCK_NAME="skillsbench_${DATASET}_${TAG}"
fi
exec 9>"/tmp/${LOCK_NAME}.lock"
flock -n 9 || { echo "This round is already running" >&2; exit 2; }
CURRENT_PHASE=preflight
CURRENT_ITEMS=
EVAL_PID=
CACHE_PID=
CURRENT_LOG=
JOBS=4
TARGET_JOBS=4
write_status() {
  printf 'phase=%s\nlauncher_pid=%s\neval_pid=%s\nitems=%s\njobs=%s\nrun_id=%s\ntime=%s\nlog=%s\nrelease_file_cache=%s\ncache_pid=%s\ncache_log=%s\n' \
    "${CURRENT_PHASE}" "$$" "${EVAL_PID}" "${CURRENT_ITEMS}" "${JOBS}" \
    "${OURO_SKILLS_RUN_ID}" "$(date -u +%FT%TZ)" "${CURRENT_LOG}" \
    "${RELEASE_FILE_CACHE}" "${CACHE_PID}" "${CACHE_LOG}" > "${STATUS}.tmp"
  mv "${STATUS}.tmp" "${STATUS}"
}
stop_cache_watcher() {
  if [[ -n "${CACHE_PID}" ]]; then
    kill -TERM "${CACHE_PID}" 2>/dev/null || true
    wait "${CACHE_PID}" 2>/dev/null || true
    CACHE_PID=
  fi
}
release_completed_cache() {
  echo "Releasing clean file cache from this run's completed workspaces; log=${CACHE_LOG}"
  "${PYTHON}" "${HERE}/release_file_cache.py" --traj "${TRAJ_DIR}" \
    --run-id "${OURO_SKILLS_RUN_ID}" >> "${CACHE_LOG}" 2>&1
  tail -n 1 "${CACHE_LOG}"
}
finish_status() {
  code=$?
  stop_cache_watcher
  if [[ -n "${EVAL_PID}" ]] && kill -0 "${EVAL_PID}" 2>/dev/null; then
    kill -TERM -- "-${EVAL_PID}" 2>/dev/null || true
    sleep 5
    kill -KILL -- "-${EVAL_PID}" 2>/dev/null || true
    wait "${EVAL_PID}" 2>/dev/null || true
    EVAL_PID=
  fi
  if (( code != 0 )) && [[ "${CURRENT_PHASE}" != memory_stopped && "${CURRENT_PHASE}" != runtime_error && "${CURRENT_PHASE}" != cache_error ]]; then
    CURRENT_PHASE=failed
  fi
  write_status
  printf 'exit_code=%s\n' "${code}" >> "${STATUS}"
}
trap finish_status EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
write_status

if [[ "${RELEASE_FILE_CACHE}" == 1 ]]; then
  release_completed_cache
fi

"${PYTHON}" -c 'from ouroboros.core.config import get_settings, apply_config_overrides; from ouroboros.core import patch; patch.activate_patch("skills"); apply_config_overrides(patch.config_overrides(), get_settings()); raise SystemExit(0 if get_settings().llm.api_key else 1)' || {
  echo "SkillsBench model credential is unavailable" >&2
  exit 2
}
"${PYTHON}" -c 'from patch.skills_patch.base_SOP.tools import _taskenv; raise SystemExit(0 if _taskenv.load_sandbox().sandbox_available() else 1)' || {
  echo "SkillsBench rootless sandbox is unavailable on this host" >&2
  exit 2
}

"${PYTHON}" - <<'PY'
from ouroboros.core.autoscale import available_memory_gb, usable_cores
memory = available_memory_gb()
cores = usable_cores()
print(f"resources: available_memory={memory} GiB, usable_cores={cores}")
if memory is None or memory < 16 or cores < 2:
    raise SystemExit('Insufficient measured resources for SkillsBench canary')
PY

refresh_memory() {
  local sample
  sample="$("${PYTHON}" "${HERE}/resource_guard.py" --shell --baseline-failures "${BASE_FAILURES:-0}" --total-stop-percent "${TOTAL_STOP_PERCENT}")" || return 1
  eval "${sample}"
}
refresh_memory
THRESHOLD_BYTES=$((LIMIT_BYTES * 70 / 100))
TOTAL_THRESHOLD_BYTES=$((LIMIT_BYTES * TOTAL_STOP_PERCENT / 100))
if [[ -n "${STOP_REASON}" ]]; then
  echo "Cgroup memory preflight failed: ${STOP_REASON}; total=${USED_BYTES} pressure=${PRESSURE_BYTES}" >&2
  exit 2
fi
TARGET_JOBS="$("${PYTHON}" - "${THRESHOLD_BYTES}" "${PRESSURE_BYTES}" "${CLEAN_FILE_CACHE_BYTES}" <<'PY'
import sys
from ouroboros.core.autoscale import available_memory_gb, usable_cores

memory = (available_memory_gb() or 0) + int(sys.argv[3]) / 2**30
cores = usable_cores()
headroom_gb = (int(sys.argv[1]) - int(sys.argv[2])) / 2**30
print(max(1, min(8, int(memory // 24), cores // 4, int(headroom_gb // 16))))
PY
)"
if [[ -f "${RESOURCE_STATUS}" ]]; then
  RECOMMENDED_JOBS="$(sed -n 's/^recommended_jobs=//p' "${RESOURCE_STATUS}" | head -1)"
  if [[ "${RECOMMENDED_JOBS}" =~ ^[1-8]$ ]]; then
    TARGET_JOBS=$(( TARGET_JOBS < RECOMMENDED_JOBS ? TARGET_JOBS : RECOMMENDED_JOBS ))
    echo "Capping concurrency at the previous resource-guard recommendation: ${TARGET_JOBS}"
  fi
fi
if [[ -f "${RESOURCE_STATUS}" ]] && grep -q '^reason=oom_or_killed$\|^reason=oom_or_allocation_failure$' "${RESOURCE_STATUS}"; then
  echo "Previous run recorded an OOM or killed process; inspect before resuming" >&2
  exit 75
elif [[ -f "${RESOURCE_STATUS}" ]]; then
  echo "Recalculating concurrency from non-cache memory after the previous threshold stop"
fi
if [[ -n "${REQUESTED_JOBS}" ]]; then
  TARGET_JOBS="${REQUESTED_JOBS}"
  echo "Using requested SkillsBench concurrency: ${TARGET_JOBS}"
fi
JOBS="${TARGET_JOBS}"
write_status
echo "concurrency: rolling=${TARGET_JOBS}; health checks every 1800 seconds; release_file_cache=${RELEASE_FILE_CACHE}; no automatic restarts"
BASE_FAILURES="${FAILURES}"
MAX_OBSERVED_BYTES=0
MAX_WORKING_BYTES=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"

run_batch() {
  local phase="$1" ids="$2" rc=0 batch_log reason next_check now
  CURRENT_PHASE="${phase}"
  CURRENT_ITEMS="${ids}"
  write_status
  batch_log="${STATUS_ROOT}/${TAG}.${phase}.$(date -u +%Y%m%dT%H%M%SZ).log"
  CURRENT_LOG="${batch_log}"
  write_status
  echo "[${phase}] starting ${ids} with jobs=${JOBS} log=${batch_log}"
  bash scripts/start_qdrant.sh qdrant 9>&- || return 1
  "${PYTHON}" - "${HERE}/resource_overlay.yaml" "${OVERLAY}" "${JOBS}" <<'PY' || return 1
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
config['runtime']['max_parallel_tasks'] = int(sys.argv[3])
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
PY
  setsid env OURO_EVAL_CSV_ROOT="${STATUS_ROOT}" "${PYTHON}" scripts/run_eval.py --dataset "${DATASET}" "${FROZEN_ARGS[@]}" \
    --traj-dirname "${TRAJ}" --item "${ids}" --config-overlay "${OVERLAY}" \
    > "${batch_log}" 2>&1 &
  EVAL_PID=$!
  if [[ "${RELEASE_FILE_CACHE}" == 1 ]]; then
    "${PYTHON}" "${HERE}/release_file_cache.py" --traj "${TRAJ_DIR}" \
      --run-id "${OURO_SKILLS_RUN_ID}" --watch-pid "${EVAL_PID}" \
      --interval 15 --high-water-mark 80 --resweep-cooldown 120 \
      --status "${CACHE_STATUS}" >> "${CACHE_LOG}" 2>&1 &
    CACHE_PID=$!
  fi
  write_status
  next_check=0
  while kill -0 "${EVAL_PID}" 2>/dev/null; do
    refresh_memory || { kill -TERM -- "-${EVAL_PID}" 2>/dev/null || true; return 1; }
    if (( USED_BYTES > MAX_OBSERVED_BYTES )); then MAX_OBSERVED_BYTES="${USED_BYTES}"; fi
    if (( WORKING_BYTES > MAX_WORKING_BYTES )); then MAX_WORKING_BYTES="${WORKING_BYTES}"; fi
    printf 'observed_peak_bytes=%s\ncgroup_limit_bytes=%s\ncgroup_failures_start=%s\ncgroup_failures_now=%s\nworking_set_bytes=%s\ninactive_file_bytes=%s\nworking_set_peak_bytes=%s\nnoncache_bytes=%s\nclean_file_bytes=%s\n' \
      "${MAX_OBSERVED_BYTES}" "${LIMIT_BYTES}" "${BASE_FAILURES}" "${FAILURES}" \
      "${WORKING_BYTES}" "${INACTIVE_BYTES}" "${MAX_WORKING_BYTES}" \
      "${PRESSURE_BYTES}" "${CLEAN_FILE_CACHE_BYTES}" > "${RESOURCE_STATUS}.live"
    write_status
    reason="${STOP_REASON}"
    if [[ -n "${reason}" ]]; then
      echo "[${phase}] ${reason}: total=${USED_BYTES} pressure=${PRESSURE_BYTES} clean_file=${CLEAN_FILE_CACHE_BYTES} limit=${LIMIT_BYTES} failures=${FAILURES}" >&2
      kill -TERM -- "-${EVAL_PID}" 2>/dev/null || true
      sleep 5
      kill -KILL -- "-${EVAL_PID}" 2>/dev/null || true
      wait "${EVAL_PID}" 2>/dev/null || true
      EVAL_PID=
      stop_cache_watcher
      printf 'recommended_jobs=1\nreason=%s\nguard=cache_accounted\ntime=%s\n' "${reason}" "$(date -u +%FT%TZ)" > "${RESOURCE_STATUS}"
      JOBS=1
      CURRENT_PHASE=memory_stopped
      write_status
      return 75
    fi
    if [[ -n "${CACHE_PID}" ]] && ! kill -0 "${CACHE_PID}" 2>/dev/null; then
      if ! kill -0 "${EVAL_PID}" 2>/dev/null; then break; fi
      echo "[${phase}] cache watcher exited; stopping for diagnosis: ${CACHE_LOG}" >&2
      CURRENT_PHASE=cache_error
      write_status
      return 1
    fi
    if grep -qE 'Task [0-9]+ failed with exception:|BrokenPipeError|MemoryError|OutOfMemoryError' "${batch_log}"; then
      echo "[${phase}] runtime error; stopping for diagnosis, with no automatic retry: ${batch_log}" >&2
      CURRENT_PHASE=runtime_error
      write_status
      return 1
    fi
    now="$(date +%s)"
    if (( now >= next_check )); then
      printf '\ncheck_time=%s\n' "$(date -u +%FT%TZ)" >> "${STATUS_ROOT}/${TAG}.checks.log"
      bash "${HERE}/monitor_evolution.sh" "${TAG}" >> "${STATUS_ROOT}/${TAG}.checks.log" 2>&1 || true
      next_check=$((now + 1800))
    fi
    sleep 2
  done
  wait "${EVAL_PID}" || rc=$?
  EVAL_PID=
  stop_cache_watcher
  refresh_memory || return 1
  if (( FAILURES > BASE_FAILURES || rc == 137 )); then
    printf 'recommended_jobs=1\nreason=oom_or_killed\ntime=%s\n' "$(date -u +%FT%TZ)" > "${RESOURCE_STATUS}"
    JOBS=1
    CURRENT_PHASE=memory_stopped
    write_status
    return 75
  fi
  if grep -qE 'Task [0-9]+ failed with exception:|BrokenPipeError|MemoryError|OutOfMemoryError' "${batch_log}"; then
    CURRENT_PHASE=runtime_error
    echo "[${phase}] runtime error in ${batch_log}; no automatic retry" >&2
    return 1
  fi
  return "${rc}"
}

batch_pending() {
  local id
  PENDING=()
  for id in "$@"; do
    [[ -s "${TRAJ_DIR}/${id}.json" ]] || PENDING+=("${id}")
  done
}

if (( ${#ITEMS[@]} > 0 )); then
  batch_pending "${ITEMS[@]}"
  if (( ${#PENDING[@]} > 0 )); then
    JOBS="${TARGET_JOBS}"
    ids="$(IFS=,; echo "${PENDING[*]}")"
    if ! run_batch rolling "${ids}"; then
      [[ "${CURRENT_PHASE}" == memory_stopped ]] && exit 75
      echo "Evaluation stopped; inspect its log before any recovery" >&2
      exit 1
    fi
    batch_pending "${ITEMS[@]}"
    if (( ${#PENDING[@]} > 0 )); then
      echo "No final trajectory for: ${PENDING[*]}; no automatic retry" >&2
      exit 1
    fi
  fi
fi

CURRENT_PHASE=verification
CURRENT_ITEMS=
if [[ "${RELEASE_FILE_CACHE}" == 1 ]]; then
  release_completed_cache
fi
write_status
CURRENT_LOG="${STATUS_ROOT}/${TAG}.verification.$(date -u +%Y%m%dT%H%M%SZ).log"
VERIFY_PENDING="${STATUS_ROOT}/${TAG}_verify.pending.json"
[[ ! -e "${VERIFY_PENDING}" ]] || { echo "Previous verification output requires inspection: ${VERIFY_PENDING}" >&2; exit 1; }
VERIFY_CACHE_ARGS=()
if [[ "${RELEASE_FILE_CACHE}" == 1 ]]; then
  VERIFY_CACHE_ARGS=(--release-file-cache)
fi
setsid "${PYTHON}" -u patch/skills_patch/verify_skills.py \
  --traj "${TRAJ_DIR}" --out "${VERIFY_PENDING}" "${VERIFY_CACHE_ARGS[@]}" > "${CURRENT_LOG}" 2>&1 &
EVAL_PID=$!
write_status
next_check=0
while kill -0 "${EVAL_PID}" 2>/dev/null; do
  refresh_memory
  if [[ -n "${STOP_REASON}" ]]; then
    echo "[verification] ${STOP_REASON}: total=${USED_BYTES} pressure=${PRESSURE_BYTES} failures=${FAILURES}" >&2
    printf 'reason=%s\nguard=cache_accounted\ntime=%s\n' "${STOP_REASON}" "$(date -u +%FT%TZ)" > "${RESOURCE_STATUS}"
    CURRENT_PHASE=memory_stopped
    exit 75
  fi
  now="$(date +%s)"
  if (( now >= next_check )); then
    printf '\ncheck_time=%s\n' "$(date -u +%FT%TZ)" >> "${STATUS_ROOT}/${TAG}.checks.log"
    bash "${HERE}/monitor_evolution.sh" "${TAG}" >> "${STATUS_ROOT}/${TAG}.checks.log" 2>&1 || true
    next_check=$((now + 1800))
  fi
  sleep 2
done
wait "${EVAL_PID}"
EVAL_PID=
"${PYTHON}" - "${TRAJ_DIR}" "${VERIFY_PENDING}" "${OURO_SKILLS_RUN_ID}" <<'PY'
import json
import sys
from pathlib import Path

traj, report_path = map(Path, sys.argv[1:3])
report = json.loads(report_path.read_text())
records = [json.loads(p.read_text()) for p in traj.glob('*.json') if '.attempt' not in p.stem]
expected = {r['item_id'] for r in records}
graded = [r['item_id'] for r in report['results']]
if len(records) != 83 or len(expected) != 83 or len(graded) != 83 or set(graded) != expected:
    raise SystemExit('Verification item coverage disagrees with the 83 final trajectories')
if any(r.get('context', {}).get('run_id') != sys.argv[3]
       or r.get('context', {}).get('skill_mode') != 'with-skill' for r in records):
    raise SystemExit('Final trajectories disagree on run_id or skill_mode')
if report.get('suite_size') != 87 or report.get('run_id_mismatches'):
    raise SystemExit('Verification suite size or workspace run IDs disagree')
excluded = [r for r in report['results'] if r.get('skip') or r.get('reward') is None]
unscored_lost = [r['item_id'] for r in excluded
                 if r.get('workspace_status') == 'lost']
if unscored_lost:
    raise SystemExit('Submission workspace lost without a recorded score: '
                     + ', '.join(unscored_lost))
invalid = [r for r in excluded
           if not (r.get('workspace_status') == 'never_built'
                   and str(r.get('skip') or '').startswith('unbuilt-environment:'))]
scored = sum(r.get('reward') is not None and not r.get('skip') for r in report['results'])
if invalid or report.get('scored') != scored:
    raise SystemExit(f'Unexpected verification exclusions or score count: {invalid}')
print(f"verified_items={len(graded)} scored={scored} "
      f"excluded_no_workspace={len(excluded)} suite_total=87 "
      f"run_id={sys.argv[3]} skill_mode=with-skill")
PY
mv "${VERIFY_PENDING}" "${STATUS_ROOT}/${TAG}_verify.json"
cp "${STATUS_ROOT}/${TAG}_verify.json" "${RESULTS}/${TAG}_verify.json"
CURRENT_PHASE=complete
