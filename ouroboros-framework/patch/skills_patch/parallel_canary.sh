#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/../.." && pwd)"
PYTHON="${OURO_SKILLS_PYTHON:-$(command -v python || true)}"
TAG="${1:-withskill_round2}"
IDS="${2:?comma-separated item IDs required}"
RESULTS="${FRAMEWORK}/results/skills"
TRAJ="trajectories_${TAG}"
STATUS="${RESULTS}/${TAG}.parallel_canary.status"
OVERLAY="${RESULTS}/${TAG}.parallel_canary.overlay.yaml"
LOG="${RESULTS}/${TAG}.parallel_canary.$(date -u +%Y%m%dT%H%M%SZ).log"
cd "${FRAMEWORK}"

exec 9>"${RESULTS}/${TAG}.parallel_canary.lock"
flock -n 9 || { echo "A parallel canary is already running" >&2; exit 2; }
export OURO_SKILL_MODE=with-skill
export OURO_SKILLS_RUN_ID="$("${PYTHON}" - "${TRAJ}" "${IDS}" <<'PY'
import json
import sys
from pathlib import Path

traj = Path('results/skills') / sys.argv[1]
items = sys.argv[2].split(',')
if not all(item and item.replace('-', '').replace('_', '').isalnum() for item in items):
    raise SystemExit('Invalid item ID')
if any((traj / f'{item}.json').exists() for item in items):
    raise SystemExit('Canary item already has a final trajectory')
run_ids = {
    json.loads(path.read_text()).get('context', {}).get('run_id')
    for path in traj.glob('*.json') if '.attempt' not in path.stem
}
if len(run_ids) != 1 or None in run_ids:
    raise SystemExit('Cannot identify one existing run ID')
print(run_ids.pop())
PY
)"
"${PYTHON}" - "${HERE}/resource_overlay.yaml" "${OVERLAY}" <<'PY'
import sys
from pathlib import Path
import yaml

config = yaml.safe_load(Path(sys.argv[1]).read_text())
config['runtime']['max_parallel_tasks'] = 4
Path(sys.argv[2]).write_text(yaml.safe_dump(config, sort_keys=False))
PY

if [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
  MEM_LIMIT=/sys/fs/cgroup/memory/memory.limit_in_bytes
  MEM_USED=/sys/fs/cgroup/memory/memory.usage_in_bytes
  MEM_FAIL=/sys/fs/cgroup/memory/memory.failcnt
else
  MEM_LIMIT=/sys/fs/cgroup/memory.max
  MEM_USED=/sys/fs/cgroup/memory.current
  MEM_FAIL=/sys/fs/cgroup/memory.events
fi
LIMIT_BYTES="$(<"${MEM_LIMIT}")"
[[ "${LIMIT_BYTES}" =~ ^[0-9]+$ ]] || { echo "No finite cgroup memory limit" >&2; exit 2; }
THRESHOLD_BYTES=$((LIMIT_BYTES * 60 / 100))
read_failures() {
  if [[ "${MEM_FAIL}" == */memory.events ]]; then
    awk '$1 == "oom" || $1 == "oom_kill" {s += $2} END {print s+0}' "${MEM_FAIL}"
  else
    cat "${MEM_FAIL}"
  fi
}
BASE_FAILURES="$(read_failures)"
if (( $(<"${MEM_USED}") >= THRESHOLD_BYTES )); then
  echo "Memory is already above the 60% canary limit" >&2
  exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
printf 'phase=running\npid=%s\nitems=%s\nrun_id=%s\nlog=%s\n' \
  "$$" "${IDS}" "${OURO_SKILLS_RUN_ID}" "${LOG}" > "${STATUS}"
echo "Starting four-task canary: ${IDS} run_id=${OURO_SKILLS_RUN_ID}"
setsid "${PYTHON}" scripts/run_eval.py --dataset skills \
  --traj-dirname "${TRAJ}" --item "${IDS}" --config-overlay "${OVERLAY}" \
  > "${LOG}" 2>&1 &
EVAL_PID=$!
printf 'eval_pid=%s\n' "${EVAL_PID}" >> "${STATUS}"
while kill -0 "${EVAL_PID}" 2>/dev/null; do
  used="$(<"${MEM_USED}")"
  failures="$(read_failures)"
  if (( used >= THRESHOLD_BYTES || failures > BASE_FAILURES )); then
    echo "Canary stopped on memory pressure: used=${used} failures=${failures}" >&2
    kill -TERM -- "-${EVAL_PID}" 2>/dev/null || true
    sleep 3
    kill -KILL -- "-${EVAL_PID}" 2>/dev/null || true
    wait "${EVAL_PID}" 2>/dev/null || true
    printf 'phase=memory_stopped\n' >> "${STATUS}"
    exit 75
  fi
  sleep 2
done
rc=0
wait "${EVAL_PID}" || rc=$?
if (( rc != 0 )) || (( $(read_failures) > BASE_FAILURES )) ||
   grep -qE 'BrokenPipeError|MemoryError|OutOfMemoryError|(^|[[:space:]])Killed([[:space:]]|$)' "${LOG}"; then
  printf 'phase=failed\nexit_code=%s\n' "${rc}" >> "${STATUS}"
  exit 1
fi
"${PYTHON}" - "${TRAJ}" "${IDS}" "${OURO_SKILLS_RUN_ID}" <<'PY'
import json
import sys
from pathlib import Path

traj = Path('results/skills') / sys.argv[1]
for item in sys.argv[2].split(','):
    path = traj / f'{item}.json'
    data = json.loads(path.read_text())
    if data.get('item_id') != item or data.get('context', {}).get('run_id') != sys.argv[3]:
        raise SystemExit(f'Invalid final trajectory: {path}')
PY
printf 'phase=complete\n' >> "${STATUS}"
echo "Four-task canary complete"
