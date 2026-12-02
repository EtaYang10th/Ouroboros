#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/../.." && pwd)"
TAG="${1:-withskill_round2}"
[[ "${TAG}" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid run tag: ${TAG}" >&2; exit 2; }
RESULTS="${FRAMEWORK}/results/skills"
STATUS="${RESULTS}/${TAG}.status"
TRAJ="${RESULTS}/trajectories_${TAG}"
PYTHON="${OURO_SKILLS_PYTHON:-${CONDA_ROOT:+${CONDA_ROOT}/envs/ouroboros/bin/python}}"
PYTHON="${PYTHON:-$(command -v python || true)}"

declare -A state=()
if [[ -f "${STATUS}" ]]; then
  while IFS='=' read -r key value; do state["${key}"]="${value}"; done < "${STATUS}"
fi
pid="${state[launcher_pid]:-}"
running=no
if [[ "${pid}" =~ ^[0-9]+$ ]] && [[ -r "/proc/${pid}/cmdline" ]]; then
  if tr '\0' ' ' < "/proc/${pid}/cmdline" | grep -q 'run_evolution_round.sh'; then
    running=yes
  fi
fi
eval_running=no
eval_pid="${state[eval_pid]:-}"
if [[ "${eval_pid}" =~ ^[0-9]+$ && -r "/proc/${eval_pid}/cmdline" ]]; then
  if tr '\0' ' ' < "/proc/${eval_pid}/cmdline" | grep -q 'run_eval.py'; then
    eval_running=yes
  fi
fi
printf 'SkillsBench %s\n' "${TAG}"
printf 'process=%s launcher_pid=%s eval_pid=%s phase=%s jobs=%s\n' \
  "${running}" "${pid:-none}" "${state[eval_pid]:-none}" \
  "${state[phase]:-unknown}" "${state[jobs]:-unknown}"
if [[ "${state[phase]:-}" == rolling ]]; then
  queue="${state[items]:-}"
  printf 'queued_items=%s\n' "$(awk -F, '{print NF}' <<< "${queue}")"
else
  printf 'items=%s\n' "${state[items]:-none}"
fi
printf 'run_id=%s\nstatus_time=%s exit_code=%s\n' \
  "${state[run_id]:-unknown}" \
  "${state[time]:-unknown}" "${state[exit_code]:-$([[ "${running}" == yes ]] && echo running || echo unknown)}"
if [[ "${state[phase]:-}" == verification ]]; then
  printf 'verification_pid=%s\n' "${eval_pid:-none}"
fi
cache_pid="${state[cache_pid]:-}"
cache_running=no
if [[ "${cache_pid}" =~ ^[0-9]+$ && -r "/proc/${cache_pid}/cmdline" ]]; then
  if tr '\0' ' ' < "/proc/${cache_pid}/cmdline" | grep -q 'release_file_cache.py'; then
    cache_running=yes
  fi
fi
printf 'file_cache_enabled=%s watcher_running=%s cache_pid=%s\n' \
  "${state[release_file_cache]:-0}" "${cache_running}" "${cache_pid:-none}"
if [[ "${state[release_file_cache]:-0}" == 1 && -f "${RESULTS}/${TAG}.file_cache.status.json" ]]; then
  "${PYTHON}" - "${RESULTS}/${TAG}.file_cache.status.json" <<'PY'
import json
import sys
from pathlib import Path
record = json.loads(Path(sys.argv[1]).read_text())
fields = ('phase', 'event', 'time', 'watcher_pid', 'watch_pid', 'reason',
          'workspaces', 'eligible_workspaces', 'errors', 'duration_seconds',
          'observed_usage_delta_bytes', 'memory', 'memory_before', 'memory_after')
print('file_cache_status=' + json.dumps({k: record[k] for k in fields if k in record}))
PY
fi
if [[ -f "${RESULTS}/${TAG}.parallel_canary.status" ]]; then
  side_pid="$(sed -n 's/^pid=//p' "${RESULTS}/${TAG}.parallel_canary.status" | head -1)"
  side_eval_pid="$(sed -n 's/^eval_pid=//p' "${RESULTS}/${TAG}.parallel_canary.status" | head -1)"
  side_items="$(sed -n 's/^items=//p' "${RESULTS}/${TAG}.parallel_canary.status" | head -1)"
  side_phase="$(sed -n 's/^phase=//p' "${RESULTS}/${TAG}.parallel_canary.status" | tail -1)"
  printf 'historical_parallel_canary_pid=%s eval_pid=%s phase=%s jobs=4 items=%s\n' \
    "${side_pid}" "${side_eval_pid}" "${side_phase}" "${side_items}"
fi

"${PYTHON}" - "${FRAMEWORK}" "${TRAJ}" <<'PY'
import json
import importlib.util
import sys
import time
from collections import Counter
from pathlib import Path

framework, traj = map(Path, sys.argv[1:])
sys.path.insert(0, str(framework))
spec = importlib.util.spec_from_file_location(
    '_skills_monitor_loader', framework / 'patch/skills_patch/dataloader/skills_loader.py'
)
loader = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = loader
spec.loader.exec_module(loader)
UNBUILDABLE_ITEMS = loader.UNBUILDABLE_ITEMS

task_dirs = {p.name for p in (framework.parent / 'dataset/skillsbench/tasks').iterdir() if p.is_dir()}
eligible = task_dirs - UNBUILDABLE_ITEMS
finals = {}
outcomes = Counter()
recent_finals = 0
recorded_tokens = 0
recorded_attempts = 0
now = time.time()
for path in traj.glob('*.json'):
    if '.attempt' in path.stem:
        continue
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        continue
    if data.get('item_id') == path.stem and data.get('context', {}).get('skill_mode') == 'with-skill':
        finals[path.stem] = data.get('context', {}).get('run_id')
        outcomes[data.get('outcome', 'unknown')] += 1
        recent_finals += path.stat().st_mtime >= now - 1800
        recorded_tokens += data.get('all_attempt_accounted_tokens', 0) or 0
        recorded_attempts += data.get('attempts', 0) or 0
print(f'progress={len(eligible & finals.keys())}/{len(eligible)} remaining={len(eligible - finals.keys())} '
      f'unbuildable={len(task_dirs & UNBUILDABLE_ITEMS)} suite_total={len(task_dirs)}')
print(f'trajectory_run_ids={sorted(set(finals.values()))}')
print(f'outcomes={dict(outcomes)} completed_last_30m={recent_finals}')
print(f'saved_attempts={recorded_attempts} saved_accounted_tokens={recorded_tokens} '
      'usage_scope=saved_final_chains_only')
PY

"${PYTHON}" - "${FRAMEWORK}" <<'PY'
import sys
import importlib.util
from pathlib import Path
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location(
    '_skills_monitor_guard', Path(sys.argv[1]) / 'patch/skills_patch/resource_guard.py'
)
guard = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = guard
spec.loader.exec_module(guard)

sample = guard.read_memory()
def gib(value):
    return f'{value / 2**30:.1f}GiB'
print(f'cgroup_memory={gib(sample.total_bytes)}/{gib(sample.limit_bytes)} '
      f'peak={gib(sample.peak_bytes)} failures={sample.failures}')
print(f'working_set={gib(sample.working_set_bytes)} '
      f'reclaimable_inactive_file={gib(sample.inactive_file_bytes)} '
      f'anonymous_rss={gib(sample.rss_bytes)}')
print(f'pressure_estimate={gib(sample.pressure_bytes)} '
      f'clean_file_cache_estimate={gib(sample.clean_file_cache_bytes)} '
      f'active_file={gib(sample.active_file_bytes)} '
      f'kernel={gib(sample.kernel_bytes) if sample.kernel_bytes is not None else "unavailable"}')
print(f'cgroup_psi_scope={sample.psi_scope} '
      f'some_avg10={sample.psi_some_avg10} full_avg10={sample.psi_full_avg10}')
print('stop_thresholds=pressure_estimate:70%,total:90%,allocation_failure:increase')
PY
if [[ -f "${RESULTS}/${TAG}.resources.live" ]]; then
  sed -n '1,9p' "${RESULTS}/${TAG}.resources.live"
fi
if [[ -f "${RESULTS}/${TAG}.resources" ]]; then
  sed -n '1,4p' "${RESULTS}/${TAG}.resources" | sed 's/^/last_stop_/'
fi

latest="${state[log]:-}"
if [[ -z "${latest}" ]]; then
  latest="$(ls -t "${RESULTS}/${TAG}".{canary,rolling,batch,retry}.*.log 2>/dev/null | head -1 || true)"
fi
if [[ -f "${latest}" ]]; then
  printf 'latest_log=%s\n' "${latest}"
  "${PYTHON}" - "${latest}" "${eval_running}" "${state[phase]:-}" "${running}" <<'PY'
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

started = set()
finished = set()
indices = {}
failed = set()
start_times = {}
log = Path(sys.argv[1])
for line in log.open(errors='replace'):
    start = re.search(r'Task (\d+)/\d+: item_id=([^\s]+)', line)
    if start:
        indices[start.group(1)] = start.group(2)
        started.add(start.group(2))
        stamp = re.search(r'\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}', line)
        if stamp:
            start_times[start.group(2)] = datetime.strptime(
                stamp.group(), '%Y-%m-%d %H:%M:%S,%f'
            ).replace(tzinfo=timezone.utc).timestamp()
    error = re.search(r'Task (\d+) failed with exception:', line)
    if error and error.group(1) in indices:
        failed.add(indices[error.group(1)])
    final = re.search(r'Trajectory saved to .*/([^/\s]+)\.json', line)
    if final and '.attempt' not in final.group(1):
        finished.add(final.group(1))
unfinished = started - finished - failed
print(f'active_items={",".join(sorted(unfinished)) if sys.argv[2] == "yes" and unfinished else "none"}')
if sys.argv[2] == 'yes' and unfinished:
    durations = {item: int(max(0, time.time() - start_times[item]))
                 for item in sorted(unfinished) if item in start_times}
    print(f'active_item_elapsed_seconds={durations}')
if sys.argv[2] != 'yes' and unfinished:
    print(f'interrupted_items={",".join(sorted(unfinished))}')
if failed:
    print(f'task_errors={",".join(sorted(failed))}')
age = max(0, time.time() - log.stat().st_mtime)
print(f'latest_log_age_seconds={int(age)}')
if sys.argv[2] == 'yes' and unfinished and age >= 1800:
    print('health=stalled_no_log_activity_for_30m')
elif sys.argv[2] == 'yes':
    print('health=running_with_recent_log_activity')
elif sys.argv[3] == 'verification' and sys.argv[4] == 'yes':
    print('health=verifying')
else:
    print('health=not_running')
PY
  tail -n 8 "${latest}"
fi
if [[ -f "${RESULTS}/${TAG}.parallel_canary.status" ]]; then
  side_log="$(sed -n 's/^log=//p' "${RESULTS}/${TAG}.parallel_canary.status" | head -1)"
  if [[ -f "${side_log}" ]]; then
    printf 'historical_parallel_canary_log=%s\n' "${side_log}"
  fi
fi
