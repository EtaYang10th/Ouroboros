#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/../.." && pwd)"
TAG="${1:-withskill_round2}"
OLD_LAUNCHER="${2:?old launcher PID required}"
OLD_EVAL="${3:?old eval PID required}"
STATUS="${FRAMEWORK}/results/skills/${TAG}.status"
LOCK="${FRAMEWORK}/results/skills/${TAG}.lock"

read_status() {
  phase= launcher_pid= eval_pid= run_id=
  while IFS='=' read -r key value; do
    case "${key}" in
      phase) phase="${value}" ;;
      launcher_pid) launcher_pid="${value}" ;;
      eval_pid) eval_pid="${value}" ;;
      run_id) run_id="${value}" ;;
    esac
  done < "${STATUS}"
}

while :; do
  read_status
  if [[ "${launcher_pid}" != "${OLD_LAUNCHER}" ]]; then
    echo "Old launcher identity changed; leaving the current run untouched" >&2
    exit 1
  fi
  if [[ "${phase}" == batch ]]; then
    break
  fi
  if [[ "${phase}" != canary ]] || ! kill -0 "${OLD_LAUNCHER}" 2>/dev/null; then
    echo "Old canary stopped in phase=${phase}; no automatic handoff" >&2
    exit 1
  fi
  sleep 1
done

# Freeze the launcher at the batch boundary so it cannot start another task
# while its old two-at-a-time plan is being replaced.
kill -STOP "${OLD_LAUNCHER}"
read_status
if [[ "${launcher_pid}" != "${OLD_LAUNCHER}" || "${phase}" != batch ]]; then
  kill -CONT "${OLD_LAUNCHER}" 2>/dev/null || true
  echo "Batch boundary changed during handoff; leaving the current run untouched" >&2
  exit 1
fi
if [[ "${eval_pid}" =~ ^[0-9]+$ && "${eval_pid}" != "${OLD_EVAL}" ]]; then
  echo "Stopping newly started old-scheduler batch (pid=${eval_pid})"
  kill -TERM -- "-${eval_pid}" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-${eval_pid}" 2>/dev/null || true
fi
kill -KILL "${OLD_LAUNCHER}" 2>/dev/null || true

exec 8>"${LOCK}"
flock -w 180 8 || { echo "Timed out waiting for the old run lock" >&2; exit 1; }
flock -u 8
exec 8>&-
echo "Starting rolling resume for run_id=${run_id}"
cd "${FRAMEWORK}"
exec bash "${HERE}/run_evolution_round.sh" "${TAG}" --resume
