#!/bin/bash
# Watch a sharded eval's cgroup memory and stop it GRACEFULLY before the OOM
# killer does.
#
# WHY THIS EXISTS. A sharded run's resident set grows over time (measured: ~1.3GB
# per shard at startup rising past 3.4GB after 20 minutes, as caches and per-task
# state accumulate). The autoscaler sizes the run against memory available at
# LAUNCH, which cannot account for that drift. If the cgroup limit is reached the
# kernel SIGKILLs processes, which loses the in-flight tasks' asset writes and can
# leave a registry mid-update.
#
# A SIGTERM instead lets each shard finish flushing and exit cleanly, and because
# every completed task is already on disk as a trajectory, `--resume` picks the run
# back up with nothing lost. Stopping early is therefore cheap; being OOM-killed is
# not.
#
# Usage:
#   ./scripts/shard_guard.sh                 # watch, warn at 75%, stop at 85%
#   ./scripts/shard_guard.sh 80 90           # custom warn/stop percentages
#   ./scripts/shard_guard.sh 75 85 30        # ...and a 30s poll interval

set -uo pipefail

WARN_PCT="${1:-75}"
STOP_PCT="${2:-85}"
INTERVAL="${3:-30}"

# cgroup v1 then v2 -- the box this was written on is v1.
if [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
    LIMIT_FILE=/sys/fs/cgroup/memory/memory.limit_in_bytes
    USAGE_FILE=/sys/fs/cgroup/memory/memory.usage_in_bytes
    STAT_FILE=/sys/fs/cgroup/memory/memory.stat
elif [ -f /sys/fs/cgroup/memory.max ]; then
    LIMIT_FILE=/sys/fs/cgroup/memory.max
    USAGE_FILE=/sys/fs/cgroup/memory.current
    STAT_FILE=/sys/fs/cgroup/memory.stat
else
    echo "No cgroup memory files found; nothing to guard." >&2
    exit 1
fi

LIMIT=$(cat "$LIMIT_FILE")
if [ "$LIMIT" = "max" ]; then
    echo "cgroup memory is unlimited; guard not needed." >&2
    exit 0
fi

gb() { python3 -c "print(f'{$1/1024**3:.1f}')"; }

echo "shard_guard: limit $(gb "$LIMIT")GB, warn at ${WARN_PCT}%, stop at ${STOP_PCT}%, every ${INTERVAL}s"

while true; do
    SHARDS=$(ps -eo cmd | grep -c '[-]-shard-index')
    if [ "$SHARDS" -eq 0 ]; then
        echo "shard_guard: no shards running; exiting."
        exit 0
    fi

    USAGE=$(cat "$USAGE_FILE")
    PCT=$((USAGE * 100 / LIMIT))
    # RSS is the part that CANNOT be reclaimed under pressure; page cache can.
    # Judging by total usage alone would stop a run that is merely holding cache.
    RSS=$(awk '/^rss /{print $2}' "$STAT_FILE" 2>/dev/null || echo 0)
    RSS_PCT=$((RSS * 100 / LIMIT))

    STAMP=$(date '+%H:%M:%S')
    if [ "$RSS_PCT" -ge "$STOP_PCT" ]; then
        echo "$STAMP shard_guard: RSS $(gb "$RSS")GB = ${RSS_PCT}% of limit >= ${STOP_PCT}%."
        echo "$STAMP shard_guard: sending SIGTERM to $SHARDS shard(s) so they flush and exit cleanly."
        echo "$STAMP shard_guard: completed tasks are already on disk -- re-launch with --resume to continue."
        pkill -TERM -f -- '--shard-index'
        # Give them time to flush asset writes before reporting done.
        for _ in $(seq 1 60); do
            sleep 2
            [ "$(ps -eo cmd | grep -c '[-]-shard-index')" -eq 0 ] && break
        done
        LEFT=$(ps -eo cmd | grep -c '[-]-shard-index')
        if [ "$LEFT" -gt 0 ]; then
            echo "$STAMP shard_guard: $LEFT shard(s) still alive after 120s; escalating to SIGKILL."
            pkill -KILL -f -- '--shard-index'
        fi
        echo "$STAMP shard_guard: stopped. Final usage $(gb "$(cat "$USAGE_FILE")")GB."
        exit 2
    elif [ "$PCT" -ge "$WARN_PCT" ]; then
        echo "$STAMP shard_guard: WARN usage $(gb "$USAGE")GB (${PCT}%), RSS $(gb "$RSS")GB (${RSS_PCT}%), ${SHARDS} shard(s)"
    fi
    sleep "$INTERVAL"
done
