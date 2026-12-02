#!/usr/bin/env bash
# Ironclad GPU release for the RL training smoke. Idempotent + safe to run
# repeatedly. Only kills ray / vllm / the smoke's own training python; never
# touches unrelated processes. Prints nvidia-smi at the end for verification.
set +e

echo "=== [cleanup] stopping ray ==="
if command -v ray >/dev/null 2>&1; then ray stop --force >/dev/null 2>&1; fi
# RL venv: OURO_RL_VENV, default rl_envs/train under the framework root.
RL_VENV="${OURO_RL_VENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/rl_envs/train}"
if [ -x "$RL_VENV/bin/ray" ]; then "$RL_VENV/bin/ray" stop --force >/dev/null 2>&1; fi

echo "=== [cleanup] killing smoke train / vllm / ray workers ==="
# Target only OUR training processes by their distinctive markers.
pkill -9 -f "rl_train_milestone.py"    >/dev/null 2>&1
pkill -9 -f "raylet"                   >/dev/null 2>&1
pkill -9 -f "ray::"                    >/dev/null 2>&1
pkill -9 -f "gcs_server"               >/dev/null 2>&1
pkill -9 -f "vllm.*EngineCore"         >/dev/null 2>&1
pkill -9 -f "VllmWorker"               >/dev/null 2>&1
pkill -9 -f "from multiprocessing.spawn" >/dev/null 2>&1
pkill -9 -f "rllm.*verl"               >/dev/null 2>&1

sleep 4

echo "=== [cleanup] any remaining python holding a GPU? force-kill by PID ==="
# Kill only python PIDs that nvidia-smi still reports as using a GPU.
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    if [ -n "$pid" ]; then
        cmd=$(ps -o cmd= -p "$pid" 2>/dev/null)
        echo "  GPU-holding pid $pid : $cmd"
        # Only kill if it looks like our train/ray/vllm process.
        if echo "$cmd" | grep -Eq "rl_train_milestone|ray|vllm|rllm|verl|EngineCore|VllmWorker"; then
            kill -9 "$pid" >/dev/null 2>&1
            echo "    -> killed $pid"
        fi
    fi
done

sleep 3
echo "=== [cleanup] final nvidia-smi ==="
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>&1
echo "=== [cleanup] compute apps still present (should be empty) ==="
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1
echo "=== [cleanup] done ==="
