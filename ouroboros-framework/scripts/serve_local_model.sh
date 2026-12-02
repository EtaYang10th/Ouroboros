#!/bin/bash
# ===========================================================================
# serve_local_model.sh  —  Independent local vLLM OpenAI-compatible server.
#
# STANDALONE service. Does NOT touch ouroboros configs/models.yaml,
# ouroboros/core/llm.py, or .env. The existing API-gateway LLM path is
# completely unaffected by this script.
#
# Serves a locally downloaded model (default: Qwen3.5-9B) via `vllm serve`,
# pinned to a specific set of GPUs via CUDA_VISIBLE_DEVICES so it never grabs
# every card. NO busy-loop / dummy keepalive — this is a real inference server
# a user actually talks to.
#
# Usage:
#   ./scripts/serve_local_model.sh start     # launch server (nohup, detached)
#   ./scripts/serve_local_model.sh stop      # clean stop by PID
#   ./scripts/serve_local_model.sh status    # is it up? probe /v1/models
#   ./scripts/serve_local_model.sh logs      # tail the server log
#
# Tunables via env (all have safe defaults):
#   MODEL_PATH  default models/Qwen3.5-9B under the framework root
#   PORT        default 8100
#   TP          default 1   (dense model; 1 replica fits one 80GB card. TP must
#               divide num_key_value_heads=4 -> 1/2/4 only)
#   GPUS        default 0-7 (pins CUDA_VISIBLE_DEVICES; must have TP*DP entries)
#   DP          default 8   (data-parallel replicas; DP>1 needs TP*DP GPUs in GPUS.
#               8x A100-80GB => DP=8/TP=1: one full model per card, max throughput)
#   MAX_LEN     default 131072 (128K). Qwen3.5 is 262k native; the model card
#               advises keeping the window >= 128K to PRESERVE THINKING capability,
#               and an output budget of 32768 (models.yaml). 128K leaves ~98k for
#               the prompt after the 32768 output budget, so requests never 400
#               with ContextWindowExceededError. A 9B dense model + 128K KV cache
#               fits comfortably in one 80GB card at TP=1.)
#   SERVED_NAME default qwen3.5-9b
# ===========================================================================
# NOTE: intentionally NOT using `set -u`. Sourcing the user's ~/.bashrc and
# conda's shell hooks references unbound vars, which would abort under nounset.


set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---- Tunables (env-overridable) -------------------------------------------
MODEL_PATH="${MODEL_PATH:-${FRAMEWORK_ROOT}/models/Qwen3.5-9B}"
PORT="${PORT:-8100}"
TP="${TP:-1}"
DP="${DP:-8}"   # data-parallel replicas (>=1). DP>1 fans out across TP*DP GPUs.
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
# 131072 (128K): the Qwen3.5 model card advises a window >= 128K to preserve
# thinking capability. Leaves ~98K for the prompt after the 32768 output budget
# (models.yaml), so prompt+output always fit and requests never 400 with
# ContextWindowExceededError. Qwen3.5 is 262k native; a 9B dense model + 128K KV
# cache fits one 80GB card at TP=1.
MAX_LEN="${MAX_LEN:-131072}"
SERVED_NAME="${SERVED_NAME:-qwen3.5-9b}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

# Parsers: this vLLM build must support them. If `vllm serve --help` doesn't
# list the flags, we drop them automatically (see build_extra_args below).
REASONING_PARSER="${REASONING_PARSER:-qwen3}"
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"

LOG_DIR="${FRAMEWORK_ROOT}/results/local_serve"
LOG_FILE="${LOG_DIR}/vllm_${PORT}.log"
PID_FILE="${LOG_DIR}/vllm_${PORT}.pid"
mkdir -p "$LOG_DIR"

# ---- conda env activation (match start_qdrant.sh style, but never fail hard
#      if the env is missing — the operator may have vllm on PATH already) ----
if [ -f "$HOME/.bashrc" ]; then
    # shellcheck disable=SC1091
    source "$HOME/.bashrc" 2>/dev/null || true
fi
_CONDA_BASE="$(conda info --base 2>/dev/null || true)"
if [ -n "$_CONDA_BASE" ] && [ -f "$_CONDA_BASE/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$_CONDA_BASE/etc/profile.d/conda.sh"
    # Prefer an env named 'vllm' if it exists, else 'ouroboros', else base.
    if conda activate vllm 2>/dev/null; then :;
    elif conda activate ouroboros 2>/dev/null; then :;
    fi
fi

# ---- Preflight helpers ----------------------------------------------------
have_vllm() { command -v vllm >/dev/null 2>&1 || python -c "import vllm" >/dev/null 2>&1; }

vllm_supports() {  # $1 = flag name (e.g. --reasoning-parser)
    vllm serve --help 2>/dev/null | grep -q -- "$1"
}

# Robust capability probes. Rationale: some vLLM builds ship a TRUNCATED
# `vllm serve --help` (observed on 0.25.0: 80 lines, missing --tool-call-parser /
# --enable-auto-tool-choice / --reasoning-parser) even though the feature is
# fully present. So `vllm serve --help | grep` false-negatives and we silently
# drop tool calling. Instead, probe the actual Python registries: a parser is
# usable iff it is registered in ToolParserManager / ReasoningParserManager,
# checking BOTH the eager dict and the `lazy_parsers` table (most parsers, incl.
# qwen3_coder/qwen3, only register lazily on first use). Fall back to the help
# grep only if the import probe itself cannot run, so behavior degrades to the
# old path, never worse. (Import is a few seconds; we never call the slow --help
# unless the import path fails.)
vllm_has_tool_parser() {  # $1 = parser name (e.g. qwen3_coder)
    python - "$1" <<'PY' 2>/dev/null && return 0
import sys
name = sys.argv[1]
from vllm.tool_parsers import ToolParserManager as M
# Both the eager (`tool_parsers`) and lazy (`lazy_parsers`) registries count:
# most parsers register lazily on first use, so they only appear in lazy_parsers.
keys = set(getattr(M, "tool_parsers", {}) or {}) | set(getattr(M, "lazy_parsers", {}) or {})
sys.exit(0 if name in keys else 1)
PY
    # Import probe could not even run (unexpected build) -> fall back to help grep.
    vllm_supports "--tool-call-parser"
}

vllm_has_reasoning_parser() {  # $1 = parser name (e.g. qwen3)
    python - "$1" <<'PY' 2>/dev/null && return 0
import sys
name = sys.argv[1]
from vllm.reasoning import ReasoningParserManager as M
keys = set(getattr(M, "reasoning_parsers", {}) or {}) | set(getattr(M, "lazy_parsers", {}) or {})
sys.exit(0 if name in keys else 1)
PY
    vllm_supports "--reasoning-parser"
}

count_gpus() {  # echo number of GPUs visible on the host
    if command -v nvidia-smi >/dev/null 2>&1; then
        local n; n="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ')"
        echo "${n:-0}"
    else
        echo "0"
    fi
}

preflight() {
    echo "== Preflight =="
    if [ ! -d "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH/config.json" ]; then
        echo "ERROR: MODEL_PATH '$MODEL_PATH' is not a valid model dir (no config.json)." >&2
        exit 1
    fi
    if ! have_vllm; then
        echo "ERROR: vLLM is not installed / not importable in this env." >&2
        echo "       Install into an ISOLATED env, e.g.:" >&2
        echo "         conda create -n vllm python=3.12 -y && conda activate vllm" >&2
        echo "         pip install 'vllm>=0.11.0'   # needs Qwen3.5 (qwen3_5) support" >&2
        echo "       Do NOT pip-install into the base/ouroboros env." >&2
        exit 2
    fi
    # KV-head divisibility guard: TP must divide num_key_value_heads.
    local kvh; kvh="$(python - "$MODEL_PATH" <<'PY' 2>/dev/null
import json,sys
c=json.load(open(sys.argv[1]+"/config.json"))
tc=c.get("text_config",c)
print(tc.get("num_key_value_heads",""))
PY
)"
    if [ -n "$kvh" ]; then
        if [ $((kvh % TP)) -ne 0 ]; then
            echo "ERROR: TP=$TP does not divide num_key_value_heads=$kvh." >&2
            echo "       Pick TP in the divisors of $kvh (e.g. 1/2/4)." >&2
            exit 3
        fi
        echo "OK: num_key_value_heads=$kvh divisible by TP=$TP."
    fi
    # GPU count vs GPUS list.
    local ngpu; ngpu="$(count_gpus)"
    local nsel; nsel="$(echo "$GPUS" | tr ',' '\n' | grep -c .)"
    local need=$((TP * DP))
    echo "Host GPUs visible: $ngpu ; requested GPUS='$GPUS' ($nsel) ; TP=$TP ; DP=$DP ; need=$need."
    if [ "$nsel" -ne "$need" ]; then
        echo "WARN: number of GPUs in GPUS ($nsel) != TP*DP ($need). vLLM needs exactly TP*DP devices." >&2
    fi
    if [ "$ngpu" = "0" ]; then
        echo "ERROR: no GPUs detected by nvidia-smi. Cannot serve on GPU here." >&2
        exit 4
    fi
    # Port free?
    if ss -ltn 2>/dev/null | grep -q ":${PORT} "; then
        echo "ERROR: port ${PORT} is already in use. Set PORT=<other>." >&2
        exit 5
    fi
    echo "OK: port ${PORT} is free."
}

# ---- Actions --------------------------------------------------------------
build_extra_args() {
    EXTRA=()
    # Parsers + auto tool choice: enable when the parser is actually REGISTERED
    # in this build (import probe), not merely mentioned in --help (which can be
    # truncated and false-negative; see vllm_has_* above).
    if vllm_has_reasoning_parser "$REASONING_PARSER"; then
        EXTRA+=(--reasoning-parser "$REASONING_PARSER")
    else
        echo "NOTE: reasoning parser '$REASONING_PARSER' not registered in this vLLM build; skipping." >&2
    fi
    if vllm_has_tool_parser "$TOOL_PARSER"; then
        EXTRA+=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER")
    else
        echo "NOTE: tool parser '$TOOL_PARSER' not registered in this vLLM build; skipping tool parsing." >&2
    fi
    # Data-parallel: fan out DP replicas (each TP-sharded) over TP*DP GPUs.
    if [ "${DP:-1}" -gt 1 ] 2>/dev/null; then
        EXTRA+=(--data-parallel-size "$DP")
    fi
    export EXTRA
}

start_server() {
    preflight
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
        echo "Server already running (PID $(cat "$PID_FILE")). Use 'stop' first."
        exit 0
    fi
    build_extra_args
    echo "== Launching vLLM =="
    echo "  MODEL_PATH=$MODEL_PATH"
    echo "  PORT=$PORT  TP=$TP  DP=$DP  GPUS=$GPUS  MAX_LEN=$MAX_LEN  SERVED_NAME=$SERVED_NAME"
    echo "  extra: ${EXTRA[*]:-<none>}"
    echo "  log:  $LOG_FILE"
    CUDA_VISIBLE_DEVICES="$GPUS" nohup vllm serve "$MODEL_PATH" \
        --served-model-name "$SERVED_NAME" \
        --host 0.0.0.0 --port "$PORT" \
        --tensor-parallel-size "$TP" \
        --max-model-len "$MAX_LEN" \
        --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --trust-remote-code \
        "${EXTRA[@]}" \
        > "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    disown 2>/dev/null || true
    echo "Started (PID $(cat "$PID_FILE")). First load of a 9B model can take minutes."
    echo "Poll readiness:  ./scripts/serve_local_model.sh status"
    echo "Watch logs:      ./scripts/serve_local_model.sh logs"
}

stop_server() {
    local stopped=""
    if [ -f "$PID_FILE" ]; then
        local pid; pid="$(cat "$PID_FILE" 2>/dev/null)"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
            echo "Stopping vLLM (PID $pid)..."
            # vLLM spawns worker children under TP; kill the whole process group.
            kill -TERM -- "-$(ps -o pgid= "$pid" | tr -d ' ')" 2>/dev/null \
                || kill -TERM "$pid" 2>/dev/null
            for _ in $(seq 1 20); do
                kill -0 "$pid" 2>/dev/null || { stopped=yes; break; }
                sleep 0.5
            done
            if [ -z "$stopped" ]; then
                echo "Graceful stop timed out; sending KILL."
                kill -KILL "$pid" 2>/dev/null || true
                stopped=yes
            fi
        fi
        rm -f "$PID_FILE"
    fi
    # Fallback: reap anything still bound to the port.
    local portpid; portpid="$(ss -ltnp 2>/dev/null | grep ":${PORT} " | grep -oE 'pid=[0-9]+' | head -n1 | cut -d= -f2)"
    if [ -n "$portpid" ]; then
        kill -TERM "$portpid" 2>/dev/null && stopped=yes
    fi
    [ -n "$stopped" ] && echo "Stopped." || echo "Server was not running."
}

status_server() {
    local up=""
    if curl -s --max-time 3 "http://localhost:${PORT}/v1/models" 2>/dev/null | grep -q "$SERVED_NAME"; then
        up=yes
    fi
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE" 2>/dev/null)" 2>/dev/null; then
        echo "Process alive (PID $(cat "$PID_FILE"))."
    else
        echo "No live PID file process."
    fi
    if [ -n "$up" ]; then
        echo "READY: http://localhost:${PORT}/v1  (model '$SERVED_NAME')."
    else
        echo "Not serving yet on port ${PORT} (still loading, or down). Check: logs."
    fi
}

case "${1:-start}" in
    start)  start_server ;;
    stop)   stop_server ;;
    status) status_server ;;
    logs)   tail -n 100 -f "$LOG_FILE" ;;
    *) echo "Usage: $0 {start|stop|status|logs}"; exit 1 ;;
esac
