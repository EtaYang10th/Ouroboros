#!/bin/bash
# Start a local Qdrant instance for Ouroboros framework development,
# then optionally run eval with --limit and --random.
#
# The dashboard HTTP server (port 8899) is launched detached (nohup + setsid),
# so it survives terminal close / SSH disconnect. Use `stop` / `status` to manage it.
#
# `start` runs the eval inside a detached tmux session named `ouroboros-eval`
# (override via OURO_TMUX_SESSION=...), so the run survives SSH disconnect.
# When launched from an interactive terminal it auto-attaches; detach with
# Ctrl-b then d (the eval keeps running). Re-attach with `tmux attach -t ouroboros-eval`.
# `stop` kills THIS dataset's session + dashboard, then SMART-decides about the
# shared Qdrant: if no OTHER dataset's eval is still running it auto-stops Qdrant
# gracefully (snapshot-first); if others are running it leaves Qdrant up. Use
# --stop-qdrant/--all to force a stop attempt (errors if others run, unless
# --force), or --keep-qdrant to never auto-stop Qdrant.
# `status` reports whether it's alive.
#
# Usage:
#   ./scripts/start_qdrant.sh                    # Start Qdrant + dashboard + eval ALL cases
#   ./scripts/start_qdrant.sh start              # same as above (start is the default action)
#   ./scripts/start_qdrant.sh start --limit 1    # Start + run eval on just 1 case
#   ./scripts/start_qdrant.sh start --limit 2 --random  # Start + run 2 random cases
#   ./scripts/start_qdrant.sh start --reset      # Clear THIS dataset's assets only, then eval ALL
#   ./scripts/start_qdrant.sh start --reset-all  # Clear EVERY dataset's assets (legacy full reset), then eval ALL
#   ./scripts/start_qdrant.sh start --refresh    # Clear dashboard task view (results/log/) only, then eval
#   ./scripts/start_qdrant.sh check --refresh    # Clear dashboard, then rebuild view from trajectories
#   ./scripts/start_qdrant.sh start --resume     # Eval ALL, skipping items already done (have a trajectory)
#   ./scripts/start_qdrant.sh start --resume --limit 5  # Run the next 5 not-yet-done cases
#   ./scripts/start_qdrant.sh start --item 7609752757817314582            # Run ONE specific case by id
#   ./scripts/start_qdrant.sh start --item "7609752757817314582,7604807370379627784"  # Run only these two cases
#   ./scripts/start_qdrant.sh start --traj-dirname trajectories_probe  # Write this run's trajectories to a separate dir
#   ./scripts/start_qdrant.sh stop --dataset X   # Stop X's session+dashboard; SMART-stop Qdrant iff no other eval is running
#   ./scripts/start_qdrant.sh stop --dataset X --keep-qdrant  # Stop only X's session + dashboard; never touch Qdrant
#   ./scripts/start_qdrant.sh stop --dataset X --stop-qdrant  # Force a Qdrant stop attempt (graceful; ERRORS if other evals run)
#   ./scripts/start_qdrant.sh stop --dataset X --all          # Legacy alias of --stop-qdrant
#   ./scripts/start_qdrant.sh stop --dataset X --all --force  # Same, but override the "other evals running" safety guard
#   ./scripts/start_qdrant.sh status             # Check Qdrant + dashboard status
#   ./scripts/start_qdrant.sh check              # View-only: dashboard replays past runs, no eval
#   ./scripts/start_qdrant.sh chat               # Online demo: Qdrant + dashboard, tasks come from the chat UI (no eval)


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ -f "$HOME/.bashrc" ]; then source "$HOME/.bashrc"; fi
conda activate ouroboros
# Activate the `ouroboros` conda env. In a non-interactive shell `conda activate`
# isn't available until conda's shell hook is sourced, so do that first.
# Fail fast (don't silently run in the wrong env / wrong Python) if it can't.
_CONDA_BASE="$(conda info --base 2>/dev/null)"
if [ -n "$_CONDA_BASE" ] && [ -f "$_CONDA_BASE/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$_CONDA_BASE/etc/profile.d/conda.sh"
fi
if ! conda activate ouroboros 2>/dev/null; then
    echo "ERROR: could not 'conda activate ouroboros'. Is the 'ouroboros' env created?" >&2
    echo "       (run: conda env list)  Aborting to avoid running in the wrong env." >&2
    exit 1
fi
echo "Using Python: $(which python)  ($(python --version 2>&1))"

# Read port from configs/default.yaml (single source of truth)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/../configs/default.yaml"

if [ -f "$CONFIG_FILE" ]; then
    QDRANT_PORT=$(grep -A5 "^vector_store:" "$CONFIG_FILE" | grep "port:" | awk '{print $2}')
fi
QDRANT_PORT="${QDRANT_PORT:-6333}"
QDRANT_GRPC_PORT=$((QDRANT_PORT + 1))

CONTAINER_NAME="ouroboros-qdrant"   # (legacy, unused — kept only to avoid breaking external refs)
VOLUME_NAME="ouroboros-qdrant-data" # (legacy, unused)

# Qdrant runs as a local server PROCESS (binary), not Docker — this box is a
# k8s pod with no docker daemon. Server mode (vs local file mode) lets the eval
# process AND the dashboard server share the store concurrently (local file
# mode holds a single-process lock and deadlocks the second opener).
# Qdrant binary is kept under the framework's .sea/bin/ (gitignored), so it
# survives restarts without a re-download. Prefer that copy; fall back to
# whatever `qdrant` is on PATH. Override with QDRANT_BIN.
QDRANT_PERSIST_BIN="${SCRIPT_DIR}/../.sea/bin/qdrant"
if [ -z "${QDRANT_BIN:-}" ]; then
    if [ -x "$QDRANT_PERSIST_BIN" ]; then QDRANT_BIN="$QDRANT_PERSIST_BIN"; else QDRANT_BIN="qdrant"; fi
fi
QDRANT_VERSION="${QDRANT_VERSION:-v1.18.2}"   # pinned; matches the migrated data / client 1.18.x
# All ephemeral runtime sidecars (server/dashboard log + pid files) live under
# .sea/run/ instead of scattering across the .sea/ top level. .sea/ is fully
# gitignored, so nothing here is versioned; this is purely to keep the dir tidy.
RUN_DIR="${SCRIPT_DIR}/../.sea/run"
mkdir -p "$RUN_DIR"
QDRANT_STORAGE_DIR="${SCRIPT_DIR}/../.sea/qdrant_server"
# Pre-stop collection snapshots live alongside the storage dir (both under
# .sea/, both gitignored) instead of Qdrant's default ./snapshots relative to
# the CWD — which otherwise dumps a huge .snapshot into the framework root.
QDRANT_SNAPSHOTS_DIR="${SCRIPT_DIR}/../.sea/qdrant_server/snapshots"
QDRANT_PID_FILE="${RUN_DIR}/qdrant_server.pid"
QDRANT_LOG_FILE="${RUN_DIR}/qdrant_server.log"

# Dashboard HTTP server (persistent, detached from the launching terminal)
DASHBOARD_DIR="${SCRIPT_DIR}/../dashboard"
DASHBOARD_ROOT="${SCRIPT_DIR}/../../.."  # project root: <root>/code/ouroboros-framework/scripts
# Dashboard port resolution order (highest wins):
#   1. DASHBOARD_PORT env var (explicit operator override)
#   2. the dataset's own port from its patch config.yaml (dashboard_port)
#   3. 9001 fallback (generic default; this box's Autoport Master only
#      allows a fixed port range, 8900 is rejected there)
# Resolved AFTER arg parsing (below) since it depends on --dataset. Here we only
# record whether the env var pinned it, so per-dataset resolution can respect it.
DASHBOARD_PORT_ENV="${DASHBOARD_PORT:-}"
DASHBOARD_PORT="${DASHBOARD_PORT:-9001}"

# Parse arguments: ACTION + optional --limit N + --random + --dataset NAME + --reset + --resume + --item LIST
ACTION=""
LIMIT=""
RANDOM_ORDER=""
RESET=""
RESET_ALL=""
RESUME=""
DATASET=""
ITEM=""
ASSUME_YES=""
REFRESH=""
TRAJ_DIRNAME=""
CONFIG_OVERLAY=""
# `stop` granularity flags (see the stop) branch). Default stop is now SMART: it
# stops this dataset's session + dashboard, then auto-decides about the shared
# Qdrant — stop it gracefully IF no OTHER dataset's eval is still using it, else
# leave it running. These flags override that auto-decision:
#   --stop-qdrant : I definitely want Qdrant stopped. Still passes the safety
#                   guard (refused, non-zero exit, if another eval is running) —
#                   unlike the silent default, this REPORTS + FAILS when blocked.
#   --all         : legacy alias of --stop-qdrant (stop session + dashboard + Qdrant).
#   --force       : override the "other evals still running" guard when stopping Qdrant.
#   --keep-qdrant : never auto-stop Qdrant (just stop this dataset's session +
#                   dashboard), even if no other eval is running. Wins over the
#                   smart default; if combined with --stop-qdrant it wins too
#                   (safer) and prints a conflict warning.
STOP_QDRANT=""
STOP_ALL=""
FORCE=""
KEEP_QDRANT=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        --dataset)
            DATASET="$2"
            shift 2
            ;;
        --item)
            ITEM="$2"
            shift 2
            ;;
        --traj-dirname)
            TRAJ_DIRNAME="$2"
            shift 2
            ;;
        --config-overlay)
            CONFIG_OVERLAY="$2"
            shift 2
            ;;
        --random)
            RANDOM_ORDER="true"
            shift
            ;;
        --reset)
            RESET="true"
            shift
            ;;
        --reset-all)
            RESET_ALL="true"
            shift
            ;;
        --stop-qdrant)
            STOP_QDRANT="true"
            shift
            ;;
        --all)
            STOP_ALL="true"
            shift
            ;;
        --force)
            FORCE="true"
            shift
            ;;
        --keep-qdrant)
            KEEP_QDRANT="true"
            shift
            ;;
        --resume)
            RESUME="true"
            shift
            ;;
        --refresh)
            REFRESH="true"
            shift
            ;;
        --yes|-y)
            ASSUME_YES="true"
            shift
            ;;
        *)
            ACTION="$1"
            shift
            ;;
    esac
done

ACTION="${ACTION:-start}"

# Resolve the dashboard port AND the tmux session name for THIS dataset in ONE
# python call (both live in the dataset's patch config.yaml). Order per field:
#   port:    DASHBOARD_PORT env > patch dashboard_port > 9001 fallback.
#   session: OURO_TMUX_SESSION env > patch tmux_session > ouroboros-eval fallback.
# Each dataset thus gets its OWN window/port + OWN session without hardcoding it
# per launch. Output is two lines: "<port>\n<session>".
_DS_FOR_PORT="${DATASET:-lifelong}"
_RESOLVED="$(cd "$SCRIPT_DIR/.." && PYTHONPATH="$(pwd):$(pwd)/patch" python - "$_DS_FOR_PORT" <<'PYEOF' 2>/dev/null
import sys
try:
    from ouroboros.core import patch as _p
    from ouroboros.core.config import get_settings
    ds = sys.argv[1]
    cfg = get_settings().datasets.get(ds)
    name = getattr(cfg, "patch", "") if cfg is not None else ""
    port = 0
    session = ""
    if name:
        info = _p.activate_patch(name)
        port = _p.dashboard_port() or 0
        session = _p.tmux_session() or ""
    print(port)
    print(session)
except Exception:
    print(0)
    print("")
PYEOF
)"
_RESOLVED_PORT="$(echo "$_RESOLVED" | sed -n '1p')"
_RESOLVED_SESSION="$(echo "$_RESOLVED" | sed -n '2p')"

# Dashboard port: env var pins it; else use the patch-resolved port if any.
if [ -z "$DASHBOARD_PORT_ENV" ]; then
    if [ -n "$_RESOLVED_PORT" ] && [ "$_RESOLVED_PORT" != "0" ]; then
        DASHBOARD_PORT="$_RESOLVED_PORT"
        echo "Dashboard port for dataset '${_DS_FOR_PORT}' resolved to ${DASHBOARD_PORT} (from patch config.yaml)."
    fi
fi

# tmux session: OURO_TMUX_SESSION env var wins; else the patch-declared session;
# else the historical default 'ouroboros-eval'. Every case below uses SESSION.
RESOLVED_TMUX_SESSION="ouroboros-eval"
if [ -n "$_RESOLVED_SESSION" ]; then
    RESOLVED_TMUX_SESSION="$_RESOLVED_SESSION"
    echo "Eval tmux session for dataset '${_DS_FOR_PORT}' resolved to '${RESOLVED_TMUX_SESSION}' (from patch config.yaml)."
fi
SESSION="${OURO_TMUX_SESSION:-$RESOLVED_TMUX_SESSION}"
# PID/log files are keyed by PORT so multiple dashboard instances (one per
# dataset, each on its own port + OURO_DASHBOARD_DATASET) can coexist without
# stop/start of one clobbering another's sidecar files. A dashboard instance is
# uniquely identified by the port it binds, so the port is the natural key.
DASHBOARD_PID_FILE="${RUN_DIR}/dashboard_${DASHBOARD_PORT}.pid"
DASHBOARD_LOG_FILE="${RUN_DIR}/dashboard_${DASHBOARD_PORT}.log"

# --refresh: clear the dashboard's task view (results/log/) WITHOUT touching any
# evolving assets (.sea/, Qdrant) or the on-disk trajectories. It only removes
# the navigation index + per-task replay snapshots the dashboard reads, so the
# task grid comes up empty. Distinct from --reset (which wipes memories/tools/
# skills). Runs before any action so `start`/`check`/`chat` see a clean board.
if [ "$REFRESH" = "true" ]; then
    LOG_DIR="${SCRIPT_DIR}/../results/log"
    # The task grid is now PER-DATASET (results/log/<dataset>/), so --refresh
    # clears only THIS dataset's index + snapshots, leaving other datasets'
    # grids intact. The global ouroboros_state.json (cross-dataset "last run"
    # pointer) is also cleared so a stale dataset isn't resolved after refresh.
    REFRESH_DATASET="${DATASET:-lifelong}"
    DS_LOG_DIR="${LOG_DIR}/${REFRESH_DATASET}"
    if [ -d "$DS_LOG_DIR" ]; then
        rm -f "${DS_LOG_DIR}/ouroboros_index.json"
        rm -rf "${DS_LOG_DIR}/tasks"
        echo "Refreshed dashboard: cleared ${DS_LOG_DIR} (dataset '${REFRESH_DATASET}' index + task snapshots)."
    else
        echo "Refresh: ${DS_LOG_DIR} does not exist yet; nothing to clear for dataset '${REFRESH_DATASET}'."
    fi
    # Also clear any legacy GLOBAL index/tasks (pre-migration leftovers) + the
    # global state pointer.
    rm -f "${LOG_DIR}/ouroboros_index.json" "${LOG_DIR}/ouroboros_state.json" 2>/dev/null
    rm -rf "${LOG_DIR}/tasks" 2>/dev/null
fi

# Ensure the qdrant binary exists; auto-download the pinned release if missing.
# This box is a k8s pod (no docker), so we run the official static binary. It is
# installed onto the PERSISTENT disk ($QDRANT_PERSIST_BIN) so a pod reboot doesn't
# wipe it and force a re-download; only a genuinely fresh disk triggers a fetch.
ensure_qdrant_binary() {
    if command -v "$QDRANT_BIN" >/dev/null 2>&1; then
        return 0
    fi
    local arch tarball url tmp dest
    arch="$(uname -m)"
    if [ "$arch" != "x86_64" ]; then
        echo "ERROR: auto-install only supports x86_64 (got '$arch'). Install qdrant manually." >&2
        exit 1
    fi
    tarball="qdrant-x86_64-unknown-linux-musl.tar.gz"
    url="https://github.com/qdrant/qdrant/releases/download/${QDRANT_VERSION}/${tarball}"
    tmp="$(mktemp -d)"
    echo "qdrant binary not found — downloading ${QDRANT_VERSION} from GitHub..."
    if ! curl -sL -o "${tmp}/q.tar.gz" "$url"; then
        echo "ERROR: download failed: $url" >&2
        rm -rf "$tmp"; exit 1
    fi
    tar xzf "${tmp}/q.tar.gz" -C "$tmp" || { echo "ERROR: extract failed" >&2; rm -rf "$tmp"; exit 1; }
    # Install to the PERSISTENT disk so it survives pod reboots (no re-download
    # next crash). This is the whole point — /usr/local/bin would be wiped.
    mkdir -p "$(dirname "$QDRANT_PERSIST_BIN")"
    install -m 0755 "${tmp}/qdrant" "$QDRANT_PERSIST_BIN"
    QDRANT_BIN="$QDRANT_PERSIST_BIN"
    dest="$QDRANT_PERSIST_BIN"
    rm -rf "$tmp"
    echo "Installed qdrant -> ${dest} ($("$QDRANT_BIN" --version 2>/dev/null | head -1))"
}

# Start the Qdrant server PROCESS (binary) on QDRANT_PORT, persistent via
# setsid+nohup. Idempotent: if a healthy server already answers /healthz we
# reuse it. Waits until /healthz passes (or times out) so the eval never races
# a not-yet-ready server. Storage lives under .sea/qdrant_server/.
start_qdrant_server() {
    # Already healthy? reuse.
    if curl -s --max-time 2 "http://localhost:${QDRANT_PORT}/healthz" 2>/dev/null | grep -q "healthz check passed"; then
        echo "Qdrant server already running and healthy on port ${QDRANT_PORT}."
        return 0
    fi
    if ! command -v "$QDRANT_BIN" >/dev/null 2>&1; then
        ensure_qdrant_binary
    fi
    mkdir -p "$QDRANT_STORAGE_DIR"
    mkdir -p "$QDRANT_SNAPSHOTS_DIR"
    echo "Starting Qdrant server (binary) on port ${QDRANT_PORT}..."
    ( QDRANT__STORAGE__STORAGE_PATH="$(cd "$QDRANT_STORAGE_DIR" && pwd)/storage" \
      QDRANT__STORAGE__SNAPSHOTS_PATH="$(cd "$QDRANT_SNAPSHOTS_DIR" && pwd)" \
      QDRANT__SERVICE__HTTP_PORT="${QDRANT_PORT}" \
      QDRANT__SERVICE__GRPC_PORT="${QDRANT_GRPC_PORT}" \
      setsid nohup "$QDRANT_BIN" > "$QDRANT_LOG_FILE" 2>&1 & echo $! > "$QDRANT_PID_FILE" )
    # Persisted collections can take over 30s to recover after a host restart.
    for _ in $(seq 1 240); do
        sleep 0.5
        if curl -s --max-time 2 "http://localhost:${QDRANT_PORT}/healthz" 2>/dev/null | grep -q "healthz check passed"; then
            echo "Qdrant server healthy (pid $(cat "$QDRANT_PID_FILE" 2>/dev/null))."
            return 0
        fi
    done
    echo "ERROR: Qdrant server did not become healthy in time. Log tail:" >&2
    tail -15 "$QDRANT_LOG_FILE" >&2 || true
    exit 1
}

# Snapshot every existing collection BEFORE stopping the server, so a stop can
# never again leave us without a recent backup (the gridstore corruption
# happened because a hard kill skipped flush; a snapshot is a consistent on-disk
# copy Qdrant writes under storage/snapshots/). Uses only the REST API via curl
# (no new deps). Snapshot failures are non-fatal: warn and continue the stop.
snapshot_all_collections() {
    local base="http://localhost:${QDRANT_PORT}"
    # Server must be up to snapshot; if it's already down there's nothing to do.
    if ! curl -s --max-time 3 "${base}/healthz" 2>/dev/null | grep -q "healthz check passed"; then
        echo "Snapshot: Qdrant not responding on port ${QDRANT_PORT}; skipping pre-stop snapshot."
        return 0
    fi
    echo "Snapshotting all collections before stop (backup)..."
    # GET /collections -> {"result":{"collections":[{"name":"..."}]}}. Parse names
    # with python (already have the env) to avoid a jq dependency.
    local names
    names="$(curl -s --max-time 10 "${base}/collections" 2>/dev/null | python -c '
import sys, json
try:
    d = json.load(sys.stdin)
    for c in d.get("result", {}).get("collections", []):
        n = c.get("name")
        if n:
            print(n)
except Exception:
    pass
' 2>/dev/null)"
    if [ -z "$names" ]; then
        echo "Snapshot: no collections found (or list failed); nothing to snapshot."
        return 0
    fi
    local col ok http
    while IFS= read -r col; do
        [ -z "$col" ] && continue
        # POST /collections/<name>/snapshots creates a named snapshot and blocks
        # until written. Give it a generous timeout for large collections.
        http="$(curl -s -o /dev/null -w '%{http_code}' --max-time 120 \
            -X POST "${base}/collections/${col}/snapshots" 2>/dev/null)"
        if [ "$http" = "200" ]; then
            echo "  snapshot OK: ${col}"
        else
            echo "  WARNING: snapshot FAILED for '${col}' (HTTP ${http:-none}); continuing stop anyway." >&2
        fi
    done <<< "$names"
}

# Gracefully stop a single Qdrant PID: SIGTERM, then POLL until it exits (so it
# finishes flushing to disk), and only SIGKILL as a last resort after timeout.
# This is the fix for the hard-kill corruption: no more skipping the flush.
_graceful_kill_pid() {
    local pid="$1" ; local label="${2:-Qdrant server}"
    if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
        return 0
    fi
    echo "Sending SIGTERM to ${label} (pid ${pid}); waiting for graceful shutdown (flush to disk)..."
    kill "$pid" 2>/dev/null || true
    # Wait up to ~60s (120 * 0.5s), checking twice a second.
    local i
    for i in $(seq 1 120); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "  ${label} (pid ${pid}) exited cleanly after graceful shutdown."
            return 0
        fi
        sleep 0.5
    done
    echo "  WARNING: ${label} (pid ${pid}) did not exit within 60s of SIGTERM." >&2
    echo "  Escalating to SIGKILL as a last resort — storage may be left in an INCONSISTENT state!" >&2
    kill -9 "$pid" 2>/dev/null || true
    sleep 1
    return 0
}

# Stop the Qdrant server GRACEFULLY (by recorded PID, then any port listener).
# Order: (1) pre-stop snapshot of every collection, (2) SIGTERM + wait-for-exit,
# (3) SIGKILL only if it refuses to die. Callers must have already passed the
# "no other evals running" safety guard before invoking this.
stop_qdrant_server() {
    # 1) Back up first — a consistent snapshot before we touch the process.
    snapshot_all_collections

    # 2) Graceful stop of the recorded PID.
    if [ -f "$QDRANT_PID_FILE" ]; then
        QPID="$(cat "$QDRANT_PID_FILE" 2>/dev/null)"
        _graceful_kill_pid "$QPID" "Qdrant server"
        rm -f "$QDRANT_PID_FILE"
    fi

    # 3) Fallback: gracefully stop anything still listening on the port (e.g. a
    #    server started without writing the PID file). Same TERM->wait->KILL path
    #    per pid — never a blind `xargs kill` that skips the flush wait.
    PORT_PIDS="$(lsof -ti:${QDRANT_PORT} 2>/dev/null)"
    if [ -n "$PORT_PIDS" ]; then
        local ppid
        while IFS= read -r ppid; do
            [ -z "$ppid" ] && continue
            _graceful_kill_pid "$ppid" "Qdrant listener on port ${QDRANT_PORT}"
        done <<< "$PORT_PIDS"
    fi
}

# Detect eval activity that belongs to OTHER datasets (i.e. NOT the one we are
# currently stopping). Prints a human-readable, one-line-per-item description of
# whatever it finds on stdout; prints NOTHING (empty output) when no other eval
# is running. This is the single source of truth reused by BOTH the smart-default
# auto-decision and the explicit --stop-qdrant safety guard, so they can never
# disagree about "is anyone else using the shared Qdrant?".
#
# Two independent signals, both carefully SELF-EXCLUDED so this dataset's own
# eval (whose session we may have JUST killed, and whose python worker might
# still be in the middle of dying) is never mistaken for "someone else":
#   1. run_eval.py processes whose cmdline does NOT reference OUR --dataset. We
#      inspect the full cmdline via `pgrep -af` and drop the ones that mention
#      our own dataset name (both the plain `--dataset X` form of the python
#      worker and the backslash-escaped `--dataset\ X` form of the tmux wrapper
#      are covered by a whole-word match on the dataset name).
#   2. other `^ouroboros*` tmux sessions, excluding THIS dataset's own $SESSION.
detect_other_evals() {
    local self_ds="${DATASET:-lifelong}"
    local found=""
    # (1) run_eval.py workers/wrappers that are NOT ours. `pgrep -af` prints
    #     "<pid> <full cmdline>"; grep -vw drops lines mentioning our dataset as
    #     a whole word (so our own still-dying worker is excluded, but another
    #     dataset's eval — which names its own dataset — is kept).
    local other_eval_lines
    other_eval_lines="$(pgrep -af "run_eval.py" 2>/dev/null | grep -vw -- "$self_ds")"
    if [ -n "$other_eval_lines" ]; then
        found="run_eval.py process(es) for other dataset(s):"$'\n'"$(echo "$other_eval_lines" | sed 's/^/      /')"
    fi
    # (2) any OTHER ouroboros-* eval tmux session besides the one we're stopping.
    local other_sessions
    other_sessions="$(tmux list-sessions -F '#{session_name}' 2>/dev/null \
        | grep -E '^ouroboros' | grep -vx "$SESSION" | tr '\n' ' ')"
    if [ -n "$(echo "$other_sessions" | tr -d ' ')" ]; then
        found="${found:+$found$'\n'}    other eval tmux session(s): ${other_sessions}"
    fi
    [ -n "$found" ] && printf '%s\n' "$found"
}

# Safety guard: refuse to stop the SHARED Qdrant server while OTHER evals may
# still be reading/writing it. Stopping it out from under a live eval corrupts
# memory reads/writes (exactly the class of incident that motivated this).
# Delegates the "is anyone else running?" decision to detect_other_evals (which
# already self-excludes THIS dataset). Returns 0 (safe to stop) or 1 (blocked).
# --force bypasses this. NOTE: this guard is used by the EXPLICIT --stop-qdrant
# path, where being blocked is a hard error (message + non-zero exit). The smart
# default calls detect_other_evals directly and simply LEAVES Qdrant up silently
# instead of erroring — that behavioural difference is intentional (see stop)).
guard_qdrant_stop_safe() {
    if [ "$FORCE" = "true" ]; then
        echo "WARNING: --force given — skipping the 'other evals running' safety check." >&2
        return 0
    fi
    local running
    running="$(detect_other_evals)"
    if [ -n "$running" ]; then
        echo "" >&2
        echo "REFUSING to stop the shared Qdrant server: other eval activity detected." >&2
        echo "$running" >&2
        echo "  Stopping Qdrant now would break those evals' memory read/write and can" >&2
        echo "  corrupt the on-disk store (this is exactly the incident we're guarding" >&2
        echo "  against). Qdrant is a GLOBAL shared service across all datasets." >&2
        echo "  If you REALLY intend to stop it anyway, re-run with --force." >&2
        return 1
    fi
    return 0
}

# Start the dashboard HTTP server (persistent: survives terminal close / SSH
# disconnect via setsid+nohup). Always FREES the port first (kills any stale
# listener — e.g. an old `python -m http.server` that doesn't serve /api/ —
# then starts a fresh server.py), so a leftover process can never shadow the
# correct API backend. Shared by both `start` and `check`.
start_dashboard() {
    if [ ! -d "$DASHBOARD_DIR" ]; then
        return 0
    fi
    mkdir -p "$(dirname "$DASHBOARD_PID_FILE")"

    # Release the port: kill the recorded PID (if any) AND anything still
    # listening on the dashboard port, so we never reuse a stale/wrong server.
    if [ -f "$DASHBOARD_PID_FILE" ]; then
        OLD_PID="$(cat "$DASHBOARD_PID_FILE" 2>/dev/null)"
        if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
            kill "$OLD_PID" 2>/dev/null
        fi
        rm -f "$DASHBOARD_PID_FILE"
    fi
    PORT_PIDS="$(lsof -ti:${DASHBOARD_PORT} 2>/dev/null)"
    if [ -n "$PORT_PIDS" ]; then
        echo "Releasing port ${DASHBOARD_PORT} (killing stale listener: $(echo "$PORT_PIDS" | tr '\n' ' '))..."
        echo "$PORT_PIDS" | xargs kill 2>/dev/null || true
        # Give the OS a moment to free the socket before rebinding.
        for _ in 1 2 3 4 5; do
            sleep 0.4
            [ -z "$(lsof -ti:${DASHBOARD_PORT} 2>/dev/null)" ] && break
        done
        # Last resort: force-kill anything still clinging to the port.
        STILL="$(lsof -ti:${DASHBOARD_PORT} 2>/dev/null)"
        if [ -n "$STILL" ]; then
            echo "$STILL" | xargs kill -9 2>/dev/null || true
            sleep 0.5
        fi
    fi

    # Pin the dashboard to a dataset via OURO_DASHBOARD_DATASET. This is the
    # AUTHORITATIVE source the dashboard uses to pick which per-dataset asset
    # pool (.sea/<dataset>/ + sea_memories_<dataset>) to show, so it no longer
    # depends on results/log/ouroboros_state.json — which --refresh deletes. Without
    # this, a --refresh would leave the dashboard unable to resolve the dataset
    # and it would show an empty (legacy) memory pool. Default to 'lifelong' when
    # no --dataset was given (matches the eval/check defaults).
    DASHBOARD_DATASET="${DATASET:-lifelong}"
    echo "Starting dashboard server on port ${DASHBOARD_PORT} (dataset=${DASHBOARD_DATASET})..."
    ( cd "$DASHBOARD_ROOT" && OURO_DASHBOARD_DATASET="${DASHBOARD_DATASET}" setsid nohup python code/ouroboros-framework/dashboard/server.py --port ${DASHBOARD_PORT} \
        > "$DASHBOARD_LOG_FILE" 2>&1 & echo $! > "$DASHBOARD_PID_FILE" )
    disown 2>/dev/null || true
    DASHBOARD_PID="$(cat "$DASHBOARD_PID_FILE" 2>/dev/null)"
    echo "Dashboard PID: ${DASHBOARD_PID} (log: ${DASHBOARD_LOG_FILE})"
    # Readiness gate (mirrors start_qdrant_server's health wait). Without it the
    # script "succeeds" even when uvicorn failed to bind the port (e.g. the prior
    # instance was still releasing it, or import crashed) — the root cause of the
    # "sometimes works, sometimes not" flakiness. Poll a cheap API endpoint and
    # bail loudly (with the log tail) if the process dies or never comes up.
    _dash_ready=""
    for _ in $(seq 1 60); do
        if [ -n "$DASHBOARD_PID" ] && ! kill -0 "$DASHBOARD_PID" 2>/dev/null; then
            break   # process already exited — report the failure below
        fi
        # Match the JSON shape /api/dataset returns ({"dataset": ...}) so a
        # foreign listener squatting the port can't be mistaken for "ready".
        if curl -s --max-time 2 "http://localhost:${DASHBOARD_PORT}/api/dataset" 2>/dev/null | grep -q '"dataset"'; then
            _dash_ready="yes"; break
        fi
        sleep 0.5
    done
    if [ "$_dash_ready" = "yes" ]; then
        echo "Dashboard: http://localhost:${DASHBOARD_PORT}/code/ouroboros-framework/dashboard/"
    else
        echo "ERROR: dashboard did not become ready on port ${DASHBOARD_PORT}. Log tail:" >&2
        tail -20 "$DASHBOARD_LOG_FILE" >&2 || true
    fi
}

case "$ACTION" in
    qdrant)
        # Start only the shared vector store for external eval drivers.
        start_qdrant_server
        ;;
    start)
        # Start the Qdrant server process (binary) and wait until healthy, so
        # the eval + dashboard can share it concurrently. Replaces the old
        # Docker container (this box has no docker daemon).
        start_qdrant_server

        # Start dashboard HTTP server (persistent: survives terminal close / SSH disconnect)
        start_dashboard

        # Run eval. `start` ALWAYS runs the eval; --limit is an optional
        # narrowing (omit it to run ALL cases — run_eval.py defaults --limit to
        # None = all). --item narrows to specific case ids (overrides --limit).
        # Use `check` / `status` for dashboard-only, no-eval flows.
        echo ""
        if [ -n "$ITEM" ]; then
            echo "Running eval on specific item(s)=[$ITEM] reset=$RESET ..."
        elif [ -n "$LIMIT" ]; then
            echo "Running eval with limit=$LIMIT random=$RANDOM_ORDER reset=$RESET resume=$RESUME ..."
        else
            echo "Running eval on ALL cases (no --limit) random=$RANDOM_ORDER reset=$RESET resume=$RESUME ..."
        fi
        EVAL_ARGS=(--dataset "${DATASET:-lifelong}")
        if [ -n "$ITEM" ]; then
            EVAL_ARGS+=(--item "$ITEM")
        fi
        if [ -n "$TRAJ_DIRNAME" ]; then
            EVAL_ARGS+=(--traj-dirname "$TRAJ_DIRNAME")
        fi
        if [ -n "$CONFIG_OVERLAY" ]; then
            EVAL_ARGS+=(--config-overlay "$CONFIG_OVERLAY")
        fi
        if [ -n "$LIMIT" ]; then
            EVAL_ARGS+=(--limit "$LIMIT")
        fi
        if [ "$RANDOM_ORDER" = "true" ]; then
            EVAL_ARGS+=(--random)
        fi
        if [ "$RESET" = "true" ]; then
            EVAL_ARGS+=(--reset)
        fi
        if [ "$RESET_ALL" = "true" ]; then
            EVAL_ARGS+=(--reset-all)
        fi
        if [ "$RESUME" = "true" ]; then
            EVAL_ARGS+=(--resume)
        fi
        if [ "$ASSUME_YES" = "true" ]; then
            EVAL_ARGS+=(--yes)
        fi
        # Run eval inside a detached tmux session so it survives SSH
        # disconnect / terminal close and can be re-attached to watch live.
        # SESSION was resolved globally above (env > patch tmux_session > default).
        if tmux has-session -t "$SESSION" 2>/dev/null; then
            echo "ERROR: tmux session '$SESSION' already exists (an eval may be running)." >&2
            echo "  Watch it:   tmux attach -t $SESSION" >&2
            echo "  Kill it:    tmux kill-session -t $SESSION" >&2
            echo "  (override the name with OURO_TMUX_SESSION=...)" >&2
            exit 1
        fi
        # run_eval.py reads relative paths (e.g. .sea/qdrant_server storage from
        # config) against the CWD, so the session must cd to the framework root
        # (SCRIPT_DIR/..), NOT scripts/. Resolve it to an absolute path.
        FRAMEWORK_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
        EVAL_CMD="cd $(printf '%q' "$FRAMEWORK_ROOT") && python scripts/run_eval.py"
        for _arg in "${EVAL_ARGS[@]}"; do
            EVAL_CMD+=" $(printf '%q' "$_arg")"
        done
        # __TMUX_TAIL__
        # The tmux shell starts fresh (no conda env), so re-activate `ouroboros`
        # inside the session before running. Keep the pane alive on exit
        # (remain-on-exit) so a crash/finish leaves the logs visible.
        CONDA_SH="${_CONDA_BASE}/etc/profile.d/conda.sh"
        INNER="source $(printf '%q' "$CONDA_SH") && conda activate ouroboros && ${EVAL_CMD}"
        tmux new-session -d -s "$SESSION" "bash -lc $(printf '%q' "$INNER")"
        tmux set-option -t "$SESSION" remain-on-exit on 2>/dev/null || true
        echo ""
        echo "Eval launched in tmux session '$SESSION'."
        echo "  Watch live:  tmux attach -t $SESSION   (detach: Ctrl-b then d)"
        echo "  Status:      tmux ls"
        echo "  Stop eval:   tmux kill-session -t $SESSION"
        # Auto-attach when run interactively; in a non-interactive/CI shell just
        # leave it running detached.
        if [ -t 1 ]; then
            tmux attach -t "$SESSION"
        fi
        ;;

    check)
        # View-only: bring up the dashboard and rebuild its History from every
        # persisted trajectory on disk so past runs are listable + replayable.
        # The Qdrant server is started too (read-only use) so the dashboard can
        # show the live memory pool; no eval, no asset mutation.
        start_qdrant_server
        start_dashboard
        echo ""
        echo "Rebuilding dashboard state from persisted trajectories (no eval)..."
        python "${SCRIPT_DIR}/run_eval.py" --dataset "${DATASET:-lifelong}" --check
        ;;

    chat)
        # Interactive mode: bring up Qdrant + the dashboard server, then STOP.
        # No eval is launched here — tasks are started from the dashboard's "新任务"
        # dialog, which POSTs /api/chat and the server drives Worker.run()
        # in-process (the ChatRunner builds the shared Ouroboros runtime lazily on the
        # first message). The task's trajectory + evolving assets render through
        # the SAME dashboard view as eval runs. This is the "online demo"
        # entrypoint: no dataset, no py-file run.
        start_qdrant_server
        start_dashboard
        echo ""
        echo "Chat mode ready (no eval launched; tasks come from the dashboard)."
        echo "  Dashboard (opens on the task input — the home screen):"
        echo "    http://localhost:${DASHBOARD_PORT}/code/ouroboros-framework/dashboard/"
        echo "  Config:  http://localhost:${DASHBOARD_PORT}/code/ouroboros-framework/dashboard/ouroboros_architecture.html"
        echo ""
        echo "  The first task builds the shared runtime (loads the embedding"
        echo "  model + registers seed assets) — give it a few seconds."
        ;;

    stop)
        # Stop always kills THIS dataset's tmux session + its dashboard. What
        # happens to the SHARED Qdrant server (one global process; collections
        # are isolated by name but the process is not) depends on the flags:
        #
        #   default (no flag)   -> SMART: after killing this dataset's session,
        #                          auto-detect whether ANY OTHER dataset's eval is
        #                          still using Qdrant. None left  -> gracefully stop
        #                          Qdrant (snapshot -> SIGTERM -> wait -> KILL). Others
        #                          still running -> LEAVE Qdrant up, print who, exit 0.
        #   --stop-qdrant/--all -> EXPLICIT "stop Qdrant". Same graceful stop, but
        #                          if another eval is running it is REFUSED with an
        #                          error + NON-ZERO exit (not silently left up like
        #                          the default). Bypass the refusal with --force.
        #                          --all == legacy alias of --stop-qdrant.
        #   --keep-qdrant       -> never stop Qdrant (session + dashboard only),
        #                          even if nobody else is using it. Overrides both
        #                          the smart default AND --stop-qdrant (safer wins).
        #
        # Net: default and --stop-qdrant behave IDENTICALLY when no other eval is
        # running (both stop Qdrant). They only differ when others ARE running:
        # default is quiet-and-keep (exit 0), --stop-qdrant is refuse-and-fail
        # (exit 1) unless --force.
        EXPLICIT_STOP_QDRANT=""
        if [ "$STOP_QDRANT" = "true" ] || [ "$STOP_ALL" = "true" ]; then
            EXPLICIT_STOP_QDRANT="true"
        fi
        # --keep-qdrant is the strongest signal: it always wins. Warn on conflict
        # so an operator who typed both flags understands why Qdrant stayed up.
        if [ "$KEEP_QDRANT" = "true" ] && [ "$EXPLICIT_STOP_QDRANT" = "true" ]; then
            echo "NOTE: both --keep-qdrant and --stop-qdrant/--all given; --keep-qdrant wins (Qdrant left running)." >&2
            EXPLICIT_STOP_QDRANT=""
        fi

        # Stop the eval tmux session if present (SESSION resolved globally above,
        # so `stop --dataset lifelong` kills the lifelong session, etc.).
        if tmux has-session -t "$SESSION" 2>/dev/null; then
            tmux kill-session -t "$SESSION" 2>/dev/null \
                && echo "Killed eval tmux session '$SESSION'."
        else
            echo "No eval tmux session '$SESSION' to stop."
        fi

        # Stop THIS dataset's dashboard server too
        echo "Stopping dashboard server..."
        STOPPED=""
        if [ -f "$DASHBOARD_PID_FILE" ]; then
            DPID="$(cat "$DASHBOARD_PID_FILE" 2>/dev/null)"
            if [ -n "$DPID" ] && kill -0 "$DPID" 2>/dev/null; then
                kill "$DPID" 2>/dev/null && STOPPED="yes"
            fi
            rm -f "$DASHBOARD_PID_FILE"
        fi
        # Fallback: kill whatever still listens on the port
        PORT_PID="$(lsof -ti:${DASHBOARD_PORT} 2>/dev/null)"
        if [ -n "$PORT_PID" ]; then
            echo "$PORT_PID" | xargs kill 2>/dev/null && STOPPED="yes"
        fi
        if [ -n "$STOPPED" ]; then
            echo "Dashboard server stopped."
        else
            echo "Dashboard server was not running."
        fi

        # Shared Qdrant server decision.
        echo ""
        if [ "$KEEP_QDRANT" = "true" ]; then
            # (A) Explicit opt-out: never auto-stop, even if nobody else is using it.
            echo "NOTE: --keep-qdrant given; shared Qdrant server LEFT RUNNING on purpose."
            echo "      (session + dashboard for dataset '${DATASET:-lifelong}' were stopped.)"
        elif [ "$EXPLICIT_STOP_QDRANT" = "true" ]; then
            # (B) Explicit --stop-qdrant/--all: stop it, but REFUSE (error + exit 1)
            #     if another eval is running, unless --force. This is the loud path.
            if guard_qdrant_stop_safe; then
                echo "Stopping shared Qdrant server (graceful: snapshot -> SIGTERM -> wait -> KILL if needed)..."
                stop_qdrant_server
                echo "Qdrant stopped."
            else
                echo "Qdrant server LEFT RUNNING (safety guard). See warning above." >&2
                exit 1
            fi
        else
            # (C) Smart default: auto-decide by whether any OTHER dataset's eval is
            #     still using the shared Qdrant. detect_other_evals self-excludes
            #     THIS dataset (its session was just killed / its worker may still
            #     be dying), so we only react to genuinely OTHER evals.
            _others="$(detect_other_evals)"
            if [ -z "$_others" ]; then
                echo "No other eval detected using the shared Qdrant — auto-stopping it gracefully"
                echo "(pre-stop snapshot -> SIGTERM -> wait for flush -> KILL only if it hangs)..."
                stop_qdrant_server
                echo "Shared Qdrant server stopped (auto: nobody else was using it; snapshot taken first)."
            else
                echo "Other eval activity detected — LEAVING the shared Qdrant server running:"
                echo "$_others"
                echo "  Qdrant is a GLOBAL shared service; stopping it now could corrupt those"
                echo "  evals' memory read/write. Session + dashboard for '${DATASET:-lifelong}' were stopped."
                echo "  To force-stop Qdrant anyway: re-run with --stop-qdrant --force."
            fi
        fi
        ;;

    status)
        if curl -s --max-time 2 "http://localhost:${QDRANT_PORT}/healthz" 2>/dev/null | grep -q "healthz check passed"; then
            QPID="$(cat "$QDRANT_PID_FILE" 2>/dev/null)"
            echo "Qdrant server is running (pid ${QPID:-?}) on http://localhost:${QDRANT_PORT}."
        else
            echo "Qdrant server is not running."
        fi

        # Dashboard status
        DASH_PID="$(lsof -ti:${DASHBOARD_PORT} 2>/dev/null | head -n1)"
        if [ -n "$DASH_PID" ]; then
            echo "Dashboard is running (PID ${DASH_PID}): http://localhost:${DASHBOARD_PORT}/code/ouroboros-framework/dashboard/"
        else
            echo "Dashboard is not running."
        fi

        # Eval tmux session status (SESSION resolved globally above, so
        # `status --dataset lifelong` reports the lifelong session, etc.).
        if tmux has-session -t "$SESSION" 2>/dev/null; then
            echo "Eval session '$SESSION' is alive (attach: tmux attach -t $SESSION)."
        else
            echo "No eval tmux session ('$SESSION')."
        fi
        ;;

    *)
        echo "Usage: $0 {start|qdrant|chat|check|stop|status} [--limit N] [--random] [--reset] [--reset-all] [--refresh] [--resume] [--yes] [--item IDS] [--dataset NAME] [--traj-dirname DIR] [--config-overlay FILE] [--stop-qdrant] [--all] [--force] [--keep-qdrant]"
        exit 1
        ;;
esac
