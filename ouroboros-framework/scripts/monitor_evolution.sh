#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "${HERE}/.." && pwd)"
exec bash "${FRAMEWORK}/patch/skills_patch/monitor_evolution.sh" "$@"
