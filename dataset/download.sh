#!/usr/bin/env bash
# Fetch the benchmark data that is too large to keep in this repository.
#
#   bash dataset/download.sh                # everything below
#   bash dataset/download.sh skillsbench    # one part: skillsbench | skillflow | scienceworld | appworld
#
# Each part is skipped when its files are already in place.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

SKILLSBENCH_URL="https://github.com/benchflow-ai/skillsbench.git"
SKILLSBENCH_REV="bf3793e9ec20e9682e6f18dbf4de3c69163dc9c7"
SKILLFLOW_HF="zhang-ziao/SkillFlow-Task"
SKILLFLOW_REV="ecaadb0e25d5d5cfd87bd86d81e77b4abe3a00bc"
SKILLFLOW_LARGE=(
  cross-quarter-reconciliation
  deduped-alert-pack
  existing-brief-refresh
  issuer-ownership-rollup
  manager-pair-issuer-grid
)

# SkillsBench task packages (about 640 MB) -> dataset/skillsbench/tasks
skillsbench() {
  local dst="$HERE/skillsbench"
  if [ -d "$dst/tasks" ]; then
    echo "skillsbench: $dst/tasks already exists, skipping"
    return
  fi
  git init -q "$dst"
  git -C "$dst" remote add origin "$SKILLSBENCH_URL"
  git -C "$dst" sparse-checkout set tasks
  git -C "$dst" fetch -q --depth 1 --filter=blob:none origin "$SKILLSBENCH_REV"
  git -C "$dst" checkout -q FETCH_HEAD
  echo "skillsbench: $(find "$dst/tasks" -mindepth 1 -maxdepth 1 -type d | wc -l) tasks in $dst/tasks"
}

# The five 2025-q3 13F tables of SkillFlow (about 1.6 GB); the rest of SkillFlow is in the repo.
skillflow() {
  local base="SEC-13F-Financial-Analysis"
  local t f
  for t in "${SKILLFLOW_LARGE[@]}"; do
    f="$HERE/skillflow/_hf/test_tasks/$base/$t/environment/2025-q3/INFOTABLE.tsv"
    if [ -s "$f" ]; then continue; fi
    mkdir -p "$(dirname "$f")"
    echo "skillflow: $t"
    curl -fL --retry 3 -o "$f.part" \
      "https://huggingface.co/datasets/$SKILLFLOW_HF/resolve/$SKILLFLOW_REV/test_tasks/$base/$t/environment/2025-q3/INFOTABLE.tsv"
    mv "$f.part" "$f"
  done
  echo "skillflow: 2025-q3 tables in place"
}

# ScienceWorld gold paths: unpack the zip kept in the repo (463 MB unpacked).
scienceworld() {
  local d="$REPO/ouroboros-framework/patch/scienceworld_patch/dataset"
  if [ -s "$d/goldpaths-all.json" ]; then
    echo "scienceworld: goldpaths-all.json already exists, skipping"
    return
  fi
  unzip -p "$d/goldpaths-all.zip" > "$d/goldpaths-all.json.part"
  mv "$d/goldpaths-all.json.part" "$d/goldpaths-all.json"
  echo "scienceworld: unpacked $d/goldpaths-all.json"
}

# AppWorld data, through the official CLI -> dataset/appworld/data
appworld() {
  if [ -d "$HERE/appworld/data/tasks" ]; then
    echo "appworld: $HERE/appworld/data already exists, skipping"
    return
  fi
  # type -P finds only the executable, not this shell function of the same name.
  local cli
  cli="$(type -P appworld || true)"
  if [ -z "$cli" ]; then
    echo "appworld: run 'pip install appworld' first, then rerun this part" >&2
    return 1
  fi
  mkdir -p "$HERE/appworld"
  (cd "$HERE/appworld" && APPWORLD_ROOT="$HERE/appworld" "$cli" download data)
  test -d "$HERE/appworld/data/tasks"
}

case "${1:-all}" in
  skillsbench|skillflow|scienceworld|appworld) "$1" ;;
  all) skillsbench; skillflow; scienceworld; appworld ;;
  *) echo "usage: $0 [skillsbench|skillflow|scienceworld|appworld|all]" >&2; exit 2 ;;
esac
