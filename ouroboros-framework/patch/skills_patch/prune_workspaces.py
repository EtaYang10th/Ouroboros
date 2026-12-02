#!/usr/bin/env python3
"""Reclaim disk from SkillsBench workspaces whose run has already been graded.

Why this script has to exist
----------------------------
A SkillsBench submission is the writable rootfs ``run_task_bash`` leaves behind
(0.5-1.5 GB per task), and that rootfs is now scoped per RUN — two runs of the
same item cannot share one directory, because the second would overwrite the
first one's answer and grading would read the wrong artifact. Isolation is
therefore correct, but it multiplies the footprint by the number of runs: a full
87-task sweep costs roughly 45-130 GB, and repeating it across arms is how /tmp
gets consumed.

Reuse is deliberately NOT the answer. Sharing a directory between runs is exactly
the defect being fixed, and it cannot be made safe by ordering: the whole point is
that an earlier run's artifact must still be there hours later when the verifier
looks for it.

So the story is: keep a run's workspaces until it has been graded, then drop them.
Grading is the only event that consumes them; ``results/skills/<dir>/`` keeps the
trajectory forever, and the built task rootfs and prepared base images live in a
separate cache this script never touches, so a pruned run can be re-executed
without re-downloading or rebuilding an image.

Usage (from the framework root; nothing is deleted without --apply):
  python3 patch/skills_patch/prune_workspaces.py                      # census
  python3 patch/skills_patch/prune_workspaces.py --keep-run <run_id>  # protect one
  python3 patch/skills_patch/prune_workspaces.py --run <run_id> --apply
  python3 patch/skills_patch/prune_workspaces.py --legacy --apply     # unscoped ones
  python3 patch/skills_patch/prune_workspaces.py --older-than-days 7 --apply
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

_SEA_CACHE = Path(os.environ.get("OURO_SANDBOX_CACHE_DIR", "/tmp/sea/cache"))
_PREFIX = "skills-sandbox"


def discover(cache_root: Path) -> list[dict]:
    """Every SkillsBench workspace under the cache root, with its run and size.

    ``run_id`` comes from the workspace's own ``state.json`` (what the tool
    published) and falls back to the directory suffix, so a workspace whose state
    file was lost is still attributable. "" means a legacy unscoped workspace.
    """
    out: list[dict] = []
    if not cache_root.is_dir():
        return out
    for item_dir in sorted(p for p in cache_root.iterdir() if p.is_dir()):
        for ws in sorted(item_dir.glob(f"{_PREFIX}*")):
            if not ws.is_dir():
                continue
            suffix = ws.name[len(_PREFIX):].lstrip("-")
            state = {}
            try:
                value = json.loads((ws / "state.json").read_text(encoding="utf-8"))
                state = value if isinstance(value, dict) else {}
            except (OSError, ValueError):
                pass
            rootfs = ws / "rootfs"
            out.append({
                "path": ws,
                "item_id": str(state.get("item_id") or item_dir.name),
                "run_id": str(state.get("run_id") or suffix),
                "status": str(state.get("status") or ("ready" if rootfs.is_dir() else "?")),
                "mtime": newest_mtime(ws),
                "bytes": tree_bytes(rootfs) if rootfs.is_dir() else 0,
            })
    return out


def newest_mtime(root: Path) -> float:
    """Newest mtime under ``root`` — when this workspace was last written."""
    best = 0.0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in (dirpath, *(os.path.join(dirpath, f) for f in filenames)):
            try:
                best = max(best, os.lstat(name).st_mtime)
            except OSError:
                continue
    return best


def tree_bytes(root: Path) -> int:
    """Apparent size of a rootfs, counting each inode once (hardlinks included)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for dirpath, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            try:
                st = os.lstat(os.path.join(dirpath, name))
            except OSError:
                continue
            if st.st_nlink > 1:
                key = (st.st_dev, st.st_ino)
                if key in seen:
                    continue
                seen.add(key)
            total += st.st_size
    return total


def gb(n: int) -> str:
    return f"{n / 1024 ** 3:.2f} GB"


def select(rows: list[dict], args) -> list[dict]:
    """The subset the flags asked for. Empty selection => census only."""
    picked = rows
    if args.run:
        wanted = {r.strip() for r in args.run.split(",") if r.strip()}
        picked = [r for r in picked if r["run_id"] in wanted]
    elif args.legacy:
        picked = [r for r in picked if not r["run_id"]]
    elif args.older_than_days is not None:
        cutoff = time.time() - args.older_than_days * 86400
        picked = [r for r in picked if r["mtime"] and r["mtime"] < cutoff]
    else:
        return []
    keep = {r.strip() for r in (args.keep_run or "").split(",") if r.strip()}
    return [r for r in picked if r["run_id"] not in keep]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-root", default=str(_SEA_CACHE))
    ap.add_argument("--run", default=None,
                    help="comma-separated run_id(s) to delete (grade them first)")
    ap.add_argument("--legacy", action="store_true",
                    help="delete the pre-scoping unscoped workspaces. These are "
                         "the contaminated ones: several runs wrote into each, so "
                         "the artifact belongs to whichever wrote last.")
    ap.add_argument("--older-than-days", type=float, default=None,
                    help="delete workspaces untouched for this many days")
    ap.add_argument("--keep-run", default="",
                    help="comma-separated run_id(s) to protect from any selection")
    ap.add_argument("--apply", action="store_true",
                    help="actually delete. Without it this is a dry run.")
    args = ap.parse_args()

    rows = discover(Path(args.cache_root))
    by_run: dict[str, list[dict]] = {}
    for r in rows:
        by_run.setdefault(r["run_id"], []).append(r)

    print(f"  cache root: {args.cache_root}")
    print(f"  {len(rows)} workspace(s) across {len(by_run)} run(s), "
          f"{gb(sum(r['bytes'] for r in rows))} total")
    for rid in sorted(by_run):
        group = by_run[rid]
        newest = max((r["mtime"] for r in group), default=0)
        stamp = time.strftime("%m-%d %H:%M", time.localtime(newest)) if newest else "-"
        print(f"    run={rid or 'legacy-unscoped':<24} {len(group):>3} ws  "
              f"{gb(sum(r['bytes'] for r in group)):>10}  last-written {stamp}")

    doomed = select(rows, args)
    if not doomed:
        print("\n  nothing selected. Pass --run/--legacy/--older-than-days to "
              "select, and --apply to delete.")
        return

    print(f"\n  selected {len(doomed)} workspace(s), "
          f"{gb(sum(r['bytes'] for r in doomed))}:")
    for r in doomed:
        print(f"    {r['item_id']:<40} run={r['run_id'] or '-':<24} {gb(r['bytes'])}")
    if not args.apply:
        print("\n  DRY RUN — re-run with --apply to delete.")
        return

    freed = 0
    for r in doomed:
        try:
            shutil.rmtree(r["path"])
            freed += r["bytes"]
        except OSError as e:
            print(f"    [skip] {r['path']}: {e}")
    print(f"\n  deleted {len(doomed)} workspace(s), freed about {gb(freed)}.")


if __name__ == "__main__":
    main()
