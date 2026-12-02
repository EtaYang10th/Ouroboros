"""Advise away file pages from completed submissions without deleting artifacts."""

from __future__ import annotations

import argparse
import errno
import importlib.util
import json
import os
import stat
import sys
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


def final_roots(traj: Path, cache: Path, run_id: str) -> list[Path]:
    cache = cache.resolve(strict=True)
    roots = []
    scope = ''.join(c if c.isalnum() or c in '-_' else '_' for c in run_id)
    for path in traj.glob('*.json'):
        if '.attempt' in path.stem:
            continue
        try:
            record = json.loads(path.read_text())
            context = record.get('context', {})
            if (record.get('item_id') != path.stem or context.get('run_id') != run_id
                    or context.get('skill_mode') != 'with-skill'
                    or record.get('outcome') not in ('success', 'failure', 'partial')):
                continue
            manifest = json.loads((cache / 'skills-runs' / scope / path.name).read_text())
            if manifest.get('run_id') != run_id or manifest.get('item_id') != path.stem:
                continue
            root = Path(manifest['rootfs']).absolute()
            if (not root.is_relative_to(cache) or root.name != 'rootfs'
                    or root.parent.name != f'skills-sandbox-{scope}'
                    or root.resolve(strict=True) != root):
                continue
            state = json.loads((root.parent / 'state.json').read_text())
            if state.get('run_id') != run_id or state.get('item_id') != path.stem:
                continue
            roots.append(root)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return list(dict.fromkeys(roots))


def release(roots: list[Path]) -> dict:
    advised = total = errors = 0
    successful = []
    failed = []
    examples = []
    for root in roots:
        root_errors = 0

        def walk_error(error: OSError) -> None:
            nonlocal root_errors
            root_errors += 1
            if len(examples) < 5:
                examples.append({'path': error.filename or str(root), 'error': str(error)})

        try:
            if not stat.S_ISDIR(root.lstat().st_mode):
                raise OSError(f'Workspace is not a real directory: {root}')
        except OSError as error:
            errors += 1
            failed.append(str(root))
            if len(examples) < 5:
                examples.append({'path': str(root), 'error': str(error)})
            continue
        for directory, _, names in os.walk(root, followlinks=False, onerror=walk_error):
            for name in names:
                path = Path(directory) / name
                try:
                    if not stat.S_ISREG(path.lstat().st_mode):
                        continue
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    try:
                        info = os.fstat(fd)
                        if stat.S_ISREG(info.st_mode):
                            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            advised += 1
                            total += info.st_size
                    finally:
                        os.close(fd)
                except OSError as error:
                    if error.errno in (errno.ENOSYS, errno.EOPNOTSUPP):
                        raise
                    root_errors += 1
                    if len(examples) < 5:
                        examples.append({'path': str(path), 'error': str(error)})
        errors += root_errors
        (failed if root_errors else successful).append(str(root))
    return {'workspaces': len(roots), 'files_advised': advised,
            'file_bytes_advised': total, 'errors': errors,
            'successful_workspaces': successful, 'failed_workspaces': failed,
            'error_examples': examples}


@lru_cache(maxsize=1)
def _resource_guard():
    # Import the standalone module without initializing the framework/LLM patch.
    name = '_skillsbench_file_cache_resource_guard'
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name('resource_guard.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_memory():
    return _resource_guard().read_memory()


def memory_record(sample) -> dict:
    return {
        'total_bytes': sample.total_bytes, 'limit_bytes': sample.limit_bytes,
        'pressure_bytes': sample.pressure_bytes,
        'clean_file_cache_bytes': sample.clean_file_cache_bytes,
        'failures': sample.failures,
    }


def eval_identity(pid: int, proc_root: Path = Path('/proc')) -> tuple[int, tuple[bytes, ...]] | None:
    try:
        process = proc_root / str(pid)
        fields = (process / 'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        start_ticks = int(fields[19])
        cmdline = tuple(arg for arg in (process / 'cmdline').read_bytes().split(b'\0') if arg)
        if not any(arg.endswith(b'/run_eval.py') or arg == b'run_eval.py' for arg in cmdline):
            return None
        return start_ticks, cmdline
    except (OSError, ValueError, IndexError):
        return None


def emit(args, phase: str, event: str, **fields) -> None:
    record = {
        'phase': phase, 'event': event, 'watcher_pid': os.getpid(),
        'watch_pid': args.watch_pid, 'run_id': args.run_id,
        'eval_start_ticks': getattr(args, 'eval_start_ticks', None),
        'time': datetime.now(timezone.utc).isoformat(), **fields,
    }
    if args.status is not None:
        temporary = args.status.with_name(f'{args.status.name}.{os.getpid()}.tmp')
        temporary.write_text(json.dumps(record) + '\n')
        temporary.replace(args.status)
    print(json.dumps(record), flush=True)


def measured_release(args, roots: list[Path], reason: str, *, watching: bool) -> dict:
    before = read_memory()
    start = time.monotonic()
    emit(args, 'sweeping', 'sweep_start', reason=reason, workspaces=len(roots),
         memory_before=memory_record(before))
    result = release(roots)
    after = read_memory()
    emit(args, 'watching' if watching else 'complete', 'sweep_finished', reason=reason,
         **result, duration_seconds=round(time.monotonic() - start, 3),
         memory_before=memory_record(before), memory_after=memory_record(after),
         observed_usage_delta_bytes=before.total_bytes - after.total_bytes)
    return result


def watch(args) -> int:
    identity = eval_identity(args.watch_pid)
    if identity is None:
        emit(args, 'exited', 'watch_exit', reason='evaluation_not_running')
        return 0
    args.eval_start_ticks = identity[0]
    known = set(final_roots(args.traj, args.cache, args.run_id)) if args.skip_existing else set()
    last_resweep = float('-inf')
    emit(args, 'watching', 'watch_start', existing_workspaces=len(known),
         eval_start_ticks=identity[0])
    while True:
        if eval_identity(args.watch_pid) != identity:
            emit(args, 'exited', 'watch_exit', reason='evaluation_exited_or_replaced',
                 eval_start_ticks=identity[0])
            return 0
        roots = final_roots(args.traj, args.cache, args.run_id)
        sample = read_memory()
        now = time.monotonic()
        high_water = sample.total_bytes * 100 >= sample.limit_bytes * args.high_water_mark
        resweep = high_water and now - last_resweep >= args.resweep_cooldown
        selected = roots if resweep else [root for root in roots if root not in known]
        # A manifest scan or memory sample can outlive the evaluation process.
        if eval_identity(args.watch_pid) != identity:
            emit(args, 'exited', 'watch_exit', reason='evaluation_exited_or_replaced',
                 eval_start_ticks=identity[0])
            return 0
        if selected:
            result = measured_release(args, selected, 'high_water' if resweep else 'new_or_retry',
                                      watching=True)
            successful = {Path(root) for root in result['successful_workspaces']}
            known.update(successful)
            known.difference_update(Path(root) for root in result['failed_workspaces'])
            if resweep:
                last_resweep = time.monotonic()
        else:
            emit(args, 'watching', 'heartbeat', eligible_workspaces=len(roots),
                 memory=memory_record(sample), eval_start_ticks=identity[0])
        time.sleep(args.interval)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--traj', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/sea/cache'))
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--watch-pid', type=int)
    parser.add_argument('--skip-existing', action='store_true')
    parser.add_argument('--interval', type=int, default=60)
    parser.add_argument('--high-water-mark', type=float, default=80)
    parser.add_argument('--resweep-cooldown', type=float, default=120)
    parser.add_argument('--status', type=Path)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be positive')
    if not 0 < args.high_water_mark < 90:
        parser.error('--high-water-mark must be greater than 0 and less than 90')
    if args.resweep_cooldown < 1:
        parser.error('--resweep-cooldown must be positive')
    try:
        if args.watch_pid is None:
            measured_release(args, final_roots(args.traj, args.cache, args.run_id),
                             'one_shot', watching=False)
            return 0
        return watch(args)
    except Exception as error:
        try:
            emit(args, 'error', 'watch_error', error_type=type(error).__name__, error=str(error))
        except OSError as status_error:
            print(json.dumps({'phase': 'error', 'event': 'status_error',
                              'error': str(error), 'status_error': str(status_error)}), flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
