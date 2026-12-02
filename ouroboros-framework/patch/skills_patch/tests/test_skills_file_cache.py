import json
import errno
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from patch.skills_patch import release_file_cache
from patch.skills_patch.release_file_cache import final_roots, release


def test_release_only_targets_final_artifacts_from_the_selected_run(tmp_path):
    cache = tmp_path / 'cache'
    traj = tmp_path / 'traj'
    traj.mkdir()
    index = cache / 'skills-runs/run1'
    index.mkdir(parents=True)
    roots = {}
    for item, outcome, run_id in [('done', 'success', 'run1'), ('active', None, 'run1'),
                                  ('other', 'success', 'run2')]:
        root = cache / item / f'skills-sandbox-{run_id}/rootfs'
        root.mkdir(parents=True)
        roots[item] = root
        (root.parent / 'state.json').write_text(json.dumps({'item_id': item, 'run_id': run_id}))
        (index / f'{item}.json').write_text(json.dumps({
            'item_id': item, 'run_id': run_id, 'rootfs': str(root),
        }))
        (traj / f'{item}.json').write_text(json.dumps({
            'item_id': item, 'outcome': outcome,
            'context': {'run_id': run_id, 'skill_mode': 'with-skill'},
        }))
    assert final_roots(traj, cache, 'run1') == [roots['done']]
    external = tmp_path / 'external'
    external.mkdir()
    roots['done'].rmdir()
    roots['done'].symlink_to(external, target_is_directory=True)
    assert final_roots(traj, cache, 'run1') == []


def test_cache_advice_preserves_files_and_skips_symlinks(tmp_path, monkeypatch):
    artifact = tmp_path / 'answer.txt'
    artifact.write_bytes(b'kept')
    (tmp_path / 'link.txt').symlink_to(artifact)
    calls = []
    monkeypatch.setattr('os.posix_fadvise', lambda *args: calls.append(args))
    result = release([tmp_path])
    assert result['files_advised'] == 1
    assert result['file_bytes_advised'] == 4
    assert len(calls) == 1
    assert artifact.read_bytes() == b'kept'
    assert (tmp_path / 'link.txt').is_symlink()


def test_failed_file_advice_marks_only_affected_workspace_for_retry(tmp_path, monkeypatch):
    roots = [tmp_path / 'failed', tmp_path / 'ok']
    for root in roots:
        root.mkdir()
        (root / 'answer.txt').write_bytes(b'kept')
    calls = 0

    def advice(*args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise PermissionError('not readable')

    monkeypatch.setattr('os.posix_fadvise', advice)
    result = release(roots)
    assert result['failed_workspaces'] == [str(roots[0])]
    assert result['successful_workspaces'] == [str(roots[1])]
    assert result['errors'] == 1
    assert result['files_advised'] == 1
    assert all((root / 'answer.txt').read_bytes() == b'kept' for root in roots)


def test_directory_walk_errors_are_reported_for_retry(tmp_path, monkeypatch):
    def failed_walk(root, **kwargs):
        kwargs['onerror'](PermissionError('unreadable directory'))
        return iter(())

    monkeypatch.setattr('os.walk', failed_walk)
    result = release([tmp_path])
    assert result['failed_workspaces'] == [str(tmp_path)]
    assert result['successful_workspaces'] == []
    assert result['errors'] == 1


def test_unsupported_cache_advice_is_a_systemic_error(tmp_path, monkeypatch):
    (tmp_path / 'answer.txt').write_bytes(b'kept')

    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, 'cache advice unsupported')

    monkeypatch.setattr('os.posix_fadvise', unsupported)
    with pytest.raises(OSError, match='cache advice unsupported'):
        release([tmp_path])


def sample(total=80):
    return SimpleNamespace(total_bytes=total, limit_bytes=100, pressure_bytes=10,
                           clean_file_cache_bytes=total - 10, failures=0)


def arguments(**overrides):
    values = dict(traj=Path('/fake/traj'), cache=Path('/fake/cache'), run_id='run1',
                  watch_pid=123, skip_existing=False, interval=60,
                  high_water_mark=80, resweep_cooldown=120, status=None)
    return Namespace(**(values | overrides))


def fake_release(roots, *, failed=()):
    return {'workspaces': len(roots), 'files_advised': 1, 'file_bytes_advised': 1000,
            'errors': len(failed),
            'successful_workspaces': [str(root) for root in roots if root not in failed],
            'failed_workspaces': [str(root) for root in failed]}


def test_measured_sweep_distinguishes_advised_size_from_memory_delta(monkeypatch, capsys):
    samples = iter([sample(80), sample(65)])
    ticks = iter([1.0, 2.25])
    monkeypatch.setattr(release_file_cache, 'read_memory', lambda: next(samples))
    monkeypatch.setattr(release_file_cache.time, 'monotonic', lambda: next(ticks))
    monkeypatch.setattr(release_file_cache, 'release', fake_release)
    release_file_cache.measured_release(arguments(watch_pid=None), [Path('/completed')],
                                        'one_shot', watching=False)
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[0]['phase'] == 'sweeping'
    finished = records[1]
    assert finished['phase'] == 'complete'
    assert finished['memory_before']['total_bytes'] == 80
    assert finished['memory_after']['total_bytes'] == 65
    assert finished['observed_usage_delta_bytes'] == 15
    assert finished['file_bytes_advised'] == 1000
    assert finished['duration_seconds'] == 1.25


def install_fake_watch(monkeypatch, roots, *, rounds, total=40):
    clock = {'now': 0, 'rounds': 0}
    identity = (12345, (b'python', b'scripts/run_eval.py'))
    monkeypatch.setattr(release_file_cache, 'eval_identity',
                        lambda pid: identity if clock['rounds'] < rounds else None)
    monkeypatch.setattr(release_file_cache, 'final_roots', lambda *args: roots())
    monkeypatch.setattr(release_file_cache, 'read_memory', lambda: sample(total))
    monkeypatch.setattr(release_file_cache.time, 'monotonic', lambda: clock['now'])

    def sleep(seconds):
        clock['now'] += seconds
        clock['rounds'] += 1

    monkeypatch.setattr(release_file_cache.time, 'sleep', sleep)
    return clock


def test_watcher_retries_failed_completed_root(monkeypatch, capsys):
    root = Path('/completed')
    install_fake_watch(monkeypatch, lambda: [root], rounds=2)
    calls = []

    def sweep(roots):
        calls.append(roots)
        return fake_release(roots, failed=roots if len(calls) == 1 else ())

    monkeypatch.setattr(release_file_cache, 'release', sweep)
    assert release_file_cache.watch(arguments()) == 0
    assert calls == [[root], [root]]
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert records[-1]['phase'] == 'exited'


def test_watcher_only_sweeps_new_finals_below_high_water(monkeypatch):
    roots = [Path('/done1')]
    clock = install_fake_watch(monkeypatch, lambda: roots[:], rounds=3)
    calls = []

    def sweep(selected):
        calls.append(selected)
        if len(calls) == 1:
            roots.append(Path('/done2'))
        return fake_release(selected)

    monkeypatch.setattr(release_file_cache, 'release', sweep)
    assert release_file_cache.watch(arguments()) == 0
    assert calls == [[Path('/done1')], [Path('/done2')]]
    assert clock['rounds'] == 3


def test_watcher_high_water_resweeps_completed_roots_after_cooldown(monkeypatch, capsys):
    root = Path('/completed')
    install_fake_watch(monkeypatch, lambda: [root], rounds=3, total=85)
    calls = []
    monkeypatch.setattr(release_file_cache, 'release',
                        lambda roots: calls.append(roots) or fake_release(roots))
    assert release_file_cache.watch(arguments()) == 0
    assert calls == [[root], [root]]
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert sum(record.get('event') == 'sweep_finished' for record in records) == 2
    assert sum(record.get('event') == 'heartbeat' for record in records) == 1
    assert all(record['reason'] == 'high_water'
               for record in records if record.get('event') == 'sweep_finished')


def test_watcher_rechecks_identity_before_sweep_and_rejects_pid_reuse(monkeypatch):
    original = (12345, (b'python', b'scripts/run_eval.py'))
    replacement = (12346, original[1])
    identities = iter([original, original, replacement])
    monkeypatch.setattr(release_file_cache, 'eval_identity', lambda pid: next(identities))
    monkeypatch.setattr(release_file_cache, 'final_roots', lambda *args: [Path('/completed')])
    monkeypatch.setattr(release_file_cache, 'read_memory', lambda: sample())
    monkeypatch.setattr(release_file_cache, 'release', lambda roots: pytest.fail('unexpected sweep'))
    assert release_file_cache.watch(arguments()) == 0


def test_eval_identity_reads_start_time_and_requires_run_eval_command(tmp_path):
    process = tmp_path / '123'
    process.mkdir()
    (process / 'stat').write_text('123 (name with ) chars) S ' + '0 ' * 18 + '12345 0\n')
    (process / 'cmdline').write_bytes(b'python\0scripts/run_eval.py\0--dataset\0skills\0')
    assert release_file_cache.eval_identity(123, tmp_path) == (
        12345, (b'python', b'scripts/run_eval.py', b'--dataset', b'skills'))
    (process / 'cmdline').write_bytes(b'python\0unrelated.py\0')
    assert release_file_cache.eval_identity(123, tmp_path) is None


def test_systemic_memory_error_exits_nonzero_with_status(tmp_path, monkeypatch, capsys):
    status = tmp_path / 'watcher.json'
    monkeypatch.setattr('sys.argv', ['release_file_cache.py', '--traj', '/fake/traj',
                                   '--run-id', 'run1', '--status', str(status)])
    monkeypatch.setattr(release_file_cache, 'final_roots', lambda *args: [])

    def fail_sample():
        raise OSError('cgroup unavailable')

    monkeypatch.setattr(release_file_cache, 'read_memory', fail_sample)
    assert release_file_cache.main() == 1
    record = json.loads(status.read_text())
    assert record['phase'] == 'error'
    assert record['error_type'] == 'OSError'
    assert record['error'] == 'cgroup unavailable'


@pytest.mark.parametrize('enabled', [False, True])
def test_offline_grader_releases_only_the_just_graded_source_after_grading(
        tmp_path, monkeypatch, enabled):
    from patch.skills_patch import verify_skills

    tasks = tmp_path / 'tasks'
    traj = tmp_path / 'traj'
    traj.mkdir()
    roots = [tmp_path / 'root-a', tmp_path / 'root-b', tmp_path / 'unrelated-root']
    events = []
    for item in ('a', 'b'):
        (tasks / item).mkdir(parents=True)
        (traj / f'{item}.json').write_text(json.dumps({'context': {'run_id': 'run1'}}))

    def advice(selected):
        events.append(('release', selected))
        return {'errors': 0}

    cache = SimpleNamespace(final_roots=lambda *args: roots,
                            read_memory=lambda: sample(), release=advice)
    te = SimpleNamespace(load_sandbox=lambda: SimpleNamespace(sandbox_available=lambda: True))
    monkeypatch.setattr(verify_skills, '_load',
                        lambda path, name: cache if path.name == 'release_file_cache.py' else te)

    def grade(te, tool, task_dir, item, oracle, run_id):
        events.append(('grade', item))
        return {'item_id': item, 'reward': 1, 'run_id': run_id,
                'workspace': str(roots[0 if item == 'a' else 1])}

    monkeypatch.setattr(verify_skills, 'verify_task', grade)
    command = ['verify_skills.py', '--traj', str(traj), '--tasks-root', str(tasks)]
    monkeypatch.setattr('sys.argv', command + (['--release-file-cache'] if enabled else []))
    verify_skills.main()
    expected = [('grade', 'a'), ('release', [roots[0]]),
                ('grade', 'b'), ('release', [roots[1]])] if enabled else [('grade', 'a'), ('grade', 'b')]
    assert events == expected
