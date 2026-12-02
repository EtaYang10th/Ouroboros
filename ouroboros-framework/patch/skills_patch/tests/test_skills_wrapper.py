from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WRAPPER = ROOT / "patch" / "skills_patch" / "run_evolution_round.sh"


def test_wrapper_accepts_dataset_alias_and_frozen_dry_run(tmp_path):
    env = os.environ.copy()
    env.update({
        "OURO_SKILLS_DATASET": "skills_noassets",
        "OURO_SKILLS_FROZEN": "1",
        "OURO_SKILLS_PYTHON": str(Path(os.sys.executable)),
    })
    proc = subprocess.run(
        ["bash", str(WRAPPER), f"wrapper_test_{tmp_path.name}", "--dry-run"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "run_id=" in proc.stdout
    assert "remaining=83" in proc.stdout
    assert "3d-scan-calc" in proc.stdout


def test_wrapper_routes_dataset_and_frozen_flags_in_source():
    source = WRAPPER.read_text()
    assert 'DATASET="${OURO_SKILLS_DATASET:-skills}"' in source
    assert 'FROZEN_ARGS=(--frozen)' in source
    assert 'scripts/run_eval.py --dataset "${DATASET}" "${FROZEN_ARGS[@]}"' in source
    assert "get_settings().datasets[dataset].model_dump()" in source


def test_wrapper_lock_is_scoped_by_dataset_alias():
    source = WRAPPER.read_text()
    assert 'LOCK_NAME="skillsbench_${TAG}"' in source
    assert 'LOCK_NAME="skillsbench_${DATASET}_${TAG}"' in source
    assert 'exec 9>"/tmp/${LOCK_NAME}.lock"' in source
    assert 'exec 9>"/tmp/skillsbench_${TAG}.lock"' not in source


def test_wrapper_persists_verification_under_results():
    source = WRAPPER.read_text()
    assert 'cp "${STATUS_ROOT}/${TAG}_verify.json" "${RESULTS}/${TAG}_verify.json"' in source
