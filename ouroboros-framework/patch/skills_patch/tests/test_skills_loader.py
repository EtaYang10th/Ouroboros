"""Hermetic tests for the SkillsBench dataloader.

Builds tiny task packages in tmp_path (no dependency on the cloned dataset) and
checks: frontmatter/body split, candidate-skill discovery, item_id = dir name,
absent ground_truth, degradation when frontmatter is missing/malformed, and a
skipped dir without task.md.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("yaml")

from patch.skills_patch.dataloader.skills_loader import SkillsBenchLoader  # noqa: E402
from patch.skills_patch.dataloader.skills_loader import skill_mode  # noqa: E402
from patch.skills_patch.base_SOP.tools import _taskenv  # noqa: E402


def _mk_task(root, name: str, frontmatter: str, body: str, skills: list[str] | None = None):
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "task.md").write_text(frontmatter + body, encoding="utf-8")
    for s in (skills or []):
        sd = d / "environment" / "skills" / s
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "SKILL.md").write_text(f"# {s}\n", encoding="utf-8")


def _loader_for(root):
    loader = SkillsBenchLoader({"data_path": "tasks", "id_field": "item_id"})
    loader._resolve_path = lambda rel: root  # type: ignore[assignment]
    return loader


_FM = (
    "---\n"
    "schema_version: '1.3'\n"
    "metadata:\n"
    "  difficulty: hard\n"
    "  category: industrial-physical-systems\n"
    "verifier:\n"
    "  type: test-script\n"
    "  timeout_sec: 900.0\n"
    "---\n"
)


def test_loads_tasks_with_frontmatter_and_skills(tmp_path):
    _mk_task(tmp_path, "alpha", _FM, "Do the alpha thing.", skills=["mesh-analysis", "csv-io"])
    _mk_task(tmp_path, "beta", _FM, "Do the beta thing.", skills=[])
    loader = _loader_for(tmp_path)
    tasks = loader.load()
    assert len(tasks) == 2
    a = next(t for t in tasks if t.context["item_id"] == "alpha")
    # The instruction LEADS the query and stays authoritative; the loader appends
    # a delivery notice after it (see _delivery_notice: the runtime advertises a
    # host scratch path into a chroot, which this corrects).
    assert a.query.startswith("Do the alpha thing.")
    assert a.context["difficulty"] == "hard"
    assert a.context["category"] == "industrial-physical-systems"
    assert a.context["candidate_skills"] == ["csv-io", "mesh-analysis"]  # sorted
    assert a.context["verifier"]["type"] == "test-script"
    assert a.ground_truth is None


@pytest.mark.parametrize(
    "frontmatter",
    [
        pytest.param("", id="absent"),
        pytest.param("---\n: : not: valid: yaml: [\n---\n", id="malformed"),
    ],
)
def test_body_survives_unusable_frontmatter(tmp_path, frontmatter):
    """Metadata may be missing or unparseable, but the instruction must not be
    swallowed — that would hand the agent an empty task."""
    _mk_task(tmp_path, "delta", frontmatter, "Just an instruction.")
    task = _loader_for(tmp_path).load()[0]
    assert "Just an instruction" in task.query
    assert task.context["difficulty"] == ""  # degrades cleanly rather than raising


def test_dir_without_taskmd_is_skipped(tmp_path):
    _mk_task(tmp_path, "real", _FM, "Real task.")
    (tmp_path / "not_a_task").mkdir()  # no task.md
    tasks = _loader_for(tmp_path).load()
    assert [t.context["item_id"] for t in tasks] == ["real"]


def test_missing_root_raises(tmp_path):
    loader = SkillsBenchLoader({"data_path": "tasks", "id_field": "item_id"})
    loader._resolve_path = lambda rel: tmp_path / "nope"  # type: ignore[assignment]
    with pytest.raises(FileNotFoundError):
        loader.load()


def test_registered_evaluations_offer_curated_skills(monkeypatch, tmp_path):
    import yaml

    monkeypatch.delenv("OURO_SKILL_MODE", raising=False)
    registry = yaml.safe_load(
        (Path(__file__).resolve().parents[3] / "configs" / "datasets.yaml")
        .read_text(encoding="utf-8")
    )["datasets"]
    _mk_task(tmp_path, "alpha", _FM, "Do the alpha thing.", skills=["csv-io"])

    for name in ("skills", "skills_noassets"):
        loader = SkillsBenchLoader(registry[name])
        loader._resolve_path = lambda rel: tmp_path  # type: ignore[assignment]
        task = loader.load()[0]
        assert task.context["skill_mode"] == "with-skill"
        assert task.context["inject_skills"] is True
        assert "AVAILABLE SKILLS" in task.query

    monkeypatch.setenv("OURO_SKILL_MODE", "no-skill")
    assert skill_mode(registry["skills"]) == "no-skill"
    assert _loader_for(tmp_path).load()[0].context["inject_skills"] is False


def test_delivery_paths_ignore_numeric_slashes():
    paths = SkillsBenchLoader._absolute_paths(
        "Sensor noise +/-2C; write /root/answer.json from /root/input.csv."
    )
    assert paths == ["/root/answer.json", "/root/input.csv"]


@pytest.mark.parametrize(
    ("body", "workdir", "expected"),
    [
        (
            "The data file is at /root/data.xlsx. Write your answer to "
            "'/root/answer.txt'.",
            "/root", ["/root/answer.txt"],
        ),
        (
            "The dataset is in /root/2025-q2. Format your answer in a json "
            "file called `answers.json` in `/root` folder.",
            "/app", ["/root/answers.json"],
        ),
        (
            "Run calibration, result in calibration_log.json. Finally, "
            "result in metrics.json.",
            "/root", ["/root/calibration_log.json", "/root/metrics.json"],
        ),
        (
            "Read /root/data/README.md and create /root/output/ and save "
            "the following results:\n- /root/output/schedule.csv: final schedule\n"
            "- /root/output/metrics.json: final metrics",
            "/root", ["/root/output", "/root/output/schedule.csv",
                       "/root/output/metrics.json"],
        ),
        (
            "Implement a controller. Simulator is hvac_simulator.py. "
            "Result in control_log.json.",
            "/root", ["/root/control_log.json"],
        ),
        (
            "Given /root/input.mp4, provide two files: a JSON file named "
            "/root/pred_instructions.json and a mask file called "
            "/root/pred_dyn_masks.npz.",
            "/root", ["/root/pred_instructions.json", "/root/pred_dyn_masks.npz"],
        ),
    ],
)
def test_delivery_contract_selects_outputs_and_resolves_relative_names(
    body, workdir, expected,
):
    assert SkillsBenchLoader._output_paths(body, workdir) == expected


def test_real_missing_deliverables_are_identified():
    tasks_root = Path(__file__).resolve().parents[4] / "dataset" / "skillsbench" / "tasks"
    if not tasks_root.is_dir():
        pytest.skip("SkillsBench task packages are not installed")
    for item, expected in {
        "enterprise-information-search": ["/root/answer.json"],
        "financial-modeling-qa": ["/root/answer.txt"],
        "jpg-ocr-stat": ["/app/workspace/stat_ocr.xlsx"],
        "manufacturing-equipment-maintenance": [
            f"/app/output/q0{i}.json" for i in range(1, 6)
        ],
        "sec-financial-report": ["/root/answers.json"],
    }.items():
        task = tasks_root / item
        _, body = SkillsBenchLoader._split_frontmatter((task / "task.md").read_text())
        workdir = _taskenv.dockerfile_workdir(task)
        assert SkillsBenchLoader._output_paths(body, workdir) == expected


def test_output_paths_do_not_treat_library_or_input_manifest_as_deliverables():
    assert SkillsBenchLoader._output_paths(
        "Write scripts to convert the Three.js code. Export to /root/output/object.obj.",
        "/root",
    ) == ["/root/output/object.obj"]
    assert SkillsBenchLoader._output_paths(
        'Save computed outputs to the file specified by the "output" key in "problem.json".',
        "/app",
    ) == []


def test_relative_output_reaches_in_environment_delivery_reminder(tmp_path):
    from patch.skills_patch.base_SOP.tools import run_task_bash

    _mk_task(
        tmp_path, "sec-like", _FM,
        "The dataset is in /root/2025-q2. Write a json file called "
        "`answers.json` in `/root` folder.",
    )
    task = _loader_for(tmp_path).load()[0]
    assert task.context["delivery_contract"]["required_paths"] == ["/root/answers.json"]

    rootfs = tmp_path / "rootfs"
    rootfs.mkdir()
    assert "/root/answers.json" in run_task_bash.delivery_reminder(rootfs, task.context)
    (rootfs / "root").mkdir()
    (rootfs / "root" / "answers.json").write_text("{}")
    assert run_task_bash.delivery_reminder(rootfs, task.context) == ""


def test_explicit_empty_skill_mode_fails(monkeypatch):
    monkeypatch.setenv("OURO_SKILL_MODE", "")
    with pytest.raises(ValueError, match="OURO_SKILL_MODE"):
        skill_mode({"skill_mode": "with-skill"})
