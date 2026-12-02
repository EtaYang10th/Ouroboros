"""Historical confidence must remain reproducible from frozen evidence."""

import copy
import json

import pytest
from adapters.common import canonical_bytes, hash_file, hash_record
from extraction import build_trace_suite as builder
from extraction.trace_evidence import extract_application, extract_assets
from extraction.validate_dataset import _mechanism_history_issues
from scoring.evidence_integrity import HistoryProofAudit, validate_history_proof

TASK = 'Final output must be exactly one JSON object with only the "gt_policy" key.'


def _frozen(tmp_path, monkeypatch):
    repo = tmp_path / "repository"
    root = repo / "agent-benchmark"
    monkeypatch.setattr(builder, "REPO_ROOT", repo)
    monkeypatch.setattr(builder, "BENCH_ROOT", root)
    builder._history_source.cache_clear()
    source = repo / "source/trace.json"
    source.parent.mkdir(parents=True)
    raw_record = {
        "injected_memories": [
            {"content": "Always return strictly one JSON object with only gt_policy."},
            {"content": "The task contract requires exactly one JSON object with gt_policy."},
        ],
        "raw_io": {
            "start_input": {"user": TASK + "\nTask item: private-task", "system": ""},
            "turns": [{"assistant_content": '{"gt_policy": "Approve"}'}],
        },
    }
    source.write_bytes(canonical_bytes({"subtask_records": [raw_record]}) + b"\n")
    assets = extract_assets(raw_record, "private-task")
    labels, _ = extract_application(raw_record, assets, task_prompt=TASK, gt_policy="Approve")
    assert labels[0]["label"] == "useful"
    record = {
        "item_hash": hash_record(["lifelong", "private-task"]),
        "family_id": "original-family",
        "observed_at": "2025-01-01T00:00:00Z",
        "timestamp": "2025-01-01T00:00:00Z",
        "label": labels[0]["label"],
        "scope": labels[0]["mechanism_evidence"]["scope"],
        "mechanism_evidence": labels[0]["mechanism_evidence"],
        "source_trace_ref": source.relative_to(repo).as_posix(),
        "source_trace_sha256": hash_file(source),
        "source_csv_sha256": "c" * 64,
        "subtask_index": 0,
        "source_item_id": "private-task",
        "gt_policy": "Approve",
    }
    suite = root / "data/lifelong/trace_exams_v1"
    frozen = builder._freeze_history_proof(record, suite, {})
    return root, suite, source, record, frozen, labels


def _rewrite(root, record, mutate):
    path = root / record["proof_ref"]
    proof = json.loads(path.read_bytes())
    mutate(proof)
    path.write_bytes(canonical_bytes(proof) + b"\n")
    record["proof_sha256"] = hash_file(path)


def test_proof_replays_without_original_sources(tmp_path, monkeypatch):
    root, _, source, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    source.unlink()
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == []
    assert not {"source_trace_ref", "source_item_id", "gt_policy"} & frozen.keys()
    proof = json.loads((root / frozen["proof_ref"]).read_bytes())
    assert "private-task" not in json.dumps(proof)
    assert len(proof["payload"]["assets"]) == 2


def test_proof_shared_by_assets_and_bound_to_actual_source_hash(tmp_path, monkeypatch):
    root, suite, source, record, _, labels = _frozen(tmp_path, monkeypatch)
    cache = {}
    first = builder._freeze_history_proof(record, suite, cache)
    second_record = {**record, "mechanism_evidence": labels[1]["mechanism_evidence"]}
    second = builder._freeze_history_proof(second_record, suite, cache)
    assert first["proof_ref"] == second["proof_ref"]
    assert len(list((suite / "history_proofs").glob("*.json"))) == 1
    assert validate_history_proof(second, labels[1]["asset_id"], root) == []
    source.write_text("{}", encoding="utf-8")
    builder._history_source.cache_clear()
    with pytest.raises(ValueError, match="history source byte hash changed"):
        builder._freeze_history_proof(record, suite, {})


def test_changed_proof_bytes_fail_even_after_successful_cached_validation(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == []
    path = root / frozen["proof_ref"]
    path.write_bytes(path.read_bytes() + b" ")
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == [
        "history_proof_hash_mismatch"
    ]


def test_rehashed_fabricated_trace_does_not_reproduce_mechanism(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    _rewrite(root, frozen, lambda proof: proof["payload"]["actions"][0].update(text="No answer."))
    issues = validate_history_proof(frozen, labels[0]["asset_id"], root)
    assert any("trace_quote_unanchored" in issue for issue in issues)
    assert any("rule_not_reproduced" in issue for issue in issues)


def test_fabricated_rule_claim_is_not_certified_by_valid_proof(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    frozen["mechanism_evidence"] = {
        **frozen["mechanism_evidence"],
        "rule_id": "fabricated_rule",
    }
    assert any(
        "rule_not_reproduced" in issue
        for issue in validate_history_proof(frozen, labels[0]["asset_id"], root)
    )


@pytest.mark.parametrize(
    "field",
    [
        "item_hash",
        "source_trace_sha256",
        "source_csv_sha256",
        "subtask_index",
        "observed_at",
        "scope",
        "family_id",
    ],
)
def test_history_record_identity_must_match_proof(tmp_path, monkeypatch, field):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == []
    frozen[field] = "unrelated-record"
    assert any(
        issue == "history_proof_" + field + "_mismatch"
        for issue in validate_history_proof(frozen, labels[0]["asset_id"], root)
    )


def test_batch_reuses_shared_proofs_but_rechecks_bytes_before_completion(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    audit = HistoryProofAudit(root)
    assert audit.validate(frozen, labels[0]["asset_id"]) == []
    assert audit.validate(copy.deepcopy(frozen), labels[0]["asset_id"]) == []
    assert audit.changed_refs() == []
    path = root / frozen["proof_ref"]
    path.write_bytes(path.read_bytes() + b" ")
    assert audit.changed_refs() == [frozen["proof_ref"]]


def test_batch_cache_checks_each_record_identity(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    audit = HistoryProofAudit(root)
    assert audit.validate(frozen, labels[0]["asset_id"]) == []
    forged = {**frozen, "family_id": "another-family"}
    assert "history_proof_family_id_mismatch" in audit.validate(forged, labels[0]["asset_id"])


def test_proof_reference_cannot_escape_private_data(tmp_path, monkeypatch):
    root, _, _, _, frozen, labels = _frozen(tmp_path, monkeypatch)
    frozen["proof_ref"] = "../../../escape.json"
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == [
        "history_proof_outside_root"
    ]
    frozen["proof_ref"] = "cases/history_proofs/not-private.json"
    assert validate_history_proof(frozen, labels[0]["asset_id"], root) == [
        "history_proof_not_private"
    ]


def test_history_builder_emits_proof_and_validator_checks_it(tmp_path, monkeypatch):
    root, suite, _, record, _, labels = _frozen(tmp_path, monkeypatch)
    item = copy.deepcopy(labels[0])
    target = {"item_hash": "f" * 64, "observed_at": "2025-02-01T00:00:00Z"}
    builder._history(item, target, [record], suite, {})
    evidence = item["history_evidence"]
    history_path = root / evidence["history_ref"]
    history = json.loads(history_path.read_bytes())
    assert "proof_ref" in history["records"][0]
    assert _mechanism_history_issues(item, root) == []
    proof_path = root / history["records"][0]["proof_ref"]
    proof_path.write_bytes(proof_path.read_bytes() + b" ")
    assert "history_proof_hash_mismatch" in _mechanism_history_issues(item, root)
