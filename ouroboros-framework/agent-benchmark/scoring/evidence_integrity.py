"""Anchor mechanism claims to frozen asset bytes and observed actions."""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from adapters.common import hash_file, hash_record
from extraction import asset_contribution_rules as scope_rules
from extraction.source_microtasks import _guidance
from extraction.trace_evidence import extract_application
from scoring.attribution_evidence import mechanism_label

_FIELDS = (
    "rule_id",
    "scope",
    "asset_sha256",
    "asset_span",
    "observed_value",
    "expected_value",
    "verifier_kind",
    "independent",
    "asset_applied",
)
_HISTORY_RULE_CACHE: OrderedDict[tuple, tuple[str, ...]] = OrderedDict()


def _payload(case: dict) -> dict:
    for message in case.get("public_input", {}).get("messages", []):
        if message.get("role") != "user":
            continue
        try:
            value = json.loads(message["content"])
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(value, dict) and isinstance(value.get("actions"), list):
            return value
    return {}


@lru_cache(maxsize=16)
def _sibling_index(directory: Path, modification_time: int) -> dict[str, list[Path]]:
    del modification_time
    episodes = {}
    for path in sorted(directory.glob("*.json")):
        if not path.resolve().is_relative_to(directory.resolve()):
            continue
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if isinstance(value, dict):
            episodes.setdefault(value.get("episode_id"), []).append(path)
    return episodes


def _sibling_judge(case: dict, root: Path, case_path: Path | None) -> tuple[dict, Path | None]:
    if case["role"] == "judge":
        return case, case_path
    if case_path is None:
        return {}, None
    directory = case_path.parent.parent / "judge"
    if not directory.resolve().is_relative_to(root.resolve()) or not directory.is_dir():
        return {}, None
    siblings = []
    index = _sibling_index(directory, directory.stat().st_mtime_ns)
    for path in index.get(case["episode_id"], []):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if (
            value.get("role") == "judge"
            and value.get("episode_id") == case["episode_id"]
            and hash_record(value.get("public_input")) == value.get("input_sha256")
        ):
            siblings.append((value, path))
    siblings.sort(key=lambda pair: pair[0].get("case_family") != "trace_inspection")
    return siblings[0] if siblings else ({}, None)


def _policy_truth(oracle: dict, judge: dict, judge_path: Path | None, root: Path) -> str | None:
    truth = oracle.get("fact", {}).get("ground_truth", {}).get("gt_policy")
    if oracle.get("role") != "manager" or judge_path is None:
        return truth
    path = judge_path.parents[2] / "oracles" / "judge" / (judge_path.stem + ".json")
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        return None
    try:
        sibling = json.loads(path.read_text(encoding="utf-8"))
        if (
            sibling.get("role") != "judge"
            or sibling.get("episode_id") != judge["episode_id"]
            or sibling.get("case_id") != judge["case_id"]
        ):
            return None
        return sibling.get("fact", {}).get("ground_truth", {}).get("gt_policy")
    except (ValueError, KeyError, OSError):
        return None


def _record(actions: list[dict]) -> dict:
    """Restore the extractor's small raw_io view from frozen public actions."""
    turns = {}
    for action in actions:
        match = re.fullmatch(r"turn:(\d+):(answer|tool:(\d+))", action.get("span_id", ""))
        if not match or int(match[1]) > 10_000:
            raise ValueError("unsupported action reference")
        turn = turns.setdefault(int(match[1]), {})
        if match[2] == "answer":
            turn["assistant_content"] = action["text"]
        else:
            call_index = int(match[3])
            if call_index > 10_000:
                raise ValueError("unsupported call reference")
            calls = turn.setdefault("tool_calls", [])
            while len(calls) <= call_index:
                calls.append({})
            calls[call_index] = {"name": action["tool_name"], "arguments": action["arguments"]}
            turn.setdefault("tool_results", []).append(
                {"name": action["tool_name"], "content": action["output"]}
            )
    return {
        "raw_io": {"turns": [turns.get(index, {}) for index in range(max(turns, default=-1) + 1)]}
    }


def _microtask_supported(
    payload: dict, asset: dict, evidence: dict, judge_path: Path | None, root: Path
) -> bool:
    if (
        evidence["rule_id"] != "supported_observation_delivery"
        or evidence["verifier_kind"] != "exact_recorded_request_v1"
        or evidence["observed_value"] is not True
        or evidence["expected_value"] is not True
    ):
        return False
    for action in payload["actions"]:
        output = action.get("output", {})
        if not isinstance(output, dict) or action.get("tool_name") not in {
            "inspect_record",
            output.get("tool_name"),
        }:
            continue
        observation = {
            "original_tool_name": output.get("tool_name"),
            "original_arguments": output.get("arguments", {}),
        }
        if (
            evidence["scope"] != "recorded_tool:" + str(output.get("tool_name"))
            or asset["asset_id"] not in _guidance([asset], observation)
            or hash_record(output.get("content")) != output.get("observation_sha256")
        ):
            continue
        arguments = action.get("arguments", {})
        catalog = next(
            (
                entry
                for entry in payload.get("record_catalog", [])
                if (
                    action["tool_name"] == "inspect_record"
                    and entry.get("record_id") == arguments.get("record_id")
                )
                or (
                    entry.get("tool_name") == action["tool_name"]
                    and entry.get("arguments") == arguments
                )
            ),
            None,
        )
        if not catalog or (catalog.get("tool_name"), catalog.get("arguments")) != (
            output.get("tool_name"),
            output.get("arguments"),
        ):
            continue
        request = "Retrieve the recorded response for " + output["tool_name"] + " with arguments "
        request += json.dumps(output["arguments"], ensure_ascii=False, sort_keys=True) + ". "
        if not str(payload.get("request", "")).startswith(request):
            continue
        if evidence["trace_span"] != json.dumps(action, ensure_ascii=False, sort_keys=True):
            continue
        # The private scorer also checks the response against the replay fixture.
        if judge_path is None:
            return False
        episode = json.loads(judge_path.read_text(encoding="utf-8"))["episode_id"]
        fixture_path = judge_path.parents[2] / "fixtures" / (episode[3:] + ".json")
        if not fixture_path.resolve().is_relative_to(root.resolve()) or not fixture_path.is_file():
            return False
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        return any(
            entry.get("tool_name") == action["tool_name"]
            and entry.get("arguments") == arguments
            and entry.get("output") == output
            for entry in fixture.get("observations", [])
        )
    return False


def _scope_rule_issues(case: dict, oracle: dict, items: list[dict]) -> list[str]:
    """Asset-contribution cases: every label is re-derived from the recorded subtask."""
    if any(item.get("mechanism_evidence", {}).get("rule_id") not in scope_rules.RULES for item in items):
        return ["mechanism_rule_unknown"]
    public = case.get("public_input", {})
    public_text = "\n".join(str(m.get("content", "")) for m in public.get("messages", []))
    texts = {a["asset_id"]: a["text"] for a in public.get("candidate_assets", [])}
    return scope_rules.audit(oracle, public_text, texts, trace_public=case["role"] == "judge")


def mechanism_evidence_issues(
    case: dict, oracle: dict, root: Path, *, case_path: Path | None = None
) -> list[str]:
    """Reject unsupported target labels; historical raw quote anchoring is separate.

    Manager evidence is checked privately against its frozen sibling Judge case.
    No future action or hidden label is added to the Manager's public input.
    """
    items = [
        item for item in oracle.get("attribution", []) if item.get("evidence_tier") == "mechanism"
    ]
    if not items:
        return []
    if case.get("prompt_version", "").startswith(scope_rules.PROMPT_PREFIX):
        return _scope_rule_issues(case, oracle, items)
    judge, judge_path = _sibling_judge(case, root, case_path)
    payload = _payload(judge)
    assets = {asset.get("asset_id"): asset for asset in payload.get("assets", [])}
    own_assets = case.get("public_input", {}).get("candidate_assets", payload.get("assets", []))
    own_assets = {asset.get("asset_id"): asset for asset in own_assets}
    actions = payload.get("actions", [])
    gt = _policy_truth(oracle, judge, judge_path, root)
    rederived = {}
    if actions and payload.get("original_input"):
        try:
            labels, _ = extract_application(
                _record(actions),
                list(assets.values()),
                task_prompt=payload["original_input"],
                gt_policy=gt,
                task_system=payload.get("original_system", ""),
            )
            rederived = {item["asset_id"]: item for item in labels}
        except (ValueError, KeyError, TypeError):
            pass
    issues = []
    for item in items:
        aid = item.get("asset_id")
        evidence = item.get("mechanism_evidence", {})
        asset = assets.get(aid)
        if not asset or not own_assets.get(aid) or own_assets[aid].get("text") != asset.get("text"):
            issues.append(f"mechanism_asset_not_frozen:{aid}")
            continue
        text = asset.get("text", "")
        if hashlib.sha256(text.encode()).hexdigest() != evidence.get("asset_sha256"):
            issues.append(f"mechanism_asset_hash_mismatch:{aid}")
        if not evidence.get("asset_span") or evidence["asset_span"] not in text:
            issues.append(f"mechanism_asset_quote_unanchored:{aid}")
        quoted = evidence.get("trace_span")
        action_texts = [
            action.get("text") or json.dumps(action, ensure_ascii=False, sort_keys=True)
            for action in actions
        ]
        if not quoted or not any(quoted in text for text in action_texts):
            issues.append(f"mechanism_trace_quote_unanchored:{aid}")
        if evidence.get("verifier_kind") == "bound_csv_policy_exact" and (
            not isinstance(gt, str) or evidence.get("expected_value") != gt
        ):
            issues.append(f"mechanism_csv_expected_mismatch:{aid}")
        supported = False
        try:
            if evidence.get("rule_id") == "supported_observation_delivery":
                supported = _microtask_supported(payload, asset, evidence, judge_path, root)
            else:
                actual = rederived.get(aid, {})
                actual_span = actual.get("mechanism_evidence", {}).get("trace_span", "")
                quote_matches = bool(
                    actual_span and quoted and (actual_span in quoted or quoted in actual_span)
                )
                supported = (
                    actual.get("label") == item.get("label")
                    and hash_record({key: evidence.get(key) for key in _FIELDS})
                    == hash_record(
                        {key: actual.get("mechanism_evidence", {}).get(key) for key in _FIELDS}
                    )
                    and quote_matches
                )
        except (ValueError, KeyError, TypeError, OSError):
            pass
        if mechanism_label(item) != item.get("label") or not supported:
            issues.append(f"mechanism_rule_not_reproduced:{aid}")
    return issues


class HistoryProofAudit:
    """Reuse shared proofs within one frozen audit, then recheck every file."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.results: dict[tuple, tuple[str, ...]] = {}
        self.files: dict[str, str] = {}

    def validate(self, record: dict, asset_id: str) -> list[str]:
        key = (asset_id, hash_record(record))
        if key not in self.results:
            issues = validate_history_proof(record, asset_id, self.root)
            self.results[key] = tuple(issues)
            if not issues and record.get("proof_ref"):
                self.files[record["proof_ref"]] = record["proof_sha256"]
        return list(self.results[key])

    def changed_refs(self) -> list[str]:
        changed = []
        for ref, digest in self.files.items():
            try:
                path = (self.root / ref).resolve()
                if not path.is_relative_to(self.root) or hash_file(path) != digest:
                    changed.append(ref)
            except OSError:
                changed.append(ref)
        return sorted(changed)


@lru_cache(maxsize=64)
def _history_proof_document(raw: bytes) -> dict:
    proof = json.loads(raw)
    if not isinstance(proof, dict):
        raise ValueError("history proof must be an object")
    return proof


def validate_history_proof(record: dict, asset_id: str, root: Path) -> list[str]:
    """Reconstruct an adopted historical rule from its private frozen context."""
    ref = record.get("proof_ref")
    if ref is None:
        return []
    if not isinstance(ref, str) or not ref:
        return ["history_proof_ref_invalid"]
    path = (root / ref).resolve()
    if not path.is_relative_to(root.resolve()):
        return ["history_proof_outside_root"]
    parts = path.relative_to(root.resolve()).parts
    if not (parts and parts[0] == "data" and "history_proofs" in parts and path.suffix == ".json"):
        return ["history_proof_not_private"]
    try:
        raw = path.read_bytes()
    except OSError:
        return ["history_proof_missing"]
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record.get("proof_sha256"):
        return ["history_proof_hash_mismatch"]
    key = (digest, asset_id, hash_record(record))
    if key in _HISTORY_RULE_CACHE:
        _HISTORY_RULE_CACHE.move_to_end(key)
        return list(_HISTORY_RULE_CACHE[key])
    try:
        proof = _history_proof_document(raw)
    except (TypeError, ValueError):
        return ["history_proof_invalid"]
    issues = []
    provenance = proof.get("provenance", {})
    if not isinstance(provenance, dict):
        return ["history_proof_provenance_invalid"]
    for field in ("source_trace_sha256", "source_csv_sha256", "subtask_index"):
        if field not in provenance or provenance[field] != record.get(field):
            issues.append("history_proof_" + field + "_mismatch")
    for field in ("item_hash", "family_id", "observed_at"):
        if field not in proof or proof[field] != record.get(field):
            issues.append("history_proof_" + field + "_mismatch")
    evidence = record.get("mechanism_evidence", {})
    if not isinstance(evidence, dict) or evidence.get("scope") != record.get("scope"):
        issues.append("history_proof_scope_mismatch")
    payload = proof.get("payload")
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("assets"), list)
        or not isinstance(payload.get("actions"), list)
        or not isinstance(payload.get("original_input"), str)
        or not isinstance(payload.get("original_system"), str)
        or not isinstance(proof.get("ground_truth"), dict)
    ):
        return issues + ["history_proof_context_invalid"]
    item = {
        "asset_id": asset_id,
        "label": record.get("label"),
        "evidence_tier": "mechanism",
        "mechanism_evidence": evidence,
    }
    case = {
        "role": "judge",
        "public_input": {
            "messages": [{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        },
    }
    oracle = {
        "role": "judge",
        "attribution": [item],
        "fact": {"ground_truth": proof["ground_truth"]},
    }
    try:
        findings = mechanism_evidence_issues(case, oracle, root)
    except (TypeError, ValueError, KeyError, AttributeError, OSError):
        findings = ["mechanism_context_invalid"]
    _HISTORY_RULE_CACHE[key] = tuple(issues + ["history_proof_" + issue for issue in findings])
    if len(_HISTORY_RULE_CACHE) > 32_768:
        _HISTORY_RULE_CACHE.popitem(last=False)
    return list(_HISTORY_RULE_CACHE[key])
