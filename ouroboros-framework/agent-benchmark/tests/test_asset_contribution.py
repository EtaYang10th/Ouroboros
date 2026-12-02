"""Asset-contribution cases: rule labels re-derive from the recorded subtask, and scoring uses them."""

import copy
import json
from pathlib import Path

import pytest

from adapters.common import hash_record
from extraction import asset_contribution_rules as rules
from runtime.run_role_benchmark import MESSAGE_RENDERER_VERSION, role_messages
from scoring.evidence_integrity import mechanism_evidence_issues
pytest.importorskip("scoring.golden_score", reason="private answer parser not shipped")
from scoring.golden_score import score as score_case


def score(case, oracle, answer):
    result = {
        "case_id": case["case_id"], "role": case["role"], "input_sha256": case["input_sha256"],
        "messages_sha256": hash_record(role_messages(case)),
        "message_renderer_version": MESSAGE_RENDERER_VERSION, "status": "ok", **answer,
    }
    return score_case(case, oracle, result)

BENCH_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = BENCH_ROOT / "data/asset_contribution_v1/manifest.json"
pytestmark = pytest.mark.skipif(not MANIFEST.is_file(), reason="asset-contribution suite not built")

RECORD = {
    "description": "Find the playlist in Spotify.",
    "raw_io": {"turns": [{"tool_calls": [
        {"name": "run_appworld_code", "arguments": {"code": "apis.spotify.show_playlist_library(access_token=t)"}},
    ], "tool_results": [{"content": "[{\"playlist_id\": 1}]"}]}]},
}
FRAME = rules.scope("appworld", RECORD, [])


def _case(role, label=None):
    """The first case of a role, or the first whose oracle carries the given label."""
    for entry in json.loads(MANIFEST.read_text())["cases"]:
        if entry["role"] != role:
            continue
        path = BENCH_ROOT / entry["case_ref"]
        oracle = json.loads((path.parents[2] / "oracles" / role / path.name).read_text())
        if label is None or any(i["label"] == label for i in oracle["attribution"]):
            return json.loads(path.read_text()), oracle, path
    raise LookupError(f"no {role} case with a {label} label")


def test_positive_needs_an_instruction_and_the_called_operation():
    assert rules.positive("Use `show_playlist_library` to list playlists.", RECORD)
    assert rules.positive("Never call show_playlist_library twice.", RECORD) is None
    assert rules.positive("Use `show_song_library` for songs.", RECORD) is None
    # A shared API name in another app's memory is not guidance for this call.
    assert rules.positive("In Venmo, use show_playlist_library carefully.", RECORD) is None


def test_neutral_needs_one_untouched_app_and_no_generic_advice():
    assert rules.neutral("In Venmo, payments need a note.", FRAME)
    assert rules.neutral("In Spotify, playlists are paginated.", FRAME) is None
    assert rules.neutral("Call apis.supervisor.complete_task only once in Venmo.", FRAME) is None
    assert rules.neutral("Venmo and Gmail both need login.", FRAME) is None


@pytest.mark.parametrize("role", ["judge", "manager"])
def test_built_labels_reproduce_and_tampering_is_rejected(role):
    case, oracle, path = _case(role)
    assert mechanism_evidence_issues(case, oracle, BENCH_ROOT, case_path=path) == []
    for field, value in (("label", "neutral"), ("asset_span", "Use something else."), ("scope", "{}")):
        changed = copy.deepcopy(oracle)
        item = next(i for i in changed["attribution"] if i["label"] == "useful")
        if field == "label":
            item["label"] = value
        else:
            item["mechanism_evidence"][field] = value
        assert mechanism_evidence_issues(case, changed, BENCH_ROOT, case_path=path)


def test_judge_scores_useful_recall():
    case, oracle, _ = _case("judge", "useful")
    useful = [i["asset_id"] for i in oracle["attribution"] if i["label"] == "useful"]
    refs = {v: k for k, v in oracle["targets"]["judge"]["asset_ref_map"].items()}
    verdicts = [{"kind": "memory", "ref": refs[a], "contribution": "useful"} for a in useful]
    report = score(case, oracle, {"content": json.dumps({"asset_verdicts": verdicts}), "tool_calls": []})
    assert report["useful"]["true_positive"] == len(useful)


def test_judge_unreadable_answer_leaves_the_useful_denominator():
    case, oracle, _ = _case("judge", "useful")
    report = score(case, oracle, {"content": "I cannot decide.", "tool_calls": []})
    assert report["useful"] is None


def test_manager_accepts_production_name_fields():
    case, oracle, _ = _case("manager")
    target = (oracle["targets"]["manager"]["must_select"] or oracle["targets"]["manager"]["equivalence_groups"][0])[0]
    answer = {"selected_memory_names": [target], "selected_skill_names": [], "selected_tool_names": [], "reasoning": ""}
    report = score(case, oracle, {"content": json.dumps(answer), "tool_calls": []})
    hit = report["must_select_recall"]["selected"] + report["equivalence_group_recall"]["covered"]
    assert report["output_valid"] and hit == 1
