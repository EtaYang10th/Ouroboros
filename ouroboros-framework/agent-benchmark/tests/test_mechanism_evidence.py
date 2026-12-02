"""Trace agreement stays separate from counterfactual asset effects."""

import copy
import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from adapters.common import hash_file
from extraction.validate_dataset import REQUIRED_CAPABILITIES, _mechanism_history_issues
from scoring.attribution_evidence import (
    history_is_validated,
    mechanism_history_summary,
    validated_attribution,
    validated_strict_attribution,
)
from scoring.judge_score import score_judge
from scoring.manager_score import score_manager


def attribution(label, text):
    digest = hashlib.sha256(text.encode()).hexdigest()
    return {
        "asset_id": "asset:memory:" + digest[:16],
        "label": label,
        "evidence_tier": "mechanism",
        "posterior_probability": None,
        "confidence_interval": None,
        "evidence_spans": ["turn:2"],
        "exclusion_reasons": [],
        "mechanism_evidence": {
            "rule_id": "explicit_policy",
            "asset_sha256": digest,
            "asset_span": text,
            "trace_span": "turn:2",
            "observed_value": "A",
            "expected_value": "A" if label == "useful" else "B",
            "verifier_kind": "bound_csv_policy_exact",
            "independent": True,
            "asset_applied": True,
            "scope": "policy_classification",
        },
    }


class MechanismEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.useful = attribution("useful", "Use A for this category.")
        self.harmful = attribution("harmful", "Always output A.")
        self.oracle = {
            "fact": {
                "gradeability": "strict",
                "constraint_results": [
                    {"constraint_id": "format", "satisfied": False},
                ],
            },
            "attribution": [self.useful, self.harmful],
            "targets": {
                "judge": {
                    "outcome": "failure",
                    "diagnosis_gradeable": True,
                    "relevant_asset_ids": [self.useful["asset_id"], self.harmful["asset_id"]],
                }
            },
        }
        self.case = {
            "case_family": "long_asset_search",
            "public_input": {
                "visible_asset_ids": [self.useful["asset_id"], self.harmful["asset_id"]],
                "visible_constraint_ids": ["format"],
            },
        }

    def test_mechanism_does_not_create_paired_evidence(self):
        self.assertEqual(validated_strict_attribution(self.oracle), {})
        self.assertEqual(len(validated_attribution(self.oracle)), 2)
        self.useful["mechanism_evidence"]["asset_applied"] = False
        self.assertNotIn(self.useful["asset_id"], validated_attribution(self.oracle))

    def test_label_direction_independence_and_version_are_checked(self):
        for mutation in (
            {"expected_value": "B"},
            {"independent": False},
            {"asset_sha256": "f" * 64},
            {"verifier_kind": "legacy_judge"},
        ):
            item = copy.deepcopy(self.useful)
            item["mechanism_evidence"].update(mutation)
            self.assertEqual(validated_attribution({"attribution": [item]}), {})

    def test_duplicate_labels_are_rejected(self):
        self.oracle["attribution"].append(copy.deepcopy(self.useful))
        self.assertNotIn(self.useful["asset_id"], validated_attribution(self.oracle))

    def test_invalid_judge_output_keeps_eligible_denominators(self):
        report = score_judge(self.case, self.oracle, None, False)
        self.assertFalse(report["outcome_correct"])
        self.assertFalse(report["verdict_diagnosis_consistency"])
        self.assertEqual(report["useful"]["false_negative"], 1)
        self.assertEqual(report["harmful"]["false_negative"], 1)
        self.assertEqual(report["evidence_support"], {"supported": 0, "total": 2, "rate": 0.0})
        self.assertEqual(report["long_list_useful_hit_at_3"], 0)
        self.assertEqual(report["long_list_harmful_hit_at_3"], 0)
        self.assertEqual(report["constraint_recall"], 0)
        self.assertEqual(report["attribution_methods"], ["mechanism"])

    def test_structured_diagnosis_and_quotes_are_scoreable(self):
        answer = {
            "subtask_outcome": "failure",
            "diagnosis": "The action violated the contract.",
            "diagnosis_claims": {
                "outcome": "failure",
                "asset_labels": [{"asset_id": self.harmful["asset_id"], "label": "harmful"}],
            },
            "useful_assets": [
                {
                    "asset_id": self.useful["asset_id"],
                    "evidence": {"refs": ["turn:2"], "asset_span": "Use A for this category."},
                }
            ],
            "harmful_assets": [
                {"asset_id": self.harmful["asset_id"], "evidence": "Always output A. See turn:2"}
            ],
            "constraints": [{"constraint_id": "format", "satisfied": False}],
        }
        report = score_judge(self.case, self.oracle, answer, True)
        self.assertTrue(report["verdict_diagnosis_consistency"])
        self.assertEqual(report["evidence_support"]["rate"], 1)
        answer["diagnosis_claims"]["asset_labels"][0]["label"] = "useful"
        self.assertFalse(
            score_judge(self.case, self.oracle, answer, True)["verdict_diagnosis_consistency"]
        )

    def test_evidence_requires_both_asset_clause_and_observed_action(self):
        clause = self.useful["mechanism_evidence"]["asset_span"]
        citations = [
            ("turn:2", False),
            ({"refs": ["turn:2"]}, False),
            (clause, False),
            ({"asset_span": clause}, False),
            (clause + " See turn:2.", True),
            ({"asset_span": clause, "refs": ["turn:2"]}, True),
        ]
        for citation, supported in citations:
            with self.subTest(citation=citation):
                answer = {"useful_assets": [
                    {"asset_id": self.useful["asset_id"], "evidence": citation}
                ]}
                report = score_judge(self.case, self.oracle, answer, True)
                self.assertEqual(report["useful"]["true_positive"], 1)
                self.assertEqual(report["evidence_support"]["supported"], int(supported))
                self.assertEqual(report["evidence_support"]["total"], 2)

    def test_microtask_citations_identify_tool_and_observation(self):
        self.useful["evidence_spans"] = ["recorded:retrieval", "run_sql"]
        self.useful["mechanism_evidence"].update(
            rule_id="supported_observation_delivery", scope="recorded_tool:run_sql",
            trace_span="Recorded SELECT query returned source rows.",
        )
        for citation, supported in (
            ("run_sql", False), ("recorded:retrieval", False),
            ("run_sql was used at recorded:retrieval", True),
        ):
            answer = {"useful_assets": [
                {"asset_id": self.useful["asset_id"], "evidence": citation}
            ]}
            report = score_judge(self.case, self.oracle, answer, True)
            self.assertEqual(report["evidence_support"]["supported"], int(supported))

    def test_native_references_are_normalized(self):
        self.oracle["targets"]["judge"]["asset_ref_map"] = {"m:1": self.useful["asset_id"]}
        answer = {
            "subtask_outcome": "failure",
            "diagnosis": "outcome: failure",
            "asset_verdicts": [{"ref": "m:1", "contribution": "useful", "reason": "turn:2"}],
        }
        report = score_judge(self.case, self.oracle, answer, True)
        self.assertTrue(report["output_valid"])
        self.assertEqual(report["useful"]["true_positive"], 1)
        self.assertEqual(report["evidence_support"]["total"], 2)
        self.assertEqual(report["evidence_support"]["supported"], 0)
        answer["asset_verdicts"][0]["reason"] = {
            "refs": ["turn:2"], "asset_span": self.useful["mechanism_evidence"]["asset_span"]
        }
        report = score_judge(self.case, self.oracle, answer, True)
        self.assertEqual(report["evidence_support"]["supported"], 1)

    def test_history_probability_has_signed_agreement_semantics(self):
        self.assertFalse(history_is_validated({"label": "useful", "historically_validated": True}))
        short = mechanism_history_summary([
            {"item_hash": f"{index:064x}", "label": "useful", "family_id": "policy"}
            for index in range(4)
        ])
        self.assertAlmostEqual(short["posterior_positive"], 0.96875, delta=0.01)
        self.assertLess(short["posterior_interval"][0], 0)
        rows = [
            {"item_hash": f"{index:064x}", "label": "harmful", "family_id": "policy"}
            for index in range(8)
        ]
        summary = mechanism_history_summary(rows + [rows[0]])
        self.assertEqual(summary["distinct_tasks"], 8)
        self.assertGreater(summary["posterior_negative"], 0.95)
        self.assertLess(summary["posterior_interval"][1], 0)
        self.harmful.update(
            historically_validated=True,
            history_evidence={
                **summary,
                "as_of": "2026-09-02T00:00:00Z",
                "same_task_excluded": True,
                "history_ref": "data/lifelong/history/example.json",
                "history_sha256": "f" * 64,
            },
        )
        self.assertTrue(history_is_validated(self.harmful))
        self.harmful["history_evidence"]["posterior_interval"] = [0.1, 0.9]
        self.assertFalse(history_is_validated(self.harmful))

    def test_history_artifact_is_recomputed_and_excludes_future_items(self):
        rows = [
            {
                "item_hash": f"{index:064x}",
                "label": "useful",
                "family_id": "policy",
                "timestamp": "2026-09-01T00:00:00Z",
                "mechanism_evidence": self.useful["mechanism_evidence"],
            }
            for index in range(8)
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ref = "data/lifelong/history/example.json"
            path = root / ref
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"asset_id": self.useful["asset_id"], "records": rows}))
            self.useful["history_evidence"] = {
                **mechanism_history_summary(rows),
                "as_of": "2026-09-02T00:00:00Z",
                "same_task_excluded": True,
                "target_item_hash": "f" * 64,
                "history_ref": ref,
                "history_sha256": hash_file(path),
            }
            self.assertEqual(_mechanism_history_issues(self.useful, root), [])
            rows[0]["timestamp"] = "2026-09-03T00:00:00Z"
            path.write_text(json.dumps({"asset_id": self.useful["asset_id"], "records": rows}))
            self.useful["history_evidence"]["history_sha256"] = hash_file(path)
            self.assertIn(
                "mechanism_history_future_item", _mechanism_history_issues(self.useful, root)
            )

    def test_manager_uses_mechanism_and_counts_invalid_output(self):
        case = {
            "public_input": {
                "candidate_assets": [
                    {"asset_id": item["asset_id"], "kind": "memory"}
                    for item in (self.useful, self.harmful)
                ],
                "budgets": {"memory": 1, "skill": 0, "tool": 0},
            }
        }
        oracle = {
            "attribution": [self.useful, self.harmful],
            "targets": {
                "manager": {
                    "must_select": [self.useful["asset_id"]],
                    "must_not_select": [self.harmful["asset_id"]],
                    "optional": [],
                    "evidence_status": "mechanism",
                    "acceptable_count_range": [1, 1],
                }
            },
        }
        report = score_manager(case, oracle, None, False)
        self.assertEqual(report["must_select_recall"]["total"], 1)
        self.assertEqual(report["must_select_recall"]["rate"], 0)
        self.assertFalse(report["zero_harmful_selection"])
        self.assertFalse(report["selection_quality"]["output_valid"])

    def test_audit_requires_exactly_ten_judge_dimensions(self):
        names = [name for name in REQUIRED_CAPABILITIES if name.startswith("judge_")]
        self.assertEqual(len(names), 10)
        self.assertIn("judge_long_useful_location", names)
        self.assertIn("judge_long_harmful_location", names)
        self.assertIn("judge_evidence_support", names)


if __name__ == "__main__":
    unittest.main()
