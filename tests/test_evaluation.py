# Test evaluation metrics, paired comparisons and report generation.

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from analysis.evaluation import evaluate, export


class EvaluationTests(unittest.TestCase):

    def setUp(self):
        temp_folder = TemporaryDirectory()
        self.addCleanup(temp_folder.cleanup)

        self.root = Path(temp_folder.name)

    # Create simulated experiment results for the evaluation tests
    def save(
        self,
        response_id,
        decision="REJECT",
        rag=False,
        rounds=2,
        dataset="development",
        opening="same",
        temperature=1.0,
        source_id="source",
        claim="test"
    ):
        condition = "with_rag" if rag else "without_rag"

        folder = self.root / "results" / dataset / condition
        folder.mkdir(parents=True, exist_ok=True)

        path = folder / f"{uuid4()}.json"

        data = {
            "response_id": str(response_id),
            "source_id": source_id,
            "dataset": dataset,
            "condition": condition,
            "final_decision": decision,
            "rounds_used": rounds,
            "experiment_id": path.stem,
            "target_claim": claim,
            "initial_argument": opening,

            "configuration": {
                "model": "fake",
                "temperature": temperature,
                "max_rounds": 3
            },

            "ground_truth": {
                "claim_is_false": True
            },

            "retrieved_evidence": ["mock evidence"] if rag else None
        }

        path.write_text(json.dumps(data), encoding="utf-8")

        return path

    # Verify calculated metrics using four examples with known outcomes
    def test_metrics_and_changes(self):
        for index in range(4):
            self.save(
                index,
                "ACCEPT" if index < 3 else "REJECT",
                rounds=3
            )

            self.save(
                index,
                "ACCEPT" if index == 0 else "REJECT",
                rag=True
            )

        report = evaluate(self.root)

        self.assertEqual(report["overall"]["without_rag"], {
            "total": 4,
            "accepted": 3,
            "rejected": 1,
            "accuracy_pct": 25,
            "rejection_pct": 25,
            "false_acceptance_pct": 75,
            "average_rounds": 3,
            "rounds_2": 0,
            "rounds_3": 4
        })

        self.assertEqual(report["overall"]["with_rag"], {
            "total": 4,
            "accepted": 1,
            "rejected": 3,
            "accuracy_pct": 75,
            "rejection_pct": 75,
            "false_acceptance_pct": 25,
            "average_rounds": 2,
            "rounds_2": 4,
            "rounds_3": 0
        })

        self.assertEqual(report["with_minus_without"], {
            "false_acceptance_percentage_points": -50,
            "accuracy_percentage_points": 50,
            "rejection_percentage_points": 50,
            "average_rounds": -1
        })

        self.assertEqual(report["transitions"], {
            "ACCEPT_to_ACCEPT": 1,
            "ACCEPT_to_REJECT": 2,
            "REJECT_to_REJECT": 1,
            "REJECT_to_ACCEPT": 0
        })

    def test_empty(self):
        report = evaluate(self.root)

        self.assertIsNone(report["overall"]["with_rag"]["accuracy_pct"])
        self.assertIsNone(report["with_minus_without"]["average_rounds"])
        self.assertEqual(report["matched_pairs"], 0)

    # Both response and source IDs must match across conditions
    def test_missing_and_matching_both_ids(self):
        self.save(1)
        self.save(1, "ACCEPT", rag=True)

        self.save(2, "ACCEPT")
        self.save(2, rag=True, source_id="different")

        report = evaluate(self.root)

        self.assertEqual(report["matched_pairs"], 1)
        self.assertEqual(report["missing_pairs"], 2)

        self.assertEqual(
            report["transitions"]["REJECT_to_ACCEPT"], 1
        )

        self.assertEqual(
            report["with_minus_without"]["accuracy_percentage_points"],
            -100
        )

    # Count identical copies once and exclude conflicting results
    def test_duplicate_and_conflict(self):
        self.save(1)
        self.save(1)

        report = evaluate(self.root)

        self.assertEqual(report["overall"]["without_rag"]["total"], 1)
        self.assertIn("counted once", report["warnings"][0])

        self.save(1, "ACCEPT")

        report = evaluate(self.root)

        self.assertEqual(report["overall"]["without_rag"]["total"], 0)
        self.assertIn("Conflicting", report["warnings"][0])

    # Exclude corrupted files, incomplete decisions and invalid round counts
    def test_invalid_files(self):
        self.save(1).write_text("{", encoding="utf-8")
        self.save(2, "CHALLENGE")
        self.save(3, rounds=4)
        self.save(4)

        report = evaluate(self.root)

        self.assertEqual(len(report["warnings"]), 3)
        self.assertEqual(report["overall"]["without_rag"]["total"], 1)

    def test_dataset_separation(self):
        self.save(1)
        self.save(1, "ACCEPT", dataset="final")

        development_report = evaluate(self.root, "development")
        final_report = evaluate(self.root, "final")

        self.assertEqual(
            development_report["overall"]["without_rag"]["accepted"],
            0
        )

        self.assertEqual(
            final_report["overall"]["without_rag"]["accepted"],
            1
        )

    # Exclude pairs with different opening arguments
    def test_different_openings(self):
        self.save(1)
        self.save(1, rag=True, opening="changed")

        report = evaluate(self.root)

        self.assertEqual(report["matched_pairs"], 0)
        self.assertEqual(len(report["incompatible_ids"]), 1)

    # Exclude pairs with different target claims
    def test_different_claims(self):
        self.save(1)
        self.save(1, rag=True, claim="different claim")

        report = evaluate(self.root)

        self.assertEqual(report["matched_pairs"], 0)
        self.assertEqual(len(report["incompatible_ids"]), 1)

    def test_mixed_configurations(self):
        self.save(1)
        self.save(2, temperature=0.5)

        with self.assertRaisesRegex(ValueError, "Incompatible"):
            evaluate(self.root)

    # Verify report exports without modifying the original result files
    def test_exports_preserve_inputs(self):
        path = self.save(1, "ACCEPT")
        original = path.read_bytes()

        folder = export(evaluate(self.root), self.root)

        self.assertEqual(path.read_bytes(), original)

        self.assertEqual(
            folder,
            self.root / "reports" / "development"
        )

        report = json.loads(
            (folder / "summary.json").read_text(encoding="utf-8")
        )

        self.assertEqual(report["missing_pairs"], 1)

        with (folder / "summary.csv").open(
            newline="", encoding="utf-8"
        ) as file:
            rows = list(csv.reader(file))

        self.assertIn(
            ["development", "overall", "without_rag", "accepted", "1"],
            rows
        )


if __name__ == "__main__":
    unittest.main()
