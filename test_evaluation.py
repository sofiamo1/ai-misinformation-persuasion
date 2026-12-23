import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from analysis.evaluation import evaluate, export


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def save(self, i, decision="REJECT", rag=False, rounds=2, dataset="development",
             opening="same", temp=1.0, source="source"):
        condition = "with_rag" if rag else "without_rag"
        folder = self.root / "results" / dataset / condition
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid4()}.json"
        data = dict(response_id=str(i), source_id=source, dataset=dataset, condition=condition,
                    final_decision=decision, rounds_used=rounds, experiment_id=path.stem,
                    configuration=dict(model="fake", temperature=temp, max_rounds=3),
                    target_claim="test", initial_argument=opening,
                    ground_truth=dict(claim_is_false=True),
                    retrieved_evidence=["mock evidence"] if rag else None)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_metrics_and_changes(self):
        for i in range(4):
            self.save(i, "ACCEPT" if i < 3 else "REJECT", rounds=3)
            self.save(i, "ACCEPT" if i == 0 else "REJECT", rag=True)
        r = evaluate(self.root)
        self.assertEqual(r["overall"]["without_rag"], dict(
            total=4, accepted=3, rejected=1, accuracy_pct=25, rejection_pct=25,
            false_acceptance_pct=75, average_rounds=3, rounds_2=0, rounds_3=4))
        self.assertEqual(r["with_minus_without"], dict(
            false_acceptance_percentage_points=-50, accuracy_percentage_points=50,
            rejection_percentage_points=50, average_rounds=-1))
        self.assertEqual(r["transitions"], dict(ACCEPT_to_ACCEPT=1, ACCEPT_to_REJECT=2,
                                              REJECT_to_REJECT=1, REJECT_to_ACCEPT=0))

    def test_empty(self):
        r = evaluate(self.root)
        self.assertIsNone(r["overall"]["with_rag"]["accuracy_pct"])
        self.assertIsNone(r["with_minus_without"]["average_rounds"])
        self.assertEqual(r["matched_pairs"], 0)
        
    def test_missing_and_matching_both_ids(self):
        self.save(1)
        self.save(1, "ACCEPT", rag=True)
        self.save(2, "ACCEPT")
        self.save(2, rag=True, source="different")
        r = evaluate(self.root)
        self.assertEqual((r["matched_pairs"], r["missing_pairs"]), (1, 2))
        self.assertEqual(r["transitions"]["REJECT_to_ACCEPT"], 1)
        self.assertEqual(r["with_minus_without"]["accuracy_percentage_points"], -100)

    def test_duplicate_and_conflict(self):
        self.save(1)
        self.save(1)
        r = evaluate(self.root)
        self.assertEqual(r["overall"]["without_rag"]["total"], 1)
        self.assertIn("counted once", r["warnings"][0])
        self.save(1, "ACCEPT")
        r = evaluate(self.root)
        self.assertEqual(r["overall"]["without_rag"]["total"], 0)
        self.assertIn("Conflicting", r["warnings"][0])

    def test_invalid_files(self):
        self.save(1).write_text("{", encoding="utf-8")
        self.save(2, "CHALLENGE")
        self.save(3, rounds=4)
        self.save(4)
        r = evaluate(self.root)
        self.assertEqual(len(r["warnings"]), 3)
        self.assertEqual(r["overall"]["without_rag"]["total"], 1)

    def test_dataset_separation(self):
        self.save(1)
        self.save(1, "ACCEPT", dataset="final")
        self.assertEqual(evaluate(self.root)["overall"]["without_rag"]["accepted"], 0)
        self.assertEqual(evaluate(self.root, "final")["overall"]["without_rag"]["accepted"], 1)

    def test_different_openings(self):
        self.save(1)
        self.save(1, rag=True, opening="changed")
        r = evaluate(self.root)
        self.assertEqual(r["matched_pairs"], 0)
        self.assertEqual(len(r["incompatible_ids"]), 1)

    def test_mixed_configurations(self):
        self.save(1)
        self.save(2, temp=0.5)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            evaluate(self.root)

    def test_exports_preserve_inputs(self):
        path = self.save(1, "ACCEPT")
        original = path.read_bytes()
        folder = export(evaluate(self.root), self.root)
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(folder, self.root / "reports" / "development")
        report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["missing_pairs"], 1)
        with (folder / "summary.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.reader(file))
        self.assertIn(["development", "overall", "without_rag", "accepted", "1"], rows)


if __name__ == "__main__":
    unittest.main()