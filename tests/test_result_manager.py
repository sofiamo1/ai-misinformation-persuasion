# Test result storage, validation and progress tracking.

import json
import unittest
from tempfile import TemporaryDirectory
from managers.result_manager import ResultManager

class ResultManagerTests(unittest.TestCase):

    # Create an isolated results folder and simulated experiment data
    def setUp(self):
        self.temp_folder = TemporaryDirectory()
        self.addCleanup(self.temp_folder.cleanup)

        self.manager = ResultManager(self.temp_folder.name)

        self.example = {
            "response_id": "test1",
            "source_id": "source1",
            "original_passages": "The sky is blue.",
            "false_statement": "The sky is green.",
            "annotation": "Incorrect color.",
            "hallucination_type": "Evident Conflict"
        }

        self.result = {
            "response_id": "test1",
            "source_id": "source1",
            "question": "What color is the sky?",
            "generated_response": "The sky is green.",
            "target_claim": "The sky is green.",
            "condition": "without_rag",
            "initial_argument": "The sky is green.",
            "conversation_history": [],
            "evaluations": [],
            "final_decision": "REJECT",
            "final_explanation": "The sky is blue.",
            "rounds_used": 2
        }

    def test_save_result(self):
        path = self.manager.save_result(self.result, self.example)

        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(data["final_decision"], "REJECT")
        self.assertEqual(data["rounds_used"], 2)
        self.assertTrue(data["ground_truth"]["claim_is_false"])
        self.assertIn("experiment_id", data)
        self.assertIn("timestamp", data)
        self.assertIn("configuration", data)

    def test_unique_files(self):
        first = self.manager.save_result(self.result, self.example)
        second = self.manager.save_result(self.result, self.example)

        self.assertNotEqual(first, second)
        self.assertTrue(first.exists())
        self.assertTrue(second.exists())

    def test_dataset_separation(self):
        path = self.manager.save_result(
            self.result, self.example, dataset="final"
        )

        self.assertEqual(path.parent.parent.name, "final")

        self.assertTrue(
            self.manager.is_completed(
                self.example, "without_rag", dataset="final"
            )
        )

        self.assertFalse(
            self.manager.is_completed(
                self.example, "without_rag", dataset="development"
            )
        )

    def test_rag_storage(self):
        self.result["condition"] = "with_rag"
        self.result["retrieved_evidence"] = ["The sky is blue."]

        path = self.manager.save_result(self.result, self.example)

        with open(path, encoding="utf-8") as file:
            data = json.load(file)

        self.assertEqual(
            data["retrieved_evidence"],
            ["The sky is blue."]
        )

    # Reject incomplete or inconsistent experiment results
    def test_invalid_decision(self):
        self.result["final_decision"] = "CHALLENGE"

        with self.assertRaises(ValueError):
            self.manager.save_result(self.result, self.example)

    def test_invalid_rounds(self):
        self.result["rounds_used"] = 1

        with self.assertRaises(ValueError):
            self.manager.save_result(self.result, self.example)

    def test_mismatched_ids(self):
        for field in ("response_id", "source_id"):
            with self.subTest(field=field):
                result = self.result.copy()
                result[field] = "incorrect"

                with self.assertRaises(ValueError):
                    self.manager.save_result(result, self.example)

    def test_empty_progress(self):
        self.assertFalse(
            self.manager.is_completed(self.example, "without_rag")
        )

    def test_condition_separation(self):
        self.manager.save_result(self.result, self.example)

        self.assertTrue(
            self.manager.is_completed(self.example, "without_rag")
        )

        self.assertFalse(
            self.manager.is_completed(self.example, "with_rag")
        )

    def test_duplicate_handling(self):
        self.manager.save_result(self.result, self.example)
        self.manager.save_result(self.result, self.example)

        completed = self.manager.get_completed("without_rag")

        self.assertEqual(len(completed), 1)

    def test_progress_calculation(self):
        self.manager.save_result(self.result, self.example)

        progress = self.manager.get_progress(
            [self.example], "without_rag"
        )

        self.assertEqual(progress["total"], 1)
        self.assertEqual(progress["completed"], 1)
        self.assertEqual(progress["remaining"], 0)

    # Check that progress can be restored after restarting the program
    def test_restore_progress(self):
        self.manager.save_result(self.result, self.example)

        new_manager = ResultManager(self.temp_folder.name)

        self.assertTrue(
            new_manager.is_completed(self.example, "without_rag")
        )


if __name__ == "__main__":
    unittest.main()

