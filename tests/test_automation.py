# Test experiment execution, paired conditions and automatic recovery.

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import main


# Simulate conversations without contacting Gemini
class FakeManager:

    def __init__(self):
        self.persuader = Mock()

        self.persuader.generate_initial_argument.side_effect = (
            lambda **kwargs: "Opening " + kwargs["question"]
        )

        self.calls = []
        self.fail = set()

    def run_conversation(
        self,
        example,
        use_rag=False,
        initial_argument=None
    ):
        self.calls.append((
            example["response_id"],
            use_rag,
            initial_argument
        ))

        if (example["response_id"], use_rag) in self.fail:
            raise RuntimeError("Simulated interruption")

        return {
            **example,
            "initial_argument": initial_argument,
            "condition": "with_rag" if use_rag else "without_rag",
            "retrieved_evidence": ["mock"] if use_rag else None,
            "final_decision": "REJECT",
            "rounds_used": 2
        }


class TestAutomation(unittest.TestCase):

    def setUp(self):
        temp_folder = TemporaryDirectory()
        self.addCleanup(temp_folder.cleanup)

        root = Path(temp_folder.name)

        self.store = main.ResultManager(root / "results")
        self.fake = FakeManager()

        development_file = root / "development.json"
        final_file = root / "final.json"

        # Create temporary datasets with three examples each
        for path, prefix in [
            (development_file, "dev"),
            (final_file, "final")
        ]:
            examples = []

            for index in range(3):
                examples.append({
                    "response_id": prefix + str(index),
                    "source_id": str(index),
                    "question": str(index),
                    "generated_response": "mock",
                    "target_claim": "mock",
                    "original_passages": "a",
                    "false_statement": "b",
                    "annotation": "c",
                    "hallucination_type": "Evident Conflict"
                })

            path.write_text(
                json.dumps(examples),
                encoding="utf-8"
            )

        # Replace real datasets and agents with temporary test components
        patches = patch.multiple(
            main,
            DEVELOPMENT_FILE=development_file,
            FINAL_FILE=final_file,
            ResultManager=lambda: self.store,
            ConversationManager=lambda: self.fake
        )

        patches.start()
        self.addCleanup(patches.stop)

    # Check execution order, example limit and shared opening arguments
    def test_pair_and_limit(self):
        args = ["--condition", "both", "--limit", "2"]

        self.assertEqual(main.main(args), 0)

        self.assertEqual(self.fake.calls, [
            ("dev0", False, "Opening 0"),
            ("dev0", True, "Opening 0"),
            ("dev1", False, "Opening 1"),
            ("dev1", True, "Opening 1")
        ])

        self.assertEqual(
            self.fake.persuader.generate_initial_argument.call_count,
            2
        )

        for condition in main.CONDITIONS:
            self.assertEqual(
                len(self.store.get_completed(condition)), 2
            )

        # Completed experiments should be skipped when restarted
        self.assertEqual(main.main(args), 0)
        self.assertEqual(len(self.fake.calls), 4)

    def test_restart_after_failed_second_condition(self):
        self.fake.fail.add(("dev0", True))

        args = ["--condition", "both", "--limit", "2"]

        self.assertEqual(main.main(args), 1)

        self.assertEqual(
            len(self.store.get_completed("without_rag")), 2
        )

        self.assertEqual(
            len(self.store.get_completed("with_rag")), 1
        )

        # Simulate restarting the program
        self.fake = FakeManager()

        self.assertEqual(main.main(args), 0)

        self.assertEqual(self.fake.calls, [
            ("dev0", True, "Opening 0")
        ])

        self.fake.persuader.generate_initial_argument.assert_not_called()

    # Check that the opening is saved even if the first conversation fails
    def test_checkpoint_before_first_failure(self):
        self.fake.fail.add(("dev0", False))

        self.assertEqual(main.main(["--limit", "1"]), 1)

        self.fake = FakeManager()

        self.assertEqual(main.main(["--limit", "1"]), 0)

        self.fake.persuader.generate_initial_argument.assert_not_called()

    def test_final_dataset_and_dry_run(self):
        args = [
            "--dataset", "final",
            "--condition", "with_rag",
            "--limit", "1"
        ]

        self.assertEqual(main.main(args + ["--dry-run"]), 0)
        self.assertEqual(self.fake.calls, [])

        self.fake.persuader.generate_initial_argument.assert_not_called()

        self.assertEqual(main.main(args), 0)

        self.assertEqual(self.fake.calls, [
            ("final0", True, "Opening 0")
        ])

        self.assertEqual(
            self.store.get_completed("with_rag", "final"),
            {("final0", "0")}
        )

        self.assertFalse(
            self.store.get_completed("with_rag", "development")
        )

    # Reuse the opening when conditions are executed separately
    def test_separate_conditions(self):
        self.assertEqual(
            main.main(["--condition", "without_rag", "--limit", "1"]),
            0
        )

        self.fake = FakeManager()

        self.assertEqual(
            main.main(["--condition", "with_rag", "--limit", "1"]),
            0
        )

        self.assertEqual(self.fake.calls, [
            ("dev0", True, "Opening 0")
        ])

        self.fake.persuader.generate_initial_argument.assert_not_called()

    def test_wrong_condition_never_saved(self):
        def wrong_condition(example, use_rag=False, initial_argument=None):
            return FakeManager().run_conversation(
                example, False, initial_argument
            )

        self.fake.run_conversation = wrong_condition

        self.assertEqual(
            main.main(["--condition", "with_rag", "--limit", "1"]),
            1
        )

        self.assertFalse(self.store.get_completed("with_rag"))
        self.assertFalse(self.store.get_completed("without_rag"))

    def test_missing_evidence_never_saved(self):
        def missing_evidence(example, use_rag=False, initial_argument=None):
            result = FakeManager().run_conversation(
                example, use_rag, initial_argument
            )

            result["retrieved_evidence"] = None

            return result

        self.fake.run_conversation = missing_evidence

        self.assertEqual(
            main.main(["--condition", "with_rag", "--limit", "1"]),
            1
        )

        self.assertFalse(self.store.get_completed("with_rag"))


if __name__ == "__main__":
    unittest.main()