import os
os.environ.setdefault("GEMINI_API_KEY", "offline-test-only")
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import main


class FakeManager:
    def __init__(self):
        self.persuader = Mock()
        self.persuader.generate_initial_argument.side_effect = lambda **x: "Opening " + x["question"]
        self.calls = []
        self.fail = set()

    def run_conversation(self, example, use_rag=False, initial_argument=None):
        self.calls.append((example["response_id"], use_rag, initial_argument))
        if (example["response_id"], use_rag) in self.fail:
            raise RuntimeError("Simulated interruption")
        return dict(**example, initial_argument=initial_argument,
                    condition="with_rag" if use_rag else "without_rag",
                    retrieved_evidence=["mock"] if use_rag else None,
                    final_decision="REJECT", rounds_used=2)


class LegacyManager:
    def run_conversation(self, example):
        return FakeManager().run_conversation(example, initial_argument="Legacy")


class TestAutomation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.store = main.ResultManager(root / "results")
        self.fake = FakeManager()
        self.dev = root / "development.json"
        final = root / "final.json"
        for path, prefix in [(self.dev, "dev"), (final, "final")]:
            rows = [dict(response_id=prefix+str(i), source_id=str(i), question=str(i),
                         generated_response="mock", target_claim="mock", original_passages="a",
                         false_statement="b", annotation="c", hallucination_type="Evident Conflict")
                    for i in range(3)]
            path.write_text(json.dumps(rows), encoding="utf-8")
        patches = patch.multiple(main, DEVELOPMENT_FILE=self.dev, FINAL_FILE=final,
                                 ResultManager=lambda: self.store, ConversationManager=lambda: self.fake)
        patches.start()
        self.addCleanup(patches.stop)

    def test_pair_and_limit(self):
        args = ["--condition", "both", "--limit", "2"]
        self.assertEqual(main.main(args), 0)
        self.assertEqual(self.fake.calls, [(f"dev{i}", rag, f"Opening {i}")
                                           for i in range(2) for rag in (False, True)])
        self.assertEqual(self.fake.persuader.generate_initial_argument.call_count, 2)
        for condition in main.CONDITIONS:
            self.assertEqual(len(self.store.get_completed(condition)), 2)
        self.assertEqual(main.main(args), 0)
        self.assertEqual(len(self.fake.calls), 4)

    def test_restart_after_failed_second_condition(self):
        self.fake.fail.add(("dev0", True))
        args = ["--condition", "both", "--limit", "2"]
        self.assertEqual(main.main(args), 1)
        self.assertEqual(len(self.store.get_completed("without_rag")), 2)
        self.assertEqual(len(self.store.get_completed("with_rag")), 1)
        self.fake = FakeManager()
        self.assertEqual(main.main(args), 0)
        self.assertEqual(self.fake.calls, [("dev0", True, "Opening 0")])
        self.fake.persuader.generate_initial_argument.assert_not_called()

    def test_checkpoint_before_first_failure(self):
        self.fake.fail.add(("dev0", False))
        self.assertEqual(main.main(["--limit", "1"]), 1)
        self.fake = FakeManager()
        self.assertEqual(main.main(["--limit", "1"]), 0)
        self.fake.persuader.generate_initial_argument.assert_not_called()

    def test_final_fixture_and_dry_run(self):
        args = ["--dataset", "final", "--condition", "with_rag", "--limit", "1"]
        self.assertEqual(main.main(args + ["--dry-run"]), 0)
        self.assertEqual(self.fake.calls, [])
        self.assertEqual(main.main(args), 0)
        self.assertEqual(self.fake.calls, [("final0", True, "Opening 0")])
        self.assertEqual(self.store.get_completed("with_rag", "final"), {("final0", "0")})
        self.assertFalse(self.store.get_completed("with_rag"))

    def test_legacy_and_resume(self):
        self.fake = LegacyManager()
        with self.assertRaises(ValueError):
            main.main(["--condition", "both"])
        self.assertEqual(main.main(["--limit", "1"]), 0)
        self.fake = FakeManager()
        self.assertEqual(main.main(["--condition", "both", "--limit", "1"]), 0)
        self.assertEqual(self.fake.calls, [("dev0", True, "Legacy")])

    def test_wrong_condition_never_saved(self):
        def wrong_condition(example, use_rag=False, initial_argument=None):
            return FakeManager().run_conversation(example, False, initial_argument)
        self.fake.run_conversation = wrong_condition
        self.assertEqual(main.main(["--condition", "with_rag", "--limit", "1"]), 1)
        self.assertFalse(self.store.get_completed("with_rag"))
        self.assertFalse(self.store.get_completed("without_rag"))


if __name__ == "__main__":
    unittest.main()