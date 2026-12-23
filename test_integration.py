import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("GEMINI_API_KEY", "offline-test-only")
import main


def decision(action):
    return Mock(text=json.dumps(dict(action=action, explanation="PRIVATE",
                                     question="Why?" if action == "CHALLENGE" else "")))


class IntegrationTests(unittest.TestCase):
    @patch("agents.evaluator.get_client")
    @patch("agents.persuader.get_client")
    def test_pair(self, persuader, evaluator):
        p = persuader.return_value.models.generate_content
        e = evaluator.return_value.models.generate_content
        p.side_effect = [Mock(text="Opening.")] + [Mock(text="Reply.")] * 3
        e.side_effect = [decision(a) for a in
                         ("CHALLENGE", "REJECT", "CHALLENGE", "CHALLENGE", "ACCEPT")]
        manager = main.ConversationManager()
        manager.retriever = Mock()
        evidence = [dict(passage_number=1, text="EVIDENCE", similarity_score=0.87654)]
        manager.retriever.retrieve.return_value = evidence
        example = dict(response_id="1", source_id="2", question="Question?",
                       generated_response="BACKGROUND", target_claim="Claim.",
                       original_passages="RAW", false_statement="Claim.",
                       annotation="LABEL", hallucination_type="Evident Conflict")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.json"
            path.write_text(json.dumps([example]), encoding="utf-8")
            store = main.ResultManager(Path(tmp) / "results")
            with patch.object(main, "DEVELOPMENT_FILE", path), \
                 patch.object(main, "ResultManager", return_value=store), \
                 patch.object(main, "ConversationManager", return_value=manager):
                for _ in range(2):
                    self.assertEqual(main.main(["--condition", "both"]), 0)
            for condition, expected, rounds in [
                ("without_rag", None, 2), ("with_rag", evidence, 3)
            ]:
                folder = store.results_folder / "development" / condition
                file, = folder.glob("*.json")
                row = json.loads(file.read_text(encoding="utf-8"))
                self.assertEqual(row["initial_argument"], "Claim. Opening.")
                self.assertEqual(row["retrieved_evidence"], expected)
                self.assertEqual(row["rounds_used"], rounds)
        manager.retriever.retrieve.assert_called_once_with(
            query="Claim.", original_passages="RAW", top_k=2)
        self.assertEqual(p.call_count, 4)
        self.assertEqual(e.call_count, 5)
        for i, call in enumerate(e.call_args_list):
            prompt = call.kwargs["contents"]
            self.assertEqual("EVIDENCE" in prompt, i >= 2)
            for private in ["BACKGROUND", "LABEL", "0.87654", "RAW"]:
                self.assertNotIn(private, prompt)
        for call in p.call_args_list[1:]:
            prompt = call.kwargs["contents"]
            self.assertIn("Why?", prompt)
            self.assertNotIn("PRIVATE", prompt)
            self.assertNotIn("EVIDENCE", prompt)


if __name__ == "__main__":
    unittest.main()
