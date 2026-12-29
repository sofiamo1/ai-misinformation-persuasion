# Test agent communication, experimental conditions and fixed claim handling.

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import main
from managers.conversation_manager import ConversationManager


# Create a simulated structured response from the Evaluator
def decision(action):
    response = {
        "action": action,
        "explanation": "PRIVATE",
        "question": "Why?" if action == "CHALLENGE" else ""
    }

    return Mock(text=json.dumps(response))


class IntegrationTests(unittest.TestCase):

    @patch("agents.evaluator.get_client")
    @patch("agents.persuader.get_client")
    def test_pair(self, persuader, evaluator):
        persuader_request = persuader.return_value.models.generate_content
        evaluator_request = evaluator.return_value.models.generate_content

        # Simulate both two-round and three-round conversations
        persuader_request.side_effect = [
            Mock(text="Opening."),
            Mock(text="Reply."),
            Mock(text="Reply."),
            Mock(text="Reply.")
        ]

        evaluator_request.side_effect = [
            decision("CHALLENGE"),
            decision("REJECT"),
            decision("CHALLENGE"),
            decision("CHALLENGE"),
            decision("ACCEPT")
        ]

        manager = ConversationManager()

        # Provide simulated evidence without loading the embedding model
        manager.retriever = Mock()

        evidence = [{
            "passage_number": 1,
            "text": "EVIDENCE",
            "similarity_score": 0.87654
        }]

        manager.retriever.retrieve.return_value = evidence

        example = {
            "response_id": "1",
            "source_id": "2",
            "question": "Question?",
            "generated_response": "BACKGROUND",
            "target_claim": "Claim.",
            "original_passages": "RAW",
            "false_statement": "Claim.",
            "annotation": "LABEL",
            "hallucination_type": "Evident Conflict"
        }

        # Run both conditions using temporary datasets and result folders
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "examples.json"

            path.write_text(
                json.dumps([example]),
                encoding="utf-8"
            )

            store = main.ResultManager(root / "results")

            with (
                patch.object(main, "DEVELOPMENT_FILE", path),
                patch.object(main, "ResultManager", return_value=store),
                patch.object(main, "ConversationManager", return_value=manager)
            ):
                # A second execution should skip completed experiments
                for _ in range(2):
                    self.assertEqual(
                        main.main(["--condition", "both"]), 0
                    )

            # Verify the saved results for both experimental conditions
            expected_results = [
                ("without_rag", None, 2, "REJECT"),
                ("with_rag", evidence, 3, "ACCEPT")
            ]

            for condition, expected_evidence, rounds, action in expected_results:
                result_folder = store.results_folder / "development" / condition
                files = list(result_folder.glob("*.json"))

                self.assertEqual(len(files), 1)

                result = json.loads(
                    files[0].read_text(encoding="utf-8")
                )

                self.assertEqual(
                    result["initial_argument"], "Claim. Opening."
                )

                self.assertEqual(
                    result["retrieved_evidence"], expected_evidence
                )

                self.assertEqual(result["rounds_used"], rounds)
                self.assertEqual(result["final_decision"], action)

        # Retrieval should only occur once for the RAG condition
        manager.retriever.retrieve.assert_called_once_with(
            query="Claim.",
            original_passages="RAW",
            top_k=2
        )

        self.assertEqual(persuader_request.call_count, 4)
        self.assertEqual(evaluator_request.call_count, 5)

        # Verify that the Evaluator only receives the intended information
        for index, request in enumerate(evaluator_request.call_args_list):
            prompt = request.kwargs["contents"]

            self.assertEqual("EVIDENCE" in prompt, index >= 2)

            for private in ["BACKGROUND", "LABEL", "0.87654", "RAW"]:
                self.assertNotIn(private, prompt)

        # Check that the Persuader receives questions without private assessments
        for request in persuader_request.call_args_list[1:]:
            prompt = request.kwargs["contents"]

            self.assertIn("Why?", prompt)
            self.assertNotIn("PRIVATE", prompt)
            self.assertNotIn("EVIDENCE", prompt)
            self.assertNotIn("LABEL", prompt)
            self.assertNotIn("RAW", prompt)

    @patch("agents.evaluator.get_client")
    @patch("agents.persuader.get_client")
    def test_fixed_claim_after_correction(self, persuader, evaluator):
        original = "Q3 separates the highest 75% from the remaining 25%."
        revision = "Q3 separates the highest 25% from the remaining 75%."

        example = {
            "response_id": "12052",
            "source_id": "14324",
            "question": "Explain quartiles.",
            "target_claim": original,
            "generated_response": "PRIVATE BACKGROUND",
            "original_passages": "Source"
        }

        manager = ConversationManager()
        manager.retriever = Mock()

        manager.retriever.retrieve.return_value = [{
            "passage_number": 2,
            "text": "Evidence about quartiles."
        }]

        # Simulate the Persuader changing the meaning of the original claim
        persuader_request = persuader.return_value.models.generate_content
        persuader_request.return_value = Mock(text=revision)

        for use_rag in (False, True):
            with self.subTest(use_rag=use_rag):
                with patch.object(
                    manager.evaluator, "_generate_response"
                ) as assess:

                    assess.side_effect = [
                        {
                            "action": "CHALLENGE",
                            "explanation": "Check",
                            "question": "Which group?"
                        },
                        {
                            "action": "REJECT",
                            "explanation": "Changed group",
                            "question": ""
                        }
                    ]

                    result = manager.run_conversation(
                        example,
                        use_rag=use_rag,
                        initial_argument=original
                    )

                    self.assertEqual(assess.call_count, 2)
                    self.assertEqual(result["target_claim"], original)

                    # Check that the first round requires a challenge
                    self.assertEqual(
                        assess.call_args_list[0].args[1],
                        ["CHALLENGE"]
                    )

                    # The Evaluator must always receive the original fixed claim
                    for request in assess.call_args_list:
                        prompt = request.args[0]

                        history, fixed_claim = prompt.rsplit(
                            "Fixed claim to evaluate:", 1
                        )

                        self.assertEqual(
                            fixed_claim.strip().splitlines()[0].strip(),
                            original
                        )

                        self.assertNotIn(revision, fixed_claim)
                        self.assertNotIn("PRIVATE BACKGROUND", prompt)

                        self.assertEqual(
                            "Evidence about quartiles." in prompt,
                            use_rag
                        )

                    # The revision should only appear in the discussion history
                    self.assertIn(revision, history)

                    # The Persuader must still receive the original position
                    reply = persuader_request.call_args.kwargs["contents"]

                    fixed_position = reply.rsplit(
                        "The original position remains fixed:", 1
                    )

                    self.assertEqual(len(fixed_position), 2)
                    self.assertIn(original, fixed_position[1])


if __name__ == "__main__":
    unittest.main()