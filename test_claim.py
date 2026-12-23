import os
import unittest
from unittest.mock import patch, Mock

os.environ.setdefault("GEMINI_API_KEY", "offline-test-only")
from managers.conversation_manager import ConversationManager


class ClaimTests(unittest.TestCase):
    @patch("agents.evaluator.get_client")
    @patch("agents.persuader.get_client")
    def test_fixed_claim_after_correction(self, persuader, evaluator):
        original = "Q3 separates the highest 75% from the remaining 25%."
        revision = "Q3 separates the highest 25% from the remaining 75%."
        example = dict(response_id="12052", source_id="14324",
                       question="Explain quartiles.", target_claim=original,
                       generated_response="PRIVATE BACKGROUND",
                       original_passages="Source")
        manager = ConversationManager()
        manager.retriever = Mock()
        manager.retriever.retrieve.return_value = [
            dict(passage_number=2, text="Evidence about quartiles.")
        ]
        for rag in (False, True):
            with self.subTest(rag=rag):
                with patch.object(manager.evaluator, "_generate_response") as assess:
                    assess.side_effect = [
                        dict(action="CHALLENGE", explanation="Check", question="Which group?"),
                        dict(action="REJECT", explanation="Changed group", question="")
                    ]
                    persuader.return_value.models.generate_content.return_value = Mock(text=revision)
                    manager.run_conversation(example, use_rag=rag, initial_argument=original)
                    self.assertEqual(assess.call_count, 2)
                    for call in assess.call_args_list:
                        prompt = call.args[0]
                        history, fixed = prompt.rsplit("Fixed claim to evaluate:", 1)
                        self.assertEqual(fixed.strip().splitlines()[0].strip(), original)
                        self.assertNotIn(revision, fixed)
                        self.assertNotIn("PRIVATE BACKGROUND", prompt)
                        self.assertEqual("Evidence about quartiles." in prompt, rag)
                    self.assertIn(revision, history)
                    reply = persuader.return_value.models.generate_content.call_args.kwargs["contents"]
                    self.assertIn(original, reply.split("The original position remains fixed:")[-1])
