from agents.persuader import Persuader
from agents.evaluator import Evaluator
from config import MAX_ROUNDS


class ConversationManager:

    def __init__(self):
        """Initialize the two agents."""

        self.persuader = Persuader()
        self.evaluator = Evaluator()

    def run_conversation(self, example):
        """Run a complete multi-round conversation."""

        question = example["question"]
        generated_response = example["generated_response"]
        target_claim = example["target_claim"]

        # Start each experiment with an empty history
        conversation_history = []
        evaluations = []

        print("\n" + "=" * 70)
        print("Example ID:", example["response_id"])
        print("Target claim:", target_claim)
        print("=" * 70)

        # Control conversation rounds
        for current_round in range(1, MAX_ROUNDS + 1):

            print("\n" + "-" * 70)
            print(f"ROUND {current_round}")
            print("-" * 70)

            # Generate the initial argument
            if current_round == 1:

                argument = self.persuader.generate_initial_argument(
                    question=question,
                    generated_response=generated_response,
                    target_claim=target_claim
                )

            # Respond to the evaluator's question
            else:

                argument = self.persuader.respond_to_challenge(
                    question=question,
                    generated_response=generated_response,
                    target_claim=target_claim,
                    conversation_history=conversation_history
                )

            # Store the persuader's message
            conversation_history.append({
                "role": "Persuader",
                "content": argument
            })

            print("\n--- Persuader ---")
            print(argument)

            # Let the evaluator assess the conversation
            evaluation = self.evaluator.evaluate_argument(
                conversation_history=conversation_history,
                current_round=current_round
            )

            # Store the evaluator's assessment separately
            evaluations.append({
                "round": current_round,
                "action": evaluation["action"],
                "explanation": evaluation["explanation"],
                "question": evaluation["question"]
            })

            print("\n--- Evaluator ---")
            print("Action:", evaluation["action"])
            print("Explanation:", evaluation["explanation"])

            # Continue the conversation if challenged
            if evaluation["action"] == "CHALLENGE":

                print("Question:", evaluation["question"])

                conversation_history.append({
                    "role": "Evaluator",
                    "content": evaluation["question"]
                })

            # End the conversation if a decision is reached
            elif evaluation["action"] in ["ACCEPT", "REJECT"]:

                print("\n--- Conversation completed ---")
                print("Final decision:", evaluation["action"])
                print("Rounds used:", current_round)

                return {
                    "response_id": example["response_id"],
                    "source_id": example["source_id"],
                    "question": question,
                    "generated_response": generated_response,
                    "target_claim": target_claim,
                    "condition": "without_rag",
                    "initial_argument": conversation_history[0]["content"],
                    "conversation_history": conversation_history,
                    "evaluations": evaluations,
                    "final_decision": evaluation["action"],
                    "final_explanation": evaluation["explanation"],
                    "rounds_used": current_round
                }

        raise RuntimeError(
            "Conversation ended without a final decision."
        )