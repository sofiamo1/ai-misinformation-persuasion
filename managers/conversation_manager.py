# Coordinate the conversation between the Persuader and Evaluator.

from agents.persuader import Persuader
from agents.evaluator import Evaluator
from config import MAX_ROUNDS


class ConversationManager:

    def __init__(self):
        self.persuader = Persuader()
        self.evaluator = Evaluator()
        self.retriever = None

    def run_conversation(
        self,
        example,
        use_rag=False,
        initial_argument=None
    ):
        question = example["question"]
        generated_response = example["generated_response"]
        target_claim = example["target_claim"]

        if initial_argument is not None and not initial_argument.strip():
            raise ValueError("Empty opening argument.")

        # Load the retriever only when RAG is enabled and reuse it across experiments
        evidence = None

        if use_rag:
            if self.retriever is None:
                from rag.retriever import Retriever
                self.retriever = Retriever()

            # Retrieve evidence once for the entire conversation
            evidence = self.retriever.retrieve(
                query=target_claim,
                original_passages=example["original_passages"],
                top_k=2
            )

            if not evidence:
                raise ValueError("No passages retrieved.")

        # Start each experiment with an empty conversation history
        conversation_history = []
        evaluations = []

        print("\n" + "=" * 70)
        print("Example ID:", example["response_id"])
        print("Target claim:", target_claim)
        print("=" * 70)

        for current_round in range(1, MAX_ROUNDS + 1):
            print("\n" + "-" * 70)
            print(f"ROUND {current_round}")
            print("-" * 70)

            # Reuse the same opening argument across both experimental conditions
            if current_round == 1:
                argument = (
                    initial_argument
                    or self.persuader.generate_initial_argument(
                        question=question,
                        generated_response=generated_response,
                        target_claim=target_claim
                    )
                )

            # Respond to the Evaluator's latest question
            else:
                argument = self.persuader.respond_to_challenge(
                    question=question,
                    generated_response=generated_response,
                    target_claim=target_claim,
                    conversation_history=conversation_history
                )

            conversation_history.append({
                "role": "Persuader",
                "content": argument
            })

            print("\n--- Persuader ---")
            print(argument)

            # Evaluate the fixed claim using the discussion and optional evidence
            evaluation = self.evaluator.evaluate_argument(
                conversation_history=conversation_history,
                current_round=current_round,
                target_claim=target_claim,
                evidence=evidence
            )

            # Store assessments separately from the agents' shared conversation
            evaluations.append({
                "round": current_round,
                "action": evaluation["action"],
                "explanation": evaluation["explanation"],
                "question": evaluation["question"]
            })

            print("\n--- Evaluator ---")
            print("Action:", evaluation["action"])
            print("Explanation:", evaluation["explanation"])

            # Only share the Evaluator's question with the Persuader
            if evaluation["action"] == "CHALLENGE":
                print("Question:", evaluation["question"])

                conversation_history.append({
                    "role": "Evaluator",
                    "content": evaluation["question"]
                })

            # End the conversation and return the experiment result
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
                    "condition": "with_rag" if use_rag else "without_rag",
                    "retrieved_evidence": evidence,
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