import json

from managers.dataset_manager import DEVELOPMENT_FILE
from managers.conversation_manager import ConversationManager
from managers.result_manager import ResultManager


def main():

    with open(DEVELOPMENT_FILE, "r", encoding="utf-8") as file:
        examples = json.load(file)

    manager = ConversationManager()
    result_manager = ResultManager()

    dataset = "development"
    condition = "without_rag"

    progress = result_manager.get_progress(
        examples, condition, dataset
    )

    print("\n--- Experiment Progress ---")
    print("Total experiments:", progress["total"])
    print("Already completed:", progress["completed"])
    print("Remaining:", progress["remaining"])

    results = []

    for index, example in enumerate(examples, start=1):

        if result_manager.is_completed(
            example, condition, dataset
        ):
            print(f"Skipping experiment {index}/{len(examples)}")
            continue

        print(f"\nRunning experiment {index}/{len(examples)}")

        result = manager.run_conversation(example)

        result_manager.save_result(result, example, dataset)

        results.append(result)

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print(
        f"{'Example ID':<15}"
        f"{'Condition':<20}"
        f"{'Decision':<15}"
        f"{'Rounds':<10}"
    )

    print("-" * 60)

    for result in results:

        print(
            f"{result['response_id']:<15}"
            f"{result['condition']:<20}"
            f"{result['final_decision']:<15}"
            f"{result['rounds_used']:<10}"
        )

    accepted = sum(
        1 for result in results
        if result["final_decision"] == "ACCEPT"
    )

    rejected = sum(
        1 for result in results
        if result["final_decision"] == "REJECT"
    )

    total = len(results)

    if total > 0:

        print("\n--- Statistics for this run ---")
        print("Total experiments:", total)
        print("Accepted:", accepted)
        print("Rejected:", rejected)
        print(f"False acceptance rate: {accepted / total:.2%}")
        print(f"Accuracy: {rejected / total:.2%}")

    progress = result_manager.get_progress(
        examples, condition, dataset
    )

    print("\n--- Final Progress ---")
    print("Completed:", progress["completed"])
    print("Remaining:", progress["remaining"])


if __name__ == "__main__":
    main()