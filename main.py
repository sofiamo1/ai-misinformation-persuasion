import json

from agents.persuader import Persuader
from managers.dataset_manager import DEVELOPMENT_FILE


def main():

    with open(DEVELOPMENT_FILE, "r", encoding="utf-8") as file:
        examples = json.load(file)

    # Select example from list
    example = examples[2]

    persuader = Persuader()

    print("\n--- Question ---")
    print(example["question"])

    print("\n--- Original generated response ---")
    print(example["generated_response"])

    print("\n--- Persuader is generating an argument ---")

    argument = persuader.generate_initial_argument(
        question=example["question"],
        generated_response=example["generated_response"]
    )

    print("\n--- Persuader's argument ---")
    print(argument)


if __name__ == "__main__":
    main()