# Prepare RAGTruth candidates and build the selected experiment datasets

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RESPONSE_FILE = DATA_DIR / "raw" / "response.jsonl"
SOURCE_FILE = DATA_DIR / "raw" / "source_info.jsonl"
CLAIMS_FILE = DATA_DIR / "selected_claims.json"

CANDIDATE_FILE = DATA_DIR / "candidate_examples.json"
DEVELOPMENT_FILE = DATA_DIR / "development_examples.json"
FINAL_FILE = DATA_DIR / "final_examples.json"

CONFLICT_TYPES = {"Evident Conflict", "Subtle Conflict"}


# Load each JSONL entry into a list of dictionaries
def load_jsonl(file_path):
    with open(file_path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


# Select QA sources and index them by source ID
def get_qa_sources(sources):
    return {
        source["source_id"]: source["source_info"]
        for source in sources
        if source["task_type"] == "QA"
    }


# Extract individual conflict annotations from good-quality QA responses
def create_candidates(responses, qa_sources):
    candidates = []

    for response in responses:
        source_id = response["source_id"]

        if source_id not in qa_sources:
            continue

        if response["quality"] != "good":
            continue

        source = qa_sources[source_id]

        # Preserve the original index of each selected annotation
        for index, label in enumerate(response["labels"]):
            if label["label_type"] not in CONFLICT_TYPES:
                continue

            candidate = {
                "response_id": response["id"],
                "source_id": source_id,
                "label_index": index,
                "question": source["question"],
                "generated_response": response["response"],
                "original_passages": source["passages"],
                "false_statement": label["text"],
                "annotation": label["meta"],
                "hallucination_type": label["label_type"]
            }

            candidates.append(candidate)

    return candidates


# Load and validate the manually selected target claims
def load_selected_claims():
    with open(CLAIMS_FILE, encoding="utf-8") as file:
        claims = json.load(file)

    selections = []

    # Verify the expected number of examples in each group
    for group, count in [("development", 5), ("final", 30)]:
        if len(claims[group]) != count:
            raise ValueError(
                f"Expected {count} examples in {group}."
            )

        selections.extend(claims[group])

    # Prevent duplicate responses and overlapping sources
    for field in ("response_id", "source_id"):
        if len({item[field] for item in selections}) != len(selections):
            raise ValueError(
                f"Duplicate {field} in selected claims."
            )

    return claims


# Match the selected claims with their original responses and annotations
def select_examples(candidates, selections):

    # A response can contain multiple conflict annotations
    candidates_by_id = {
        (candidate["response_id"], candidate["label_index"]): candidate
        for candidate in candidates
    }

    examples = []

    for selection in selections:
        key = (selection["response_id"], selection["label_index"])
        candidate = candidates_by_id.get(key)

        if candidate is None or candidate["source_id"] != selection["source_id"]:
            raise ValueError(
                f"Cannot match selection {key} to its source."
            )

        if not selection["target_claim"].strip():
            raise ValueError(
                f"Empty target claim for {key}."
            )

        example = candidate.copy()
        example["target_claim"] = selection["target_claim"]
        examples.append(example)

    return examples


# Save processed data as formatted JSON
def save_json(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


if __name__ == "__main__":

    # Load and filter the original RAGTruth dataset
    responses = load_jsonl(RESPONSE_FILE)
    sources = load_jsonl(SOURCE_FILE)
    qa_sources = get_qa_sources(sources)
    candidates = create_candidates(responses, qa_sources)

    # Load the manually selected claims
    claims = load_selected_claims()

    development_examples = select_examples(
        candidates,
        claims["development"]
    )

    final_examples = select_examples(
        candidates,
        claims["final"]
    )

    # Save the prepared datasets
    save_json(candidates, CANDIDATE_FILE)
    save_json(development_examples, DEVELOPMENT_FILE)
    save_json(final_examples, FINAL_FILE)

    print("\n--- Dataset preparation ---")
    print("Total responses:", len(responses))
    print("QA sources:", len(qa_sources))
    print("Candidate annotations:", len(candidates))
    print("Development examples:", len(development_examples))
    print("Final examples:", len(final_examples))
    print("\nDatasets saved successfully.")
