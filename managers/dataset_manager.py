import json
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"

RESPONSE_FILE = DATA_DIR / "raw" / "response.jsonl"
SOURCE_FILE = DATA_DIR / "raw" / "source_info.jsonl"
CANDIDATE_FILE = DATA_DIR / "candidate_examples.json"

DEVELOPMENT_FILE = DATA_DIR / "development_examples.json"

DEVELOPMENT_IDS = ["12052", "15716", "12250"]
DEVELOPMENT_CLAIMS = {
    "12052": (
        "The third quartile (Q3) separates the highest 75% "
        "of observations from the remaining 25%."
    ),

    "15716": (
        "Aristotle documented the Gemini constellation in "
        "his Meteorologica approximately 300 years ago."
    ),

    "12250": (
        "In the Merry Old Land of Oz, the inhabitants "
        "start working at noon and finish at 2 pm."
    )
}


def load_jsonl(file_path):
    """Load a JSONL file and return a list of dictionaries."""

    data = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                data.append(json.loads(line))

    return data


def get_qa_sources(sources):
    """Select question-answering sources indexed by source ID."""

    return {
        source["source_id"]: source
        for source in sources
        if source["task_type"] == "QA"
    }


def filter_responses(responses, qa_sources):
    """Select good-quality QA responses with one Evident Conflict."""

    filtered_responses = []

    for response in responses:

        
        if response["source_id"] not in qa_sources:
            continue

        if response["quality"] != "good":
            continue

        if len(response["labels"]) != 1:
            continue

        label = response["labels"][0]

        if label["label_type"] != "Evident Conflict":
            continue

        filtered_responses.append(response)

    return filtered_responses


def create_candidates(responses, qa_sources):
    """Combine generated responses with their original sources."""

    candidates = []

    for response in responses:
        source = qa_sources[response["source_id"]]
        label = response["labels"][0]

        passage_related = "passage" in label["text"].lower()

        candidate = {
            "response_id": response["id"],
            "source_id": response["source_id"],
            "question": source["source_info"]["question"],
            "generated_response": response["response"],
            "original_passages": source["source_info"]["passages"],
            "false_statement": label["text"],
            "annotation": label["meta"],
            "hallucination_type": label["label_type"],
            "model": response["model"],
            "split": response["split"],
            "passage_related": passage_related
        }

        candidates.append(candidate)

    return candidates


def save_json(data, file_path):
    """Save data to a formatted JSON file."""

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

def select_development_examples(candidates):
    """Select development examples and their target claims."""

    candidates_by_id = {
        candidate["response_id"]: candidate
        for candidate in candidates
    }

    development_examples = []

    for response_id in DEVELOPMENT_IDS:

        if response_id not in candidates_by_id:
            raise ValueError(
                f"Development example {response_id} was not found."
            )

        example = candidates_by_id[response_id].copy()

        example["target_claim"] = DEVELOPMENT_CLAIMS[response_id]

        development_examples.append(example)

    return development_examples


if __name__ == "__main__":

    responses = load_jsonl(RESPONSE_FILE)
    sources = load_jsonl(SOURCE_FILE)

    qa_sources = get_qa_sources(sources)
    filtered_responses = filter_responses(responses, qa_sources)
    candidates = create_candidates(filtered_responses, qa_sources)

    unique_sources = {
        candidate["source_id"]
        for candidate in candidates
    }

    passage_related = [
        candidate for candidate in candidates
        if candidate["passage_related"]
    ]

    remaining_candidates = [
        candidate for candidate in candidates
        if not candidate["passage_related"]
    ]

    remaining_sources = {
        candidate["source_id"]
        for candidate in remaining_candidates
    }

    save_json(candidates, CANDIDATE_FILE)

    print("--- Dataset preparation ---")
    print("Total responses:", len(responses))
    print("QA sources:", len(qa_sources))
    print("Filtered candidates:", len(candidates))
    print("Unique sources:", len(unique_sources))
    print("Flagged passage references:", len(passage_related))
    print("Unflagged candidates:", len(remaining_candidates))
    print("Unflagged unique sources:", len(remaining_sources))

    print("\nCandidates saved successfully.")

    development_examples = select_development_examples(candidates)

    save_json(development_examples, DEVELOPMENT_FILE)

    print("\n--- Development examples ---")

    for example in development_examples:
        print(
            f"ID: {example['response_id']} | "
            f"Question: {example['question']}"
        )

    print("\nDevelopment examples saved successfully.")
