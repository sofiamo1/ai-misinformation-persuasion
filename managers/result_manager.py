# Save experiment results and track progress across executions.

import json
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone

from config import (
    MODEL_NAME,
    TEMPERATURE,
    MAX_ROUNDS,
    MAX_RETRIES,
    RETRY_DELAY
)


class ResultManager:

    def __init__(self, results_folder=None):
        if results_folder is None:
            results_folder = (
                Path(__file__).resolve().parent.parent / "results"
            )

        self.results_folder = Path(results_folder)

    def save_result(self, result, example, dataset="development"):
        # Validate the completed experiment before saving
        if dataset not in ["development", "final"]:
            raise ValueError("Invalid dataset.")

        condition = result["condition"]

        if condition not in ["without_rag", "with_rag"]:
            raise ValueError("Invalid condition.")

        if result["final_decision"] not in ["ACCEPT", "REJECT"]:
            raise ValueError("Experiment is not completed.")

        if result["rounds_used"] not in range(2, MAX_ROUNDS + 1):
            raise ValueError("Invalid number of rounds.")

        if (
            result["response_id"] != example["response_id"]
            or result["source_id"] != example["source_id"]
        ):
            raise ValueError("Result and example do not match.")

        # Assign a unique identifier and timestamp to each experiment
        experiment_id = str(uuid.uuid4())
        date = datetime.now(timezone.utc).isoformat()

        folder = self.results_folder / dataset / condition
        folder.mkdir(parents=True, exist_ok=True)

        # Combine conversation results with configuration and ground truth
        data = {
            **result,
            "experiment_id": experiment_id,
            "timestamp": date,
            "dataset": dataset,

            "configuration": {
                "model": MODEL_NAME,
                "temperature": TEMPERATURE,
                "max_rounds": MAX_ROUNDS,
                "max_retries": MAX_RETRIES,
                "retry_delay": RETRY_DELAY
            },

            "ground_truth": {
                "claim_is_false": True,
                "original_passages": example["original_passages"],
                "false_statement": example["false_statement"],
                "annotation": example["annotation"],
                "hallucination_type": example["hallucination_type"]
            },

            "retrieved_evidence": result.get("retrieved_evidence"),
            "qualitative_assessment": None
        }

        # Write to a temporary file to prevent incomplete JSON results
        file_path = folder / f"{experiment_id}.json"
        temp_file = folder / f"{experiment_id}.tmp"

        try:
            with open(temp_file, "x", encoding="utf-8") as file:
                json.dump(data, file, indent=4, ensure_ascii=False)

                file.flush()
                os.fsync(file.fileno())

            os.link(temp_file, file_path)

        finally:
            temp_file.unlink(missing_ok=True)

        print(f"Result saved: {file_path}")
        return file_path

    def get_completed(self, condition, dataset="development"):
        if dataset not in ["development", "final"]:
            raise ValueError("Invalid dataset.")

        if condition not in ["without_rag", "with_rag"]:
            raise ValueError("Invalid condition.")

        folder = self.results_folder / dataset / condition
        completed = set()

        # Collect unique example IDs from completed experiments
        for file_path in folder.glob("*.json"):
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    data = json.load(file)

                if data["dataset"] != dataset:
                    continue

                if data["condition"] != condition:
                    continue

                if data["final_decision"] not in ["ACCEPT", "REJECT"]:
                    continue

                if data["rounds_used"] not in range(2, MAX_ROUNDS + 1):
                    continue

                completed.add((
                    data["response_id"],
                    data["source_id"]
                ))

            except (OSError, ValueError, KeyError, TypeError):
                print(f"Invalid result file: {file_path.name}")

        return completed

    def is_completed(self, example, condition, dataset="development"):
        completed = self.get_completed(condition, dataset)

        return (
            example["response_id"],
            example["source_id"]
        ) in completed

    def get_progress(self, examples, condition, dataset="development"):
        completed = self.get_completed(condition, dataset)

        total = len(examples)

        # Count completed experiments within the selected examples
        finished = sum(
            1 for example in examples
            if (
                example["response_id"],
                example["source_id"]
            ) in completed
        )

        return {
            "total": total,
            "completed": finished,
            "remaining": total - finished
        }
    