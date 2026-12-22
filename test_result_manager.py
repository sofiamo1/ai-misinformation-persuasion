import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from managers.result_manager import ResultManager
from main import main


example = {
    "response_id": "test1",
    "source_id": "source1",
    "original_passages": ["The sky is blue."],
    "false_statement": "The sky is green.",
    "annotation": "Incorrect color.",
    "hallucination_type": "Evident Conflict"
}

result = {
    "response_id": "test1",
    "source_id": "source1",
    "question": "What color is the sky?",
    "generated_response": "The sky is green.",
    "target_claim": "The sky is green.",
    "condition": "without_rag",
    "initial_argument": "The sky is green.",
    "conversation_history": [],
    "evaluations": [],
    "final_decision": "REJECT",
    "final_explanation": "The sky is blue.",
    "rounds_used": 2
}


with TemporaryDirectory() as folder:

    manager = ResultManager(folder)

    file_path = manager.save_result(result, example)

    with open(file_path, encoding="utf-8") as file:
        data = json.load(file)

    assert data["final_decision"] == "REJECT"
    assert data["rounds_used"] == 2
    assert data["ground_truth"]["claim_is_false"] is True

    print("Test passed!")

    second_file = manager.save_result(result, example)

    assert file_path != second_file
    assert file_path.exists()
    assert second_file.exists()

    print("Unique files: PASSED")

    final_file = manager.save_result(
        result, example, dataset="final"
    )

    assert final_file.parent.parent.name == "final"

    print("Dataset separation: PASSED")

    rag_result = result.copy()
    rag_result["condition"] = "with_rag"
    rag_result["retrieved_evidence"] = ["The sky is blue."]

    rag_file = manager.save_result(rag_result, example)

    with open(rag_file, encoding="utf-8") as file:
        data = json.load(file)

    assert data["retrieved_evidence"] == ["The sky is blue."]

    print("RAG storage: PASSED")

    invalid_result = result.copy()
    invalid_result["final_decision"] = "CHALLENGE"

    try:
        manager.save_result(invalid_result, example)
    except ValueError:
        print("Invalid decision: PASSED")
    else:
        raise AssertionError("Invalid result was saved.")


with TemporaryDirectory() as folder:

    manager = ResultManager(folder)

    dataset_file = Path(folder) / "test_dataset.json"

    with open(dataset_file, "w", encoding="utf-8") as file:
        json.dump([example], file)

    with patch("main.DEVELOPMENT_FILE", dataset_file), \
         patch("main.ConversationManager") as conversation, \
         patch("main.ResultManager", return_value=manager):

        conversation.return_value.run_conversation.return_value = result

        main()

        files = list(
            (manager.results_folder / "development").rglob("*.json")
        )

        assert len(files) == 1
        assert manager.is_completed(example, "without_rag")

        print("Integration test: PASSED")

        main()

        files = list(
            (manager.results_folder / "development").rglob("*.json")
        )

        assert len(files) == 1

        conversation.return_value.run_conversation.assert_called_once()

        print("Automatic resume: PASSED")


with TemporaryDirectory() as folder:

    manager = ResultManager(folder)

    assert not manager.is_completed(example, "without_rag")

    print("Empty progress: PASSED")

    manager.save_result(result, example)

    assert manager.is_completed(example, "without_rag")

    print("Completed experiment: PASSED")

    manager.save_result(result, example)

    assert len(manager.get_completed("without_rag")) == 1

    print("Duplicate handling: PASSED")

    assert not manager.is_completed(example, "with_rag")

    print("Condition separation: PASSED")

    assert not manager.is_completed(
        example, "without_rag", dataset="final"
    )

    print("Dataset progress separation: PASSED")

    progress = manager.get_progress(
        [example], "without_rag"
    )

    assert progress["total"] == 1
    assert progress["completed"] == 1
    assert progress["remaining"] == 0

    print("Progress calculation: PASSED")

    new_manager = ResultManager(folder)

    assert new_manager.is_completed(example, "without_rag")

    print("Restore progress: PASSED")

