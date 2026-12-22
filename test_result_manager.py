import json
from tempfile import TemporaryDirectory
from managers.result_manager import ResultManager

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

        # Test that results are not overwritten
    second_file = manager.save_result(result, example)

    assert file_path != second_file
    assert file_path.exists()
    assert second_file.exists()

    print("Unique files: PASSED")

    # Test final dataset
    final_file = manager.save_result(
        result, example, dataset="final"
    )

    assert final_file.parent.parent.name == "final"

    print("Dataset separation: PASSED")

    # Test RAG results
    rag_result = result.copy()
    rag_result["condition"] = "with_rag"
    rag_result["retrieved_evidence"] = ["The sky is blue."]

    rag_file = manager.save_result(rag_result, example)

    with open(rag_file, encoding="utf-8") as file:
        data = json.load(file)

    assert data["retrieved_evidence"] == ["The sky is blue."]

    print("RAG storage: PASSED")

    # Test invalid decision
    invalid_result = result.copy()
    invalid_result["final_decision"] = "CHALLENGE"

    try:
        manager.save_result(invalid_result, example)
    except ValueError:
        print("Invalid decision: PASSED")
    else:
        raise AssertionError("Invalid result was saved.")

from unittest.mock import patch
from main import main

with TemporaryDirectory() as folder:

    manager = ResultManager(folder)

    with patch("main.json.load", return_value=[example]), \
         patch("main.ConversationManager") as conversation, \
         patch("main.ResultManager", return_value=manager):

        conversation.return_value.run_conversation.return_value = result

        main()

        files = list(manager.results_folder.rglob("*.json"))

        assert len(files) == 1

        print("Integration test: PASSED")