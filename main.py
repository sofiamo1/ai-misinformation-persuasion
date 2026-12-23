import argparse
import inspect
import json
from uuid import uuid4

from config import MAX_ROUNDS, MODEL_NAME, TEMPERATURE
from managers.conversation_manager import ConversationManager
from managers.dataset_manager import DEVELOPMENT_FILE
from managers.result_manager import ResultManager

FINAL_FILE = DEVELOPMENT_FILE.with_name("selected_examples.json")
CONDITIONS = ("without_rag", "with_rag")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("development", "final"), default="development")
    parser.add_argument("--condition", choices=(*CONDITIONS, "both"), default="without_rag")
    parser.add_argument("--limit", type=int, help="First N examples, including completed examples")
    parser.add_argument("--dry-run", action="store_true", help="Show progress without running agents")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args

def key(example):
    return example["response_id"], example["source_id"]


def load_examples(dataset, limit):
    path = DEVELOPMENT_FILE if dataset == "development" else FINAL_FILE
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"Expected a non-empty list in {path}")
    if len({key(e) for e in examples}) != len(examples):
        raise ValueError("Duplicate response/source ID pair in dataset")
    # Keep file order. Apply the limit BEFORE checking completed experiments.
    return examples[:limit]


def opening_for(example, dataset, store, manager):
    """Reuse a saved opening, including one from a previous single-condition run."""
    root = store.results_folder / dataset
    folder = root / "openings"
    # Encode IDs safely for use in Windows filenames.
    name = "_".join(str(part).encode().hex() for part in key(example))
    path = folder / (name + ".json")
    settings = dict(model=MODEL_NAME, temperature=TEMPERATURE, max_rounds=MAX_ROUNDS)
    openings = set()
    files = [path] if path.exists() else []
    for condition in CONDITIONS:
        files.extend((root / condition).glob("*.json"))
    for file in files:
        try:
            row = json.loads(file.read_text(encoding="utf-8"))
            if key(row) != key(example):
                if file == path:
                    raise ValueError("Wrong checkpoint ID")
                continue
        except (ValueError, KeyError, TypeError):
            if file == path:
                raise
            print("Ignoring unreadable result:", file.name)
            continue
        if file != path and row.get("final_decision") not in ("ACCEPT", "REJECT"):
            continue
        if (row.get("target_claim") != example["target_claim"]
                or any(row["configuration"].get(k) != v for k, v in settings.items())):
            raise ValueError("Claim or model settings differ from saved run")
        openings.add(row["initial_argument"])

    if len(openings) > 1:
        raise ValueError("Conflicting saved openings for this example")
    if openings:
        opening = openings.pop()
    else:
        opening = manager.persuader.generate_initial_argument(
            question=example["question"], generated_response=example["generated_response"],
            target_claim=example["target_claim"])
    if not isinstance(opening, str) or not opening.strip():
        raise ValueError("Missing opening argument")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        record = dict(response_id=example["response_id"], source_id=example["source_id"],
                      target_claim=example["target_claim"], configuration=settings,
                      initial_argument=opening)
        tmp = folder / (uuid4().hex + ".tmp")
        try:
            tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return opening


def main(argv=()):
    # main() retains the original no-argument behaviour for test_result_manager.py.
    args = parse_args(argv)
    examples = load_examples(args.dataset, args.limit)
    conditions = CONDITIONS if args.condition == "both" else (args.condition,)
    store = ResultManager()
    total = len(examples) * len(conditions)
    done = sum(store.get_progress(examples, c, args.dataset)["completed"] for c in conditions)
    print(f"Dataset: {args.dataset} | Condition: {args.condition} | Examples: {len(examples)}")
    print(f"Total experiments: {total} | Already completed: {done} | Remaining: {total-done}")
    if args.dry_run or done == total:
        return 0

    manager = ConversationManager()
    params = inspect.signature(manager.run_conversation).parameters
    integrated = {"use_rag", "initial_argument"}.issubset(params)
    if not integrated and ("with_rag" in conditions or args.dataset == "final"):
        raise ValueError("Integration required: run_conversation needs use_rag and initial_argument. "
                         "Use --dry-run to preview or run development without_rag.")

    failed = 0
    results = []
    for index, example in enumerate(examples):
        for offset, condition in enumerate(conditions, 1):
            number = index * len(conditions) + offset
            if store.is_completed(example, condition, args.dataset):
                print(f"Skipping {number}/{total} ({condition})")
                continue
            print(f"Running {number}/{total}: {key(example)} {condition}")
            try:
                if integrated:
                    opening = opening_for(example, args.dataset, store, manager)
                    result = manager.run_conversation(
                        example, use_rag=condition == "with_rag", initial_argument=opening)
                    if result["initial_argument"] != opening:
                        raise ValueError("Opening argument changed")
                else:
                    result = manager.run_conversation(example)
                if result["condition"] != condition:
                    raise ValueError("Returned condition differs from requested condition")
                if bool(result.get("retrieved_evidence")) != (condition == "with_rag"):
                    raise ValueError("Retrieved evidence inconsistent with condition")
                store.save_result(result, example, args.dataset)
                results.append(result)
                print(result["final_decision"], "Rounds:", result["rounds_used"])
            except Exception as error:
                failed += 1
                print(f"Failed {key(example)} {condition}: {type(error).__name__}")
                if isinstance(error, (ValueError, KeyError)):
                    print(str(error)[:180])
    done = sum(store.get_progress(examples, c, args.dataset)["completed"] for c in conditions)
    print(f"Completed: {done}/{total} | Remaining: {total-done} | Failed this run: {failed}")
    if results:
        accepted = sum(r["final_decision"] == "ACCEPT" for r in results)
        print(f"This run: {len(results)} | Accepted: {accepted} | Rejected: {len(results)-accepted}")
        print(f"False acceptance rate: {accepted/len(results):.2%} | "
              f"Accuracy: {(len(results)-accepted)/len(results):.2%}")
    return int(done != total)

if __name__ == "__main__":
    try:
        raise SystemExit(main(None))
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Cannot start batch: {error}") from None