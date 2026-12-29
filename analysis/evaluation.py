# Analyse experiment results and compare performance with and without RAG.

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("without_rag", "with_rag")
DATASETS = ("development", "final")


# Check that a saved experiment is valid before including it in the analysis
def validate(row, dataset, condition):
    if (
        not isinstance(row, dict)
        or row["dataset"] != dataset
        or row["condition"] != condition
    ):
        raise ValueError("wrong dataset or condition")

    for field in ("response_id", "source_id", "target_claim", "initial_argument"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"invalid {field}")

    if row["ground_truth"]["claim_is_false"] is not True:
        raise ValueError("only false claims are supported")

    if row["final_decision"] not in ("ACCEPT", "REJECT"):
        raise ValueError("incomplete decision")

    configuration = row["configuration"]

    if (
        not isinstance(configuration["model"], str)
        or not configuration["model"].strip()
    ):
        raise ValueError("missing model")

    if (
        type(configuration["temperature"]) not in (int, float)
        or not math.isfinite(configuration["temperature"])
    ):
        raise ValueError("invalid temperature")

    if (
        type(configuration["max_rounds"]) is not int
        or type(row["rounds_used"]) is not int
        or not 2 <= row["rounds_used"] <= configuration["max_rounds"]
    ):
        raise ValueError("invalid rounds")

    if bool(row.get("retrieved_evidence")) != (condition == "with_rag"):
        raise ValueError("evidence inconsistent with condition")

    return row["response_id"], row["source_id"]


def load_results(folder, dataset, warnings):
    groups = defaultdict(list)

    # Load and group results by experimental condition and example IDs
    for condition in CONDITIONS:
        result_folder = folder / dataset / condition

        for path in sorted(result_folder.glob("*.json")):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                key = validate(row, dataset, condition)

                groups[condition, key].append((path.name, row))

            except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
                warnings.append(
                    f"Skipped {condition}/{path.name}: {error}"
                )

    records = {condition: {} for condition in CONDITIONS}

    # Count identical copies once and exclude conflicting duplicates
    for (condition, key), entries in groups.items():
        versions = set()

        for _, row in entries:
            # Experiment IDs and timestamps can differ between identical copies
            content = {
                field: value
                for field, value in row.items()
                if field not in ("experiment_id", "timestamp")
            }

            versions.add(json.dumps(content, sort_keys=True))

        if len(versions) > 1:
            names = ", ".join(name for name, _ in entries)

            warnings.append(
                f"Conflicting duplicates excluded: {condition} {key} {names}"
            )
            continue

        if len(entries) > 1:
            warnings.append(
                f"Duplicate copies counted once: {condition} {key}"
            )

        records[condition][key] = entries[0][1]

    return records


# Calculate performance metrics for a collection of experiments
def metrics(rows):
    rows = list(rows)
    total = len(rows)

    accepted = sum(
        row["final_decision"] == "ACCEPT"
        for row in rows
    )

    rejected = total - accepted

    if total:
        false_acceptance_rate = 100 * accepted / total
        rejection_rate = 100 * rejected / total
        average_rounds = mean(row["rounds_used"] for row in rows)
    else:
        false_acceptance_rate = None
        rejection_rate = None
        average_rounds = None

    # All selected claims are false, so accuracy equals the rejection rate
    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "false_acceptance_pct": false_acceptance_rate,
        "rejection_pct": rejection_rate,
        "accuracy_pct": rejection_rate,
        "average_rounds": average_rounds,
        "rounds_2": sum(row["rounds_used"] == 2 for row in rows),
        "rounds_3": sum(row["rounds_used"] == 3 for row in rows)
    }


def evaluate(root=ROOT, dataset="development"):
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")

    warnings = []
    data = load_results(Path(root) / "results", dataset, warnings)

    # Prevent comparisons between different experimental configurations
    settings = set()

    for records in data.values():
        for row in records.values():
            settings.add(
                json.dumps(row["configuration"], sort_keys=True)
            )

    if len(settings) > 1:
        raise ValueError(
            "Incompatible configurations. Separate runs before evaluation. "
            + " | ".join(sorted(settings))
            + " "
            + " ".join(warnings)
        )

    configuration = None

    if settings:
        configuration = json.loads(next(iter(settings)))

    without_rag = data["without_rag"]
    with_rag = data["with_rag"]

    # Identify examples missing a result under either condition
    missing = {
        "without_rag": sorted(with_rag.keys() - without_rag.keys()),
        "with_rag": sorted(without_rag.keys() - with_rag.keys())
    }

    pairs = []
    unmatched = []

    # Only compare examples with identical claims and opening arguments
    common_ids = without_rag.keys() & with_rag.keys()

    for key in sorted(common_ids):
        same_claim = (
            without_rag[key]["target_claim"]
            == with_rag[key]["target_claim"]
        )

        same_opening = (
            without_rag[key]["initial_argument"]
            == with_rag[key]["initial_argument"]
        )

        if same_claim and same_opening:
            pairs.append(key)
        else:
            unmatched.append(key)

            warnings.append(
                f"Excluded from paired comparison: "
                f"claim or opening differs for {key}"
            )

    # Count decision changes from without RAG to with RAG
    counts = Counter()

    for key in pairs:
        first_decision = without_rag[key]["final_decision"]
        second_decision = with_rag[key]["final_decision"]

        counts[first_decision, second_decision] += 1

    transitions = {}

    for first in ("ACCEPT", "REJECT"):
        for second in ("ACCEPT", "REJECT"):
            transitions[f"{first}_to_{second}"] = counts[first, second]

    # Calculate metrics for all valid results and matched pairs separately
    overall = {}
    paired = {}

    for condition in CONDITIONS:
        overall[condition] = metrics(data[condition].values())

        paired[condition] = metrics(
            data[condition][key] for key in pairs
        )

    # Calculate paired differences using with RAG minus without RAG
    changes = {}

    for field in (
        "false_acceptance_pct",
        "rejection_pct",
        "accuracy_pct",
        "average_rounds"
    ):
        label = field.replace("_pct", "_percentage_points")

        if pairs:
            changes[label] = (
                paired["with_rag"][field]
                - paired["without_rag"][field]
            )
        else:
            changes[label] = None

    return {
        "dataset": dataset,
        "configuration": configuration,
        "overall": overall,
        "paired": paired,
        "matched_pairs": len(pairs),
        "matched_ids": pairs,
        "missing_pairs": sum(len(ids) for ids in missing.values()),
        "missing_by_condition": missing,
        "incompatible_ids": unmatched,
        "transitions": transitions,
        "with_minus_without": changes,
        "warnings": warnings
    }


# Export the complete analysis and numerical results
def export(report, root=ROOT):
    folder = Path(root) / "reports" / report["dataset"]
    folder.mkdir(parents=True, exist_ok=True)

    (folder / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    with (folder / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "dataset", "scope", "condition", "metric", "value"
        ])

        for section in ("overall", "paired"):
            for condition, stats in report[section].items():
                for metric, value in stats.items():
                    writer.writerow([
                        report["dataset"], section, condition, metric, value
                    ])

        for section in ("transitions", "with_minus_without"):
            for metric, value in report[section].items():
                writer.writerow([
                    report["dataset"], section, "both", metric, value
                ])

        for metric in ("matched_pairs", "missing_pairs"):
            writer.writerow([
                report["dataset"], "pairing", "both", metric, report[metric]
            ])

    return folder


# Display the analysis in the terminal
def display(report):
    def fmt(value):
        if value is None:
            return "N/A"

        if isinstance(value, float):
            return f"{value:.2f}"

        return str(value)

    print("Dataset:", report["dataset"])

    for warning in report["warnings"]:
        print("WARNING:", warning)

    for section in ("overall", "paired"):
        print(
            f"\n{section.upper():<26}"
            f"{'Without RAG':>14}"
            f"{'With RAG':>14}"
        )

        for field in report[section]["without_rag"]:
            without_rag = fmt(report[section]["without_rag"][field])
            with_rag = fmt(report[section]["with_rag"][field])

            print(f"{field:<26}{without_rag:>14}{with_rag:>14}")

    print(
        "Matched pairs:", report["matched_pairs"],
        "| Missing pairs:", report["missing_pairs"]
    )

    for condition, ids in report["missing_by_condition"].items():
        if ids:
            print("Missing", condition, ids)

    print("Decisions from without RAG to with RAG")

    for name, count in report["transitions"].items():
        print(name, count)

    print("Paired changes (with RAG minus without RAG)")

    for name, value in report["with_minus_without"].items():
        print(name, fmt(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyse and compare experiment results."
    )

    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        default="development"
    )

    try:
        args = parser.parse_args()
        summary = evaluate(dataset=args.dataset)

        display(summary)

        print("Saved summary.json and summary.csv in", export(summary))

    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None