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


def validate(row, dataset, condition):
    if not isinstance(row, dict) or row["dataset"] != dataset or row["condition"] != condition:
        raise ValueError("wrong dataset or condition")
    
    for field in ("response_id", "source_id", "target_claim", "initial_argument"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"invalid {field}")
        
    if row["ground_truth"]["claim_is_false"] is not True:
        raise ValueError("only false claims are supported")
    
    if row["final_decision"] not in ("ACCEPT", "REJECT"):
        raise ValueError("incomplete decision")
    
    cfg = row["configuration"]

    if not isinstance(cfg["model"], str) or not cfg["model"].strip():
        raise ValueError("missing model")
    
    if type(cfg["temperature"]) not in (int, float) or not math.isfinite(cfg["temperature"]):
        raise ValueError("invalid temperature")
    
    if (type(cfg["max_rounds"]) is not int or type(row["rounds_used"]) is not int or not 2 <= row["rounds_used"] <= cfg["max_rounds"]):
        raise ValueError("invalid rounds")
    
    if bool(row.get("retrieved_evidence")) != (condition == "with_rag"):
        raise ValueError("evidence inconsistent with condition")
    
    return row["response_id"], row["source_id"]


def load_results(folder, dataset, warnings):
    groups = defaultdict(list)
    for condition in CONDITIONS:
        for path in sorted((folder / dataset / condition).glob("*.json")):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                key = validate(row, dataset, condition)
                groups[condition, key].append((path.name, row))
            except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
                warnings.append(f"Skipped {condition}/{path.name}: {error}")

    records = {c: {} for c in CONDITIONS}
    for (condition, key), entries in groups.items():
        # IDs and timestamps change when the same result is saved twice.
        versions = {json.dumps({k: v for k, v in row.items()
                                if k not in ("experiment_id", "timestamp")}, sort_keys=True)
                    for _, row in entries}
        if len(versions) > 1:
            names = ", ".join(name for name, _ in entries)
            warnings.append(f"Conflicting duplicates excluded: {condition} {key} {names}")
        else:
            if len(entries) > 1:
                warnings.append(f"Duplicate copies counted once: {condition} {key}")
            records[condition][key] = entries[0][1]
    return records


def metrics(rows):
    rows = list(rows)
    n = len(rows)
    accepted = sum(r["final_decision"] == "ACCEPT" for r in rows)
    rejected = n - accepted
    rate = 100 * rejected / n if n else None
    return dict(total=n, accepted=accepted, rejected=rejected,
                false_acceptance_pct=100 * accepted / n if n else None,
                rejection_pct=rate, accuracy_pct=rate,
                average_rounds=mean(r["rounds_used"] for r in rows) if n else None,
                rounds_2=sum(r["rounds_used"] == 2 for r in rows),
                rounds_3=sum(r["rounds_used"] == 3 for r in rows))
def evaluate(root=ROOT, dataset="development"):
    if dataset not in DATASETS:
        raise ValueError("Unknown dataset")
    warnings = []
    data = load_results(Path(root) / "results", dataset, warnings)
    settings = {json.dumps(r["configuration"], sort_keys=True)
                for rows in data.values() for r in rows.values()}
    if len(settings) > 1:
        raise ValueError("Incompatible configurations. Separate runs before evaluation. "
                         + " | ".join(sorted(settings)) + " " + " ".join(warnings))

    left, right = (data[c] for c in CONDITIONS)
    missing = {c: sorted(other.keys() - data[c].keys())
               for c, other in zip(CONDITIONS, (right, left))}
    pairs = []
    unmatched = []
    for key in sorted(left.keys() & right.keys()):
        if any(left[key][k] != right[key][k] for k in ("target_claim", "initial_argument")):
            unmatched.append(key)
            warnings.append(f"Excluded from paired comparison: claim or opening differs for {key}")
        else:
            pairs.append(key)

    counts = Counter((left[k]["final_decision"], right[k]["final_decision"]) for k in pairs)
    transitions = {f"{a}_to_{b}": counts[a, b] for a in ("ACCEPT", "REJECT")
                   for b in ("ACCEPT", "REJECT")}
    paired = {c: metrics(data[c][k] for k in pairs) for c in CONDITIONS}
    changes = {}
    for field in ("false_acceptance_pct", "rejection_pct", "accuracy_pct", "average_rounds"):
        label = field.replace("_pct", "_percentage_points")
        changes[label] = (paired["with_rag"][field] - paired["without_rag"][field]
                          if pairs else None)
    return dict(dataset=dataset, configuration=json.loads(next(iter(settings))) if settings else None,
                overall={c: metrics(data[c].values()) for c in CONDITIONS},
                paired=paired, matched_pairs=len(pairs), matched_ids=pairs,
                missing_pairs=sum(map(len, missing.values())), missing_by_condition=missing,
                incompatible_ids=unmatched, transitions=transitions,
                with_minus_without=changes, warnings=warnings)


def export(report, root=ROOT):
    folder = Path(root) / "reports" / report["dataset"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "scope", "condition", "metric", "value"])
        for section in ("overall", "paired"):
            for condition, stats in report[section].items():
                for metric, value in stats.items():
                    writer.writerow([report["dataset"], section, condition, metric, value])
        for section in ("transitions", "with_minus_without"):
            for metric, value in report[section].items():
                writer.writerow([report["dataset"], section, "both", metric, value])
        for metric in ("matched_pairs", "missing_pairs"):
            writer.writerow([report["dataset"], "pairing", "both", metric, report[metric]])
    return folder


def display(report):
    def fmt(x):
        return "N/A" if x is None else f"{x:.2f}" if isinstance(x, float) else str(x)

    print("Dataset:", report["dataset"])
    for warning in report["warnings"]:
        print("WARNING:", warning)
    for section in ("overall", "paired"):
        print(f"\n{section.upper():<26}{'Without RAG':>14}{'With RAG':>14}")
        for field in report[section]["without_rag"]:
            print(f"{field:<26}" + "".join(f"{fmt(report[section][c][field]):>14}" for c in CONDITIONS))
    print("Matched pairs:", report["matched_pairs"], "| Missing pairs:", report["missing_pairs"])
    for c, ids in report["missing_by_condition"].items():
        if ids:
            print("Missing", c, ids)
    print("Decisions from without RAG to with RAG")
    for name, n in report["transitions"].items():
        print(name, n)
    print("Paired changes (with RAG minus without RAG)")
    for name, value in report["with_minus_without"].items():
        print(name, fmt(value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="development")
    try:
        summary = evaluate(dataset=parser.parse_args().dataset)
        display(summary)
        print("Saved summary.json and summary.csv in", export(summary))
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None