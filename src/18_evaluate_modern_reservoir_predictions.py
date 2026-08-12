#!/usr/bin/env python3
"""Evaluate Script 16 predictions against independent modern reservoir labels."""

import csv
import hashlib
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
VALIDATION = PROJECT / "data/metadata/validation/modern_reservoir_validation_set.csv"
MODEL_RUN = PROJECT / "data/metadata/runs/modern_reservoir_model_run.csv"
OUTDIR = PROJECT / "results/modern_reservoir_validation"
METRICS = OUTDIR / "external_validation_metrics.csv"
PER_CLASS = OUTDIR / "external_validation_per_class.csv"
CONFUSION = OUTDIR / "external_validation_confusion_matrix.csv"
BY_AGREEMENT = OUTDIR / "external_validation_by_agreement.csv"
RUN_METADATA = (
    PROJECT / "data/metadata/runs/modern_reservoir_external_validation_run.csv"
)

SCOPES = {
    "all_accepted_labels_descriptive": lambda row: True,
    "exact_species_holdout_primary": lambda row: row["eligible_exact_species_holdout"]
    == "true",
    "genus_holdout_sensitivity": lambda row: row["eligible_genus_holdout"] == "true",
    "family_holdout_sensitivity": lambda row: row["eligible_family_holdout"] == "true",
}
METRIC_FIELDS = """scope n correct accuracy accuracy_ci95_low accuracy_ci95_high balanced_accuracy
macro_precision_truth_classes macro_f1_truth_classes truth_classes predicted_classes mean_run_agreement
agreement_correctness_spearman interpretation_warning""".split()
CLASS_FIELDS = """scope reservoir_class support predicted_count true_positive precision recall f1
sufficient_support_for_interpretation""".split()
AGREEMENT_FIELDS = """scope stratum n correct accuracy accuracy_ci95_low accuracy_ci95_high mean_run_agreement""".split()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def average(values):
    return sum(values) / len(values) if values else ""


def wilson(successes, total, z=1.959963984540054):
    if not total:
        return "", ""
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    spread = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0, centre - spread), min(1, centre + spread)


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact p-value and sample odds ratio for a 2x2 table."""
    row_one, row_two, column_one = a + b, c + d, a + c
    total = row_one + row_two
    denominator = math.comb(total, column_one)
    probability = (
        lambda x: math.comb(row_one, x)
        * math.comb(row_two, column_one - x)
        / denominator
    )
    low, high = max(0, column_one - row_two), min(row_one, column_one)
    observed = probability(a)
    p_value = min(
        1.0,
        sum(
            probability(x)
            for x in range(low, high + 1)
            if probability(x) <= observed + 1e-15
        ),
    )
    odds_ratio = a * d / (b * c) if b and c else (math.inf if a and d else "")
    return odds_ratio, p_value


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def correlation(left, right):
    if len(left) < 3:
        return ""
    left, right = ranks(left), ranks(right)
    left_mean, right_mean = average(left), average(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right))
    denominator = math.sqrt(
        sum((x - left_mean) ** 2 for x in left)
        * sum((y - right_mean) ** 2 for y in right)
    )
    return numerator / denominator if denominator else ""


def class_statistics(scope, rows):
    truth = Counter(row["mapped_babayan_class"] for row in rows)
    predicted = Counter(row["consensus_reservoir"] for row in rows)
    true_positive = Counter(
        row["mapped_babayan_class"]
        for row in rows
        if row["mapped_babayan_class"] == row["consensus_reservoir"]
    )
    output = []
    for label in sorted(set(truth) | set(predicted)):
        precision = true_positive[label] / predicted[label] if predicted[label] else 0.0
        recall = true_positive[label] / truth[label] if truth[label] else ""
        f1 = (
            2 * precision * recall / (precision + recall)
            if recall != "" and precision + recall
            else 0.0
        )
        output.append(
            {
                "scope": scope,
                "reservoir_class": label,
                "support": truth[label],
                "predicted_count": predicted[label],
                "true_positive": true_positive[label],
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "sufficient_support_for_interpretation": str(truth[label] >= 5).lower(),
            }
        )
    return output


def scope_metrics(scope, rows):
    correct = sum(row["correct"] == "true" for row in rows)
    low, high = wilson(correct, len(rows))
    classes = class_statistics(scope, rows)
    truth_classes = [row for row in classes if row["support"]]
    balanced = average([row["recall"] for row in truth_classes])
    macro_precision = average([row["precision"] for row in truth_classes])
    macro_f1 = average([row["f1"] for row in truth_classes])
    agreements = [float(row["run_agreement"]) for row in rows]
    correctness = [1.0 if row["correct"] == "true" else 0.0 for row in rows]
    warning = ""
    if len(rows) < 20:
        warning = "Very small sensitivity subset; metrics are descriptive only"
    elif any(row["support"] < 5 for row in truth_classes):
        warning = "Some truth classes have fewer than five species"
    return {
        "scope": scope,
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else "",
        "accuracy_ci95_low": low,
        "accuracy_ci95_high": high,
        "balanced_accuracy": balanced,
        "macro_precision_truth_classes": macro_precision,
        "macro_f1_truth_classes": macro_f1,
        "truth_classes": len(truth_classes),
        "predicted_classes": len({row["consensus_reservoir"] for row in rows}),
        "mean_run_agreement": average(agreements),
        "agreement_correctness_spearman": correlation(agreements, correctness),
        "interpretation_warning": warning,
    }, classes


def agreement_strata(scope, rows):
    definitions = [
        ("agreement_lt_0.60", lambda value: value < 0.60),
        ("agreement_0.60_to_0.79", lambda value: 0.60 <= value < 0.80),
        ("agreement_0.80_to_0.99", lambda value: 0.80 <= value < 1),
        ("unanimous_25_of_25", lambda value: value == 1),
        ("agreement_lt_0.80", lambda value: value < 0.80),
        ("agreement_ge_0.80", lambda value: value >= 0.80),
        ("not_unanimous", lambda value: value < 1),
    ]
    output = []
    for label, condition in definitions:
        subset = [row for row in rows if condition(float(row["run_agreement"]))]
        correct = sum(row["correct"] == "true" for row in subset)
        low, high = wilson(correct, len(subset))
        output.append(
            {
                "scope": scope,
                "stratum": label,
                "n": len(subset),
                "correct": correct,
                "accuracy": correct / len(subset) if subset else "",
                "accuracy_ci95_low": low,
                "accuracy_ci95_high": high,
                "mean_run_agreement": average(
                    [float(row["run_agreement"]) for row in subset]
                ),
            }
        )
    return output


def confusion_rows(scope, rows):
    labels = sorted(
        {row["mapped_babayan_class"] for row in rows}
        | {row["consensus_reservoir"] for row in rows}
    )
    counts = Counter(
        (row["mapped_babayan_class"], row["consensus_reservoir"]) for row in rows
    )
    return [
        {
            "scope": scope,
            "true_reservoir": truth,
            "predicted_reservoir": prediction,
            "count": counts[truth, prediction],
        }
        for truth in labels
        for prediction in labels
    ]


def find(rows, scope, stratum):
    return next(
        row for row in rows if row["scope"] == scope and row["stratum"] == stratum
    )


def main():
    for path in (VALIDATION, MODEL_RUN):
        if not path.is_file():
            raise FileNotFoundError(path)
    validation = read_csv(VALIDATION)
    accepted = [row for row in validation if row["validation_status"] == "accepted"]
    if len(validation) != 1011 or len({row["ictv_id"] for row in validation}) != 1011:
        raise ValueError(
            "Validation decisions must contain 1,011 unique modern species"
        )
    if not accepted:
        raise ValueError("No independently supported validation labels")
    for row in accepted:
        if not row["mapped_babayan_class"] or not row["consensus_reservoir"]:
            raise ValueError(
                f"Accepted row lacks truth or prediction: {row['ictv_id']}"
            )
        row["correct"] = str(
            row["mapped_babayan_class"] == row["consensus_reservoir"]
        ).lower()

    metric_rows, class_rows, agreement_rows, confusion = [], [], [], []
    scope_records = {}
    for scope, condition in SCOPES.items():
        rows = [row for row in accepted if condition(row)]
        scope_records[scope] = rows
        metrics, classes = scope_metrics(scope, rows)
        metric_rows.append(metrics)
        class_rows.extend(classes)
        agreement_rows.extend(agreement_strata(scope, rows))
        confusion.extend(confusion_rows(scope, rows))

    primary = scope_records["exact_species_holdout_primary"]
    if not primary:
        raise ValueError("Primary exact-species holdout is empty")
    model_run = read_csv(MODEL_RUN)
    if len(model_run) != 1 or model_run[0].get("status") != "completed_and_validated":
        raise ValueError("Script 16 metadata is missing or not validated")
    internal_accuracy = float(model_run[0]["mean_original_test_accuracy"])
    model_agreement = float(model_run[0]["mean_modern_run_agreement"])
    primary_metric = next(
        row for row in metric_rows if row["scope"] == "exact_species_holdout_primary"
    )
    high = find(agreement_rows, "exact_species_holdout_primary", "agreement_ge_0.80")
    unanimous = find(
        agreement_rows, "exact_species_holdout_primary", "unanimous_25_of_25"
    )
    low = find(agreement_rows, "exact_species_holdout_primary", "agreement_lt_0.80")
    nonunanimous = find(
        agreement_rows, "exact_species_holdout_primary", "not_unanimous"
    )
    high_odds, high_p = fisher_exact(
        high["correct"],
        high["n"] - high["correct"],
        low["correct"],
        low["n"] - low["correct"],
    )
    unanimous_odds, unanimous_p = fisher_exact(
        unanimous["correct"],
        unanimous["n"] - unanimous["correct"],
        nonunanimous["correct"],
        nonunanimous["n"] - nonunanimous["correct"],
    )

    write_csv(METRICS, METRIC_FIELDS, metric_rows)
    write_csv(PER_CLASS, CLASS_FIELDS, class_rows)
    write_csv(
        CONFUSION,
        ["scope", "true_reservoir", "predicted_reservoir", "count"],
        confusion,
    )
    write_csv(BY_AGREEMENT, AGREEMENT_FIELDS, agreement_rows)

    now = datetime.now(timezone.utc).isoformat()
    metadata = {
        "status": "completed_and_validated",
        "run_utc": now,
        "validation_input_sha256": sha256(VALIDATION),
        "script16_run_metadata_sha256": sha256(MODEL_RUN),
        "accepted_labels": len(accepted),
        "primary_exact_species_holdout_n": len(primary),
        "primary_external_accuracy": primary_metric["accuracy"],
        "primary_external_accuracy_ci95_low": primary_metric["accuracy_ci95_low"],
        "primary_external_accuracy_ci95_high": primary_metric["accuracy_ci95_high"],
        "primary_external_balanced_accuracy": primary_metric["balanced_accuracy"],
        "primary_agreement_correctness_spearman": primary_metric[
            "agreement_correctness_spearman"
        ],
        "primary_agreement_ge_0_80_n": high["n"],
        "primary_agreement_ge_0_80_accuracy": high["accuracy"],
        "primary_agreement_ge_0_80_odds_ratio": high_odds,
        "primary_agreement_ge_0_80_fisher_exact_p": high_p,
        "primary_unanimous_n": unanimous["n"],
        "primary_unanimous_accuracy": unanimous["accuracy"],
        "primary_unanimous_odds_ratio": unanimous_odds,
        "primary_unanimous_fisher_exact_p": unanimous_p,
        "genus_holdout_n": len(scope_records["genus_holdout_sensitivity"]),
        "family_holdout_n": len(scope_records["family_holdout_sensitivity"]),
        "internal_original_heldout_accuracy": internal_accuracy,
        "modern_prediction_mean_run_agreement": model_agreement,
    }
    write_csv(RUN_METADATA, list(metadata), [metadata])

    print(
        f"Primary external test: {len(primary)} species, accuracy={primary_metric['accuracy']:.3f}, balanced_accuracy={primary_metric['balanced_accuracy']:.3f}"
    )
    print(
        f">=80% agreement: {high['n']} species, accuracy={high['accuracy']:.3f}"
        if high["n"]
        else ">=80% agreement: no species"
    )
    print(
        f"Unanimous 25/25: {unanimous['n']} species, accuracy={unanimous['accuracy']:.3f}"
        if unanimous["n"]
        else "Unanimous 25/25: no species"
    )
    print(
        f"Genus holdout: {len(scope_records['genus_holdout_sensitivity'])}; family holdout: {len(scope_records['family_holdout_sensitivity'])}"
    )
    for path in (METRICS, PER_CLASS, CONFUSION, BY_AGREEMENT, RUN_METADATA):
        print(f"Created {path.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
