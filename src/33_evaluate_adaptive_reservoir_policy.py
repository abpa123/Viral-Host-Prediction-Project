#!/usr/bin/env python3

import csv
import glob
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path


HPC_DIR = Path(os.path.expanduser("~/Downloads/hpc_reservoir_model"))
DATA = Path("data/original/BabayanEtAl_VirusData.csv")
OUT = Path("results/adaptive_reservoir_policy")

FINE = [
    "Artiodactyl", "Carnivore", "Fish", "Galloanserae", "Insect",
    "Neoaves", "Plant", "Primate", "Pterobat", "Rodent", "Vespbat",
]

BROAD = {
    "Artiodactyl": "Mammal",
    "Carnivore": "Mammal",
    "Primate": "Mammal",
    "Pterobat": "Mammal",
    "Rodent": "Mammal",
    "Vespbat": "Mammal",
    "Galloanserae": "Bird",
    "Neoaves": "Bird",
    "Fish": "Fish",
    "Insect": "Insect",
    "Plant": "Plant",
}

THRESHOLDS = (0.80, 0.90)
N_BOOT = 5000
SEED = 20260913


def quantile(values, p):
    """R type-7 quantile, matching R's default quantile()."""
    x = sorted(values)
    h = (len(x) - 1) * p
    lo, hi = math.floor(h), math.ceil(h)

    if lo == hi:
        return x[lo]

    return x[lo] + (h - lo) * (x[hi] - x[lo])


def balanced_accuracy(rows, pred_key, truth_key):
    by_class = defaultdict(list)

    for row in rows:
        by_class[row[truth_key]].append(
            row[pred_key] == row[truth_key]
        )

    if not by_class:
        return float("nan")

    return sum(
        sum(values) / len(values)
        for values in by_class.values()
    ) / len(by_class)


def mcnemar_exact(model_better, baseline_better):
    """Two-sided exact McNemar test."""
    n = model_better + baseline_better

    if n == 0:
        return 1.0

    k = min(model_better, baseline_better)

    p = 2 * sum(
        math.comb(n, i) / (2 ** n)
        for i in range(k + 1)
    )

    return min(1.0, p)


def load_truth():
    truth = {}

    with DATA.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            fine = row["Reservoir"]

            if fine in BROAD:
                truth[row["Virus name"]] = {
                    "fine_truth": fine,
                    "broad_truth": BROAD[fine],
                    "viral_group": row["Viral group"],
                }

    return truth


def load_predictions(truth):
    with (HPC_DIR / "checkpoint_accuracy_by_run.csv").open(
        newline="", encoding="utf-8-sig"
    ) as f:
        accuracy = {
            int(row["run"]): float(row["accuracy"])
            for row in csv.DictReader(f)
        }

    held_out = defaultdict(list)

    for path in glob.glob(str(HPC_DIR / "TestPred_*_.csv")):
        match = re.search(r"TestPred_(\d+)_\.csv$", path)

        if not match:
            continue

        run = int(match.group(1))

        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = row[""]

                if name not in truth:
                    continue

                held_out[name].append({
                    "accuracy": accuracy[run],
                    "prob": {c: float(row[c]) for c in FINE},
                })

    return held_out


def aggregate_predictions(truth, held_out):
    rows = []

    for name, meta in truth.items():
        runs = held_out[name]

        if not runs:
            continue

        cutoff = quantile(
            [run["accuracy"] for run in runs],
            0.75,
        )

        kept = [
            run for run in runs
            if run["accuracy"] >= cutoff
        ]

        fine_prob = {
            c: sum(run["prob"][c] for run in kept) / len(kept)
            for c in FINE
        }

        fine_pred = max(fine_prob, key=fine_prob.get)
        fine_bps = fine_prob[fine_pred]

        broad_prob = defaultdict(float)

        for c, p in fine_prob.items():
            broad_prob[BROAD[c]] += p

        broad_pred = max(broad_prob, key=broad_prob.get)
        broad_bps = broad_prob[broad_pred]

        rows.append({
            "virus_name": name,
            **meta,
            "held_out_runs": len(runs),
            "bagged_runs": len(kept),
            "fine_prediction": fine_pred,
            "fine_bps": fine_bps,
            "fine_correct": fine_pred == meta["fine_truth"],
            "broad_prediction": broad_pred,
            "broad_bps": broad_bps,
            "broad_correct": broad_pred == meta["broad_truth"],
        })

    return rows


def evaluate(rows, threshold):
    fine = [
        row for row in rows
        if row["fine_bps"] >= threshold
    ]

    fallback = [
        row for row in rows
        if row["fine_bps"] < threshold
        and row["broad_bps"] >= threshold
    ]

    fine_correct = sum(row["fine_correct"] for row in fine)
    broad_correct = sum(row["broad_correct"] for row in fallback)

    adaptive_n = len(fine) + len(fallback)
    adaptive_correct = fine_correct + broad_correct

    mammal_correct = sum(
        row["broad_truth"] == "Mammal"
        for row in fallback
    )

    model_better = sum(
        row["broad_correct"]
        and row["broad_truth"] != "Mammal"
        for row in fallback
    )

    mammal_better = sum(
        not row["broad_correct"]
        and row["broad_truth"] == "Mammal"
        for row in fallback
    )

    return {
        "threshold": threshold,
        "total": len(rows),

        "fine_n": len(fine),
        "fine_correct": fine_correct,
        "fine_accuracy": fine_correct / len(fine),

        "fallback_n": len(fallback),
        "fallback_correct": broad_correct,
        "fallback_accuracy": broad_correct / len(fallback),

        "adaptive_n": adaptive_n,
        "adaptive_correct": adaptive_correct,
        "adaptive_accuracy": adaptive_correct / adaptive_n,

        "fine_coverage": len(fine) / len(rows),
        "adaptive_coverage": adaptive_n / len(rows),
        "coverage_gain": len(fallback) / len(rows),

        "always_mammal_accuracy": mammal_correct / len(fallback),

        "fallback_balanced_accuracy": balanced_accuracy(
            fallback, "broad_prediction", "broad_truth"
        ),

        "mammal_balanced_accuracy": balanced_accuracy(
            [
                {**row, "mammal_prediction": "Mammal"}
                for row in fallback
            ],
            "mammal_prediction",
            "broad_truth",
        ),

        "mcnemar_p": mcnemar_exact(
            model_better,
            mammal_better,
        ),
    }


def bootstrap(rows, threshold):
    rng = random.Random(SEED + int(threshold * 100))
    groups = defaultdict(list)

    for row in rows:
        groups[row["viral_group"]].append(row)

    # Fix the broad classes to those present in the original fallback set.
    original_fallback = [
        row for row in rows
        if row["fine_bps"] < threshold
        and row["broad_bps"] >= threshold
    ]
    broad_classes = sorted({
        row["broad_truth"]
        for row in original_fallback
    })

    names = list(groups)
    coverage_gain = []
    accuracy_change = []
    ba_gain = []

    for _ in range(N_BOOT):
        sample = []

        for name in rng.choices(names, k=len(names)):
            sample.extend(groups[name])

        result = evaluate(sample, threshold)

        coverage_gain.append(result["coverage_gain"])
        accuracy_change.append(
            result["adaptive_accuracy"]
            - result["fine_accuracy"]
        )

        fallback = [
            row for row in sample
            if row["fine_bps"] < threshold
            and row["broad_bps"] >= threshold
        ]

        # Keep the balanced-accuracy estimand identical across replicates.
        if all(
            any(row["broad_truth"] == c for row in fallback)
            for c in broad_classes
        ):
            recalls = []

            for c in broad_classes:
                group = [
                    row for row in fallback
                    if row["broad_truth"] == c
                ]
                recalls.append(
                    sum(
                        row["broad_prediction"] == c
                        for row in group
                    ) / len(group)
                )

            model_ba = sum(recalls) / len(recalls)
            mammal_ba = (
                1 / len(broad_classes)
                if "Mammal" in broad_classes
                else 0
            )

            ba_gain.append(model_ba - mammal_ba)

    return {
        "coverage_ci_low": quantile(coverage_gain, 0.025),
        "coverage_ci_high": quantile(coverage_gain, 0.975),
        "accuracy_change_ci_low": quantile(
            accuracy_change, 0.025
        ),
        "accuracy_change_ci_high": quantile(
            accuracy_change, 0.975
        ),
        "fallback_ba_gain_ci_low": quantile(
            ba_gain, 0.025
        ),
        "fallback_ba_gain_ci_high": quantile(
            ba_gain, 0.975
        ),
        "fallback_ba_bootstrap_n": len(ba_gain),
    }


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0]),
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    truth = load_truth()
    held_out = load_predictions(truth)
    rows = aggregate_predictions(truth, held_out)

    if len(rows) != 437:
        raise RuntimeError(
            f"Expected 437 viruses, found {len(rows)}."
        )

    summaries = []

    print("Adaptive reservoir-policy analysis")
    print(f"In-scope viruses: {len(rows)}")

    for threshold in THRESHOLDS:
        result = evaluate(rows, threshold)
        result.update(bootstrap(rows, threshold))
        summaries.append(result)

        print(f"\nBPS floor {threshold:.2f}")

        print(
            f"Fine only: {result['fine_n']}/437 accepted, "
            f"{100 * result['fine_accuracy']:.1f}% accuracy"
        )

        print(
            f"Adaptive: {result['adaptive_n']}/437 accepted, "
            f"{100 * result['adaptive_accuracy']:.1f}% accuracy"
        )

        print(
            f"Coverage gain: "
            f"{100 * result['coverage_gain']:+.1f} pp "
            f"(cluster 95% CI "
            f"{100 * result['coverage_ci_low']:+.1f} to "
            f"{100 * result['coverage_ci_high']:+.1f})"
        )

        print(
            f"Accuracy change: "
            f"{100 * (result['adaptive_accuracy'] - result['fine_accuracy']):+.1f} pp "
            f"(cluster 95% CI "
            f"{100 * result['accuracy_change_ci_low']:+.1f} to "
            f"{100 * result['accuracy_change_ci_high']:+.1f})"
        )

        print(
            f"Broad fallback: "
            f"{result['fallback_correct']}/{result['fallback_n']} "
            f"= {100 * result['fallback_accuracy']:.1f}%"
        )

        print(
            f"Always-Mammal baseline: "
            f"{100 * result['always_mammal_accuracy']:.1f}%"
        )

        print(
            f"Balanced accuracy: "
            f"{100 * result['fallback_balanced_accuracy']:.1f}% "
            f"vs {100 * result['mammal_balanced_accuracy']:.1f}%"
        )

        print(
            f"Balanced-accuracy gain cluster 95% CI: "
            f"{100 * result['fallback_ba_gain_ci_low']:+.1f} to "
            f"{100 * result['fallback_ba_gain_ci_high']:+.1f} pp "
            f"({result['fallback_ba_bootstrap_n']}/{N_BOOT} valid)"
        )

        print(
            f"Paired McNemar p: {result['mcnemar_p']:.4g}"
        )

    save_csv(
        OUT / "adaptive_policy_per_virus.csv",
        rows,
    )

    save_csv(
        OUT / "adaptive_policy_summary.csv",
        summaries,
    )

    print(f"\nSaved results to {OUT}/")


if __name__ == "__main__":
    main()