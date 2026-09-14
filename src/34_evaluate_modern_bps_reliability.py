#!/usr/bin/env python3

import csv
import glob
import math
import os
import re
from collections import defaultdict
from pathlib import Path


HPC = Path(os.path.expanduser("~/Downloads/hpc_reservoir_model"))
VALIDATION = Path(
    "data/metadata/validation/modern_reservoir_validation_set.csv"
)
OUT = Path("results/modern_bps_reliability")

CLASSES = [
    "Artiodactyl", "Carnivore", "Fish", "Galloanserae", "Insect",
    "Neoaves", "Plant", "Primate", "Pterobat", "Rodent", "Vespbat",
]

BPS_THRESHOLD = 0.80


def quantile(values, p):
    """R default type-7 quantile."""
    x = sorted(values)
    h = (len(x) - 1) * p
    lo, hi = math.floor(h), math.ceil(h)

    if lo == hi:
        return x[lo]

    return x[lo] + (h - lo) * (x[hi] - x[lo])


def wilson(k, n):
    if n == 0:
        return "", ""

    z = 1.95996398454
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(
        p * (1 - p) / n + z * z / (4 * n * n)
    ) / d

    return center - half, center + half


def fisher_exact(a, b, c, d):
    """Two-sided Fisher exact test for a 2x2 table."""
    n = a + b + c + d
    r1, r2 = a + b, c + d
    c1 = a + c

    def prob(x):
        return (
            math.comb(r1, x)
            * math.comb(r2, c1 - x)
            / math.comb(n, c1)
        )

    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    observed = prob(a)

    return min(
        1.0,
        sum(
            prob(x)
            for x in range(lo, hi + 1)
            if prob(x) <= observed + 1e-15
        ),
    )


def summarize(name, rows):
    high = [r for r in rows if r["bps"] >= BPS_THRESHOLD]
    low = [r for r in rows if r["bps"] < BPS_THRESHOLD]

    hc = sum(r["correct"] for r in high)
    lc = sum(r["correct"] for r in low)

    high_ci = wilson(hc, len(high))
    low_ci = wilson(lc, len(low))

    # Correct/incorrect by high/low BPS.
    a, b = hc, len(high) - hc
    c, d = lc, len(low) - lc

    odds_ratio = (
        a * d / (b * c)
        if b and c else float("inf")
    )

    return {
        "cohort": name,
        "n": len(rows),
        "high_bps_n": len(high),
        "high_bps_correct": hc,
        "high_bps_accuracy": hc / len(high),
        "high_bps_ci95_low": high_ci[0],
        "high_bps_ci95_high": high_ci[1],
        "low_bps_n": len(low),
        "low_bps_correct": lc,
        "low_bps_accuracy": lc / len(low),
        "low_bps_ci95_low": low_ci[0],
        "low_bps_ci95_high": low_ci[1],
        "odds_ratio": odds_ratio,
        "fisher_p": fisher_exact(a, b, c, d),
    }


# Validation truth.
validation = {}
with VALIDATION.open(newline="", encoding="utf-8-sig") as f:
    for row in csv.DictReader(f):
        validation[row["ictv_id"]] = row


# Babayan top-quartile model selection.
with (HPC / "checkpoint_accuracy_by_run.csv").open(
    newline="", encoding="utf-8-sig"
) as f:
    run_accuracy = {
        int(row["run"]): float(row["accuracy"])
        for row in csv.DictReader(f)
    }

cutoff = quantile(list(run_accuracy.values()), 0.75)
retained = {
    run for run, accuracy in run_accuracy.items()
    if accuracy >= cutoff
}


# Average modern per-class probabilities across retained models.
probabilities = defaultdict(lambda: defaultdict(list))
metadata = {}

for path in glob.glob(str(HPC / "Modern_ReservoirPred_*.csv")):
    match = re.search(r"Modern_ReservoirPred_(\d+)\.csv$", path)

    if not match or int(match.group(1)) not in retained:
        continue

    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ictv_id = row["ictv_id"]
            metadata[ictv_id] = row

            for reservoir in CLASSES:
                probabilities[ictv_id][reservoir].append(
                    float(row[reservoir])
                )


rows = []

for ictv_id, probs in probabilities.items():
    if ictv_id not in validation:
        continue

    truth = validation[ictv_id]
    mapped = truth["mapped_babayan_class"]

    if truth["validation_status"] != "accepted" or mapped not in CLASSES:
        continue

    mean_prob = {
        reservoir: sum(values) / len(values)
        for reservoir, values in probs.items()
    }

    prediction = max(mean_prob, key=mean_prob.get)
    bps = mean_prob[prediction]

    rows.append({
        "ictv_id": ictv_id,
        "ictv_species": truth["ictv_species"],
        "family": truth["family"],
        "genus": truth["genus"],
        "virus_name": truth["virus_name"],
        "documented_reservoir": mapped,
        "predicted_reservoir": prediction,
        "bps": bps,
        "correct": prediction == mapped,
        "eligible_exact_species_holdout":
            truth["eligible_exact_species_holdout"].lower() == "true",
    })


all_accepted = rows
strict = [
    row for row in rows
    if row["eligible_exact_species_holdout"]
]

summaries = [
    summarize("all_accepted_modern", all_accepted),
    summarize("strict_exact_species_holdout", strict),
]


OUT.mkdir(parents=True, exist_ok=True)

with (OUT / "modern_bps_per_virus.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

with (OUT / "modern_bps_summary.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
    writer.writeheader()
    writer.writerows(summaries)


print("Modern BPS reliability analysis")
print(f"Completed models: {len(run_accuracy)}")
print(f"75th-percentile accuracy cutoff: {cutoff:.12f}")
print(f"Models retained: {len(retained)}")

for result in summaries:
    print(f"\n{result['cohort']}: n={result['n']}")

    print(
        f"  BPS >= 0.80: "
        f"{result['high_bps_correct']}/{result['high_bps_n']} = "
        f"{100 * result['high_bps_accuracy']:.1f}%"
    )

    print(
        f"  BPS < 0.80: "
        f"{result['low_bps_correct']}/{result['low_bps_n']} = "
        f"{100 * result['low_bps_accuracy']:.1f}%"
    )

    print(f"  Odds ratio: {result['odds_ratio']:.2f}")
    print(f"  Fisher exact p: {result['fisher_p']:.6g}")

print(f"\nSaved results to {OUT}/")