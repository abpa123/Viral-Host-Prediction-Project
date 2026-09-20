#!/usr/bin/env python3

import csv
import glob
import math
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HPC = Path(os.path.expanduser("~/Downloads/hpc_reservoir_model"))

IN_SCOPE = (
    ROOT
    / "data/metadata/validation/temporal_validation_extension_frozen.csv"
)

OUT_SCOPE = (
    ROOT
    / "data/metadata/validation/temporal_out_of_scope_extension_frozen.csv"
)

OUT = ROOT / "results/temporal_validation_extension"

FINE = [
    "Artiodactyl",
    "Carnivore",
    "Fish",
    "Galloanserae",
    "Insect",
    "Neoaves",
    "Plant",
    "Primate",
    "Pterobat",
    "Rodent",
    "Vespbat",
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


def quantile(values, p):
    x = sorted(values)
    h = (len(x) - 1) * p
    lo = math.floor(h)
    hi = math.ceil(h)

    if lo == hi:
        return x[lo]

    return x[lo] + (h - lo) * (x[hi] - x[lo])


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_bps(ids):
    with (HPC / "checkpoint_accuracy_by_run.csv").open(
        newline="",
        encoding="utf-8-sig",
    ) as f:
        accuracy = {
            int(row["run"]): float(row["accuracy"])
            for row in csv.DictReader(f)
        }

    cutoff = quantile(
        list(accuracy.values()),
        0.75,
    )

    retained = {
        run
        for run, value in accuracy.items()
        if value >= cutoff
    }

    probs = defaultdict(
        lambda: defaultdict(list)
    )

    for path in glob.glob(
        str(HPC / "Modern_ReservoirPred_*.csv")
    ):
        match = re.search(
            r"Modern_ReservoirPred_(\d+)\.csv$",
            path,
        )

        if not match:
            continue

        run = int(match.group(1))

        if run not in retained:
            continue

        with open(
            path,
            newline="",
            encoding="utf-8-sig",
        ) as f:
            for row in csv.DictReader(f):
                ictv_id = row["ictv_id"]

                if ictv_id not in ids:
                    continue

                for label in FINE:
                    probs[ictv_id][label].append(
                        float(row[label])
                    )

    result = {}

    for ictv_id in ids:
        if ictv_id not in probs:
            result[ictv_id] = None
            continue

        mean = {
            label:
                sum(values) / len(values)
            for label, values
            in probs[ictv_id].items()
        }

        fine_pred = max(
            mean,
            key=mean.get,
        )

        fine_bps = mean[fine_pred]

        broad_prob = defaultdict(float)

        for label, value in mean.items():
            broad_prob[BROAD[label]] += value

        broad_pred = max(
            broad_prob,
            key=broad_prob.get,
        )

        result[ictv_id] = {
            "fine_prediction": fine_pred,
            "fine_bps": fine_bps,
            "broad_prediction": broad_pred,
            "broad_bps": broad_prob[broad_pred],
            "n_retained_prediction_runs":
                len(probs[ictv_id][fine_pred]),
        }

    return result, cutoff, len(retained)


def adaptive(pred, threshold):
    if pred["fine_bps"] >= threshold:
        return (
            "fine",
            pred["fine_prediction"],
        )

    if pred["broad_bps"] >= threshold:
        return (
            "broad",
            pred["broad_prediction"],
        )

    return ("abstain", "")


def main():
    in_scope = read_rows(IN_SCOPE)
    out_scope = read_rows(OUT_SCOPE)

    ids = {
        row["ictv_id"]
        for row in in_scope + out_scope
    }

    predictions, cutoff, retained = (
        load_bps(ids)
    )

    in_results = []
    out_results = []

    for row in in_scope:
        pred = predictions[row["ictv_id"]]

        if pred is None:
            in_results.append({
                **row,
                "prediction_available": False,
            })
            continue

        result = {
            **row,
            "prediction_available": True,
            **pred,
            "fine_correct":
                pred["fine_prediction"]
                == row["mapped_babayan_class"],
        }

        true_broad = BROAD[
            row["mapped_babayan_class"]
        ]

        result["true_broad"] = true_broad
        result["broad_correct"] = (
            pred["broad_prediction"]
            == true_broad
        )

        for threshold in THRESHOLDS:
            resolution, output = adaptive(
                pred,
                threshold,
            )

            result[
                f"adaptive_{threshold:.2f}_resolution"
            ] = resolution

            result[
                f"adaptive_{threshold:.2f}_prediction"
            ] = output

            if resolution == "fine":
                correct = (
                    output
                    == row["mapped_babayan_class"]
                )
            elif resolution == "broad":
                correct = (
                    output == true_broad
                )
            else:
                correct = ""

            result[
                f"adaptive_{threshold:.2f}_correct"
            ] = correct

        in_results.append(result)

    for row in out_scope:
        pred = predictions[row["ictv_id"]]

        if pred is None:
            out_results.append({
                **row,
                "prediction_available": False,
            })
            continue

        result = {
            **row,
            "prediction_available": True,
            **pred,
        }

        for threshold in THRESHOLDS:
            resolution, output = adaptive(
                pred,
                threshold,
            )

            result[
                f"adaptive_{threshold:.2f}_resolution"
            ] = resolution

            result[
                f"adaptive_{threshold:.2f}_prediction"
            ] = output

            result[
                f"adaptive_{threshold:.2f}_abstained"
            ] = (
                resolution == "abstain"
            )

        out_results.append(result)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    def save(path, rows):
        keys = []

        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)

        with path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=keys,
            )
            writer.writeheader()
            writer.writerows(rows)

    save(
        OUT / "in_scope_results.csv",
        in_results,
    )

    save(
        OUT / "out_of_scope_results.csv",
        out_results,
    )

    print("Frozen temporal-extension evaluation")
    print(
        f"Top-quartile cutoff: {cutoff:.12f}"
    )
    print(
        f"Retained models: {retained}"
    )

    available = [
        r for r in in_results
        if r["prediction_available"]
    ]

    print(
        f"\nIn-scope predictions available: "
        f"{len(available)}/{len(in_results)}"
    )

    if available:
        fine_correct = sum(
            r["fine_correct"]
            for r in available
        )

        print(
            f"Fine prediction: "
            f"{fine_correct}/{len(available)} correct"
        )

        for threshold in THRESHOLDS:
            accepted = [
                r for r in available
                if r[
                    f"adaptive_{threshold:.2f}_resolution"
                ] != "abstain"
            ]

            correct = sum(
                r[
                    f"adaptive_{threshold:.2f}_correct"
                ] is True
                for r in accepted
            )

            print(
                f"BPS {threshold:.2f}: "
                f"{len(accepted)}/{len(available)} accepted; "
                f"{correct}/{len(accepted) if accepted else 0} correct"
            )

    print("\nOut-of-scope stress test:")

    for row in out_results:
        if not row["prediction_available"]:
            print(
                f"  {row['virus_name']}: "
                "no prediction available"
            )
            continue

        print(
            f"  {row['virus_name']}: "
            f"fine={row['fine_prediction']} "
            f"(BPS={row['fine_bps']:.3f}), "
            f"broad={row['broad_prediction']} "
            f"(BPS={row['broad_bps']:.3f})"
        )

        for threshold in THRESHOLDS:
            print(
                f"    {threshold:.2f}: "
                f"{row[f'adaptive_{threshold:.2f}_resolution']} "
                f"{row[f'adaptive_{threshold:.2f}_prediction']}"
            )

    print(
        "\nSaved: results/"
        "temporal_validation_extension/"
    )


if __name__ == "__main__":
    main()
