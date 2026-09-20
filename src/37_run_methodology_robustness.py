#!/usr/bin/env python3

import contextlib
import importlib.util
import io
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]

BENCHMARK = ROOT / "data/metadata/modeling/reservoir_benchmark_folds.csv"
FASTA = ROOT / "sequences/original/BabayanEtAl_sequences.fasta"

MODERN_VALIDATION = (
    ROOT / "data/metadata/validation/modern_reservoir_validation_set.csv"
)

MODERN_BPS = (
    ROOT / "results/modern_bps_reliability/modern_bps_per_virus.csv"
)

ADAPTIVE = (
    ROOT / "results/adaptive_reservoir_policy/adaptive_policy_per_virus.csv"
)

BASELINE_SCRIPT = ROOT / "src/24_tune_reservoir_baselines.py"

OUT = ROOT / "results/methodology_robustness"

SEED = 20260920
N_BOOT = 5000
THRESHOLDS = (0.80, 0.90)


def as_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() == "true"


def read_fasta(path):
    sequences = {}
    current = None
    parts = []

    with path.open() as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current is not None:
                    sequences[current] = "".join(parts)

                current = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)

    if current is not None:
        sequences[current] = "".join(parts)

    return sequences


def build_dinucleotide_features(benchmark):
    kmers = [
        "".join(chars)
        for chars in product("ACGT", repeat=2)
    ]

    index = {
        kmer: i
        for i, kmer in enumerate(kmers)
    }

    sequences = read_fasta(FASTA)
    rows = []

    for accession in benchmark["genbank_accession"].astype(str):
        sequence = (
            sequences[accession]
            .upper()
            .replace("U", "T")
        )

        counts = np.zeros(16, dtype=float)
        valid = 0

        for start in range(len(sequence) - 1):
            kmer = sequence[start:start + 2]
            column = index.get(kmer)

            if column is not None:
                counts[column] += 1
                valid += 1

        if valid == 0:
            raise ValueError(
                f"No valid dinucleotides for {accession}"
            )

        rows.append(counts / valid)

    return np.asarray(rows, dtype=float)


def add_matched_random_folds(benchmark):
    benchmark = benchmark.copy()
    benchmark["matched_random_fold"] = np.nan

    eligible = (
        benchmark["taxonomy_holdout_eligible"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    indices = np.flatnonzero(
        eligible.to_numpy()
    )

    y = (
        benchmark.loc[eligible, "reservoir"]
        .astype(str)
        .to_numpy()
    )

    splitter = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=20260828,
    )

    dummy = np.zeros((len(y), 1))

    for fold, (_, test_local) in enumerate(
        splitter.split(dummy, y),
        start=1,
    ):
        benchmark.loc[
            indices[test_local],
            "matched_random_fold",
        ] = fold

    return benchmark


def run_dinucleotide_baseline():
    spec = importlib.util.spec_from_file_location(
        "baseline",
        BASELINE_SCRIPT,
    )

    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)

    benchmark = pd.read_csv(BENCHMARK)
    benchmark = add_matched_random_folds(benchmark)

    X = build_dinucleotide_features(benchmark)

    evaluations = [
        (
            "matched_random_370",
            "matched_random_fold",
            None,
        ),
        (
            "genus_holdout_370",
            "genus_fold",
            "virus_genus",
        ),
        (
            "family_holdout_370",
            "family_fold",
            "virus_family",
        ),
    ]

    rows = []

    for evaluation, fold_column, group_column in evaluations:
        # Suppress fold-by-fold progress from the imported baseline code.
        with contextlib.redirect_stdout(io.StringIO()):
            summary, _, _, _ = baseline.evaluate_representation(
                benchmark=benchmark,
                X=X,
                representation="2mer_16",
                evaluation=evaluation,
                fold_column=fold_column,
                group_column=group_column,
            )

        rows.append(summary)

    return pd.DataFrame(rows)


def novelty_category(row):
    species_overlap = (
        as_bool(row["training_species_overlap_any"])
        or as_bool(row["training_exact_species_overlap"])
    )

    genus_overlap = as_bool(
        row["training_genus_overlap"]
    )

    family_overlap = as_bool(
        row["training_family_overlap"]
    )

    if species_overlap:
        return "species_overlap"

    if genus_overlap:
        return "new_species_same_genus"

    if family_overlap:
        return "unseen_genus_same_family"

    return "unseen_family"


def cluster_bootstrap_bps_difference(data, threshold):
    data = data.copy()

    data["cluster"] = data["genus"].fillna("")

    missing = data["cluster"].eq("")

    data.loc[missing, "cluster"] = (
        "missing_genus__"
        + data.loc[missing, "ictv_id"].astype(str)
    )

    clusters = data["cluster"].unique().tolist()

    rng = np.random.default_rng(
        SEED + int(threshold * 100)
    )

    differences = []

    for _ in range(N_BOOT):
        selected = rng.choice(
            clusters,
            size=len(clusters),
            replace=True,
        )

        pieces = [
            data[data["cluster"] == cluster]
            for cluster in selected
        ]

        sample = pd.concat(
            pieces,
            ignore_index=True,
        )

        high = sample[
            sample["bps"] >= threshold
        ]

        low = sample[
            sample["bps"] < threshold
        ]

        if high.empty or low.empty:
            continue

        differences.append(
            high["correct"].mean()
            - low["correct"].mean()
        )

    if not differences:
        return np.nan, np.nan, 0

    return (
        float(np.quantile(differences, 0.025)),
        float(np.quantile(differences, 0.975)),
        len(differences),
    )


def run_bps_robustness():
    bps = pd.read_csv(MODERN_BPS)
    validation = pd.read_csv(MODERN_VALIDATION)

    bps["correct"] = bps["correct"].map(as_bool)

    overlap_columns = [
        "ictv_id",
        "training_exact_species_overlap",
        "training_species_overlap_any",
        "training_genus_overlap",
        "training_family_overlap",
    ]

    data = bps.merge(
        validation[overlap_columns],
        on="ictv_id",
        how="left",
        validate="one_to_one",
    )

    if data[overlap_columns[1:]].isna().any().any():
        raise ValueError(
            "Missing overlap metadata in modern BPS cohort"
        )

    data["novelty"] = data.apply(
        novelty_category,
        axis=1,
    )

    # BPS as a continuous discriminator of correct vs incorrect predictions.
    if data["correct"].nunique() < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(
            data["correct"].astype(int),
            data["bps"],
        )

    operating_rows = []

    for threshold in THRESHOLDS:
        accepted = data[
            data["bps"] >= threshold
        ]

        rejected = data[
            data["bps"] < threshold
        ]

        ci_low, ci_high, boot_n = (
            cluster_bootstrap_bps_difference(
                data,
                threshold,
            )
        )

        operating_rows.append(
            {
                "threshold": threshold,
                "total_n": len(data),
                "accepted_n": len(accepted),
                "coverage":
                    len(accepted) / len(data),
                "accepted_accuracy":
                    accepted["correct"].mean(),
                "rejected_n": len(rejected),
                "rejected_accuracy":
                    rejected["correct"].mean(),
                "accuracy_difference":
                    accepted["correct"].mean()
                    - rejected["correct"].mean(),
                "genus_cluster_ci95_low":
                    ci_low,
                "genus_cluster_ci95_high":
                    ci_high,
                "bootstrap_valid_n":
                    boot_n,
                "bps_correctness_auroc":
                    auc,
            }
        )

    operating = pd.DataFrame(
        operating_rows
    )

    # Full selective-prediction curve.
    curve_rows = []

    thresholds = sorted(
        data["bps"].unique(),
        reverse=True,
    )

    thresholds.append(0.0)

    for threshold in thresholds:
        accepted = data[
            data["bps"] >= threshold
        ]

        if accepted.empty:
            continue

        accuracy = accepted[
            "correct"
        ].mean()

        curve_rows.append(
            {
                "threshold": threshold,
                "accepted_n": len(accepted),
                "coverage":
                    len(accepted) / len(data),
                "accuracy": accuracy,
                "risk": 1.0 - accuracy,
            }
        )

    curve = pd.DataFrame(
        curve_rows
    ).drop_duplicates(
        subset=["accepted_n"]
    )

    novelty_rows = []

    novelty_order = [
        "species_overlap",
        "new_species_same_genus",
        "unseen_genus_same_family",
        "unseen_family",
    ]

    for novelty in novelty_order:
        subset = data[
            data["novelty"] == novelty
        ]

        if subset.empty:
            continue

        row = {
            "novelty": novelty,
            "n": len(subset),
            "overall_accuracy":
                subset["correct"].mean(),
            "mean_bps":
                subset["bps"].mean(),
        }

        for threshold in THRESHOLDS:
            accepted = subset[
                subset["bps"] >= threshold
            ]

            row[
                f"bps_{threshold:.2f}_n"
            ] = len(accepted)

            row[
                f"bps_{threshold:.2f}_coverage"
            ] = len(accepted) / len(subset)

            row[
                f"bps_{threshold:.2f}_accuracy"
            ] = (
                accepted["correct"].mean()
                if len(accepted)
                else np.nan
            )

        novelty_rows.append(row)

    novelty = pd.DataFrame(
        novelty_rows
    )

    return (
        data,
        operating,
        curve,
        novelty,
        float(auc),
    )


def class_balanced_accuracy(
    truth,
    prediction,
):
    if len(truth) == 0:
        return np.nan

    return balanced_accuracy_score(
        truth,
        prediction,
    )


def run_adaptive_comparison():
    data = pd.read_csv(ADAPTIVE)

    for column in (
        "fine_correct",
        "broad_correct",
    ):
        data[column] = data[column].map(
            as_bool
        )

    rows = []

    always_broad_accuracy = (
        data["broad_correct"].mean()
    )

    always_broad_ba = (
        class_balanced_accuracy(
            data["broad_truth"],
            data["broad_prediction"],
        )
    )

    for threshold in THRESHOLDS:
        fine = data[
            data["fine_bps"] >= threshold
        ]

        broad_selective = data[
            data["broad_bps"] >= threshold
        ]

        fallback = data[
            (data["fine_bps"] < threshold)
            & (data["broad_bps"] >= threshold)
        ]

        adaptive_n = (
            len(fine)
            + len(fallback)
        )

        adaptive_correct = (
            fine["fine_correct"].sum()
            + fallback["broad_correct"].sum()
        )

        rows.append(
            {
                "threshold": threshold,
                "total_n": len(data),

                "fine_only_n":
                    len(fine),
                "fine_only_coverage":
                    len(fine) / len(data),
                "fine_only_accuracy":
                    fine["fine_correct"].mean(),
                "fine_only_balanced_accuracy":
                    class_balanced_accuracy(
                        fine["fine_truth"],
                        fine["fine_prediction"],
                    ),

                "broad_selective_n":
                    len(broad_selective),
                "broad_selective_coverage":
                    len(broad_selective) / len(data),
                "broad_selective_accuracy":
                    broad_selective[
                        "broad_correct"
                    ].mean(),
                "broad_selective_balanced_accuracy":
                    class_balanced_accuracy(
                        broad_selective[
                            "broad_truth"
                        ],
                        broad_selective[
                            "broad_prediction"
                        ],
                    ),

                "always_broad_coverage":
                    1.0,
                "always_broad_accuracy":
                    always_broad_accuracy,
                "always_broad_balanced_accuracy":
                    always_broad_ba,

                "adaptive_n":
                    adaptive_n,
                "adaptive_coverage":
                    adaptive_n / len(data),
                "adaptive_accuracy":
                    adaptive_correct / adaptive_n,

                "adaptive_fine_n":
                    len(fine),
                "adaptive_broad_n":
                    len(fallback),
                "adaptive_fine_fraction":
                    len(fine) / adaptive_n,
                "adaptive_broad_fraction":
                    len(fallback) / adaptive_n,
                "adaptive_abstain_n":
                    len(data) - adaptive_n,
            }
        )

    return pd.DataFrame(rows)


def main():
    required = [
        BENCHMARK,
        FASTA,
        MODERN_VALIDATION,
        MODERN_BPS,
        ADAPTIVE,
        BASELINE_SCRIPT,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    dinucleotide = (
        run_dinucleotide_baseline()
    )

    (
        bps_per_virus,
        bps_operating,
        bps_curve,
        bps_novelty,
        bps_auc,
    ) = run_bps_robustness()

    adaptive = (
        run_adaptive_comparison()
    )

    dinucleotide.to_csv(
        OUT / "dinucleotide_baseline.csv",
        index=False,
    )

    bps_per_virus.to_csv(
        OUT / "modern_bps_with_novelty.csv",
        index=False,
    )

    bps_operating.to_csv(
        OUT / "modern_bps_operating_points.csv",
        index=False,
    )

    bps_curve.to_csv(
        OUT / "modern_bps_risk_coverage.csv",
        index=False,
    )

    bps_novelty.to_csv(
        OUT / "modern_bps_novelty_summary.csv",
        index=False,
    )

    adaptive.to_csv(
        OUT / "adaptive_policy_comparison.csv",
        index=False,
    )

    print("Methodology robustness package complete.")
    print()

    print("Dinucleotide baseline:")
    for row in dinucleotide.itertuples(
        index=False
    ):
        print(
            f"  {row.evaluation}: "
            f"BA={row.balanced_accuracy:.3f}"
        )

    print()
    print(
        f"Modern BPS correctness AUROC: "
        f"{bps_auc:.3f}"
    )

    for row in bps_operating.itertuples(
        index=False
    ):
        print(
            f"  BPS >= {row.threshold:.2f}: "
            f"coverage={100 * row.coverage:.1f}%, "
            f"accuracy={100 * row.accepted_accuracy:.1f}%, "
            f"high-low accuracy difference="
            f"{100 * row.accuracy_difference:+.1f} pp "
            f"(genus-cluster CI "
            f"{100 * row.genus_cluster_ci95_low:+.1f} to "
            f"{100 * row.genus_cluster_ci95_high:+.1f})"
        )

    print()
    print("BPS by evolutionary novelty:")
    for row in bps_novelty.itertuples(
        index=False
    ):
        print(
            f"  {row.novelty}: "
            f"n={row.n}, "
            f"accuracy={100 * row.overall_accuracy:.1f}%, "
            f"mean BPS={row.mean_bps:.3f}"
        )

    print()
    print("Adaptive-policy comparison:")
    for row in adaptive.itertuples(
        index=False
    ):
        print(
            f"  threshold {row.threshold:.2f}: "
            f"fine={100 * row.fine_only_coverage:.1f}% coverage, "
            f"broad-only={100 * row.broad_selective_coverage:.1f}%, "
            f"adaptive={100 * row.adaptive_coverage:.1f}% "
            f"({100 * row.adaptive_fine_fraction:.1f}% "
            f"of accepted outputs remain fine-resolution)"
        )

    print()
    print(
        "Saved: results/methodology_robustness/"
    )


if __name__ == "__main__":
    main()
