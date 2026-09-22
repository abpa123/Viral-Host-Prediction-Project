#!/usr/bin/env python3
"""Evaluate pooled ESM-2 representations on frozen reservoir benchmarks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

MODEL_CONFIGS = {
    "35m": {"tag": "t12_35m", "dim": 480, "result_dir": "reservoir_esm2_baseline"},
    "650m": {"tag": "t33_650m", "dim": 1280, "result_dir": "reservoir_esm2_650m_sensitivity"},
}

MODEL_KEY = "35m"
EXPECTED_DIM = 480
PROTEIN_EMBEDDINGS = PROJECT / "data/processed/modeling/babayan_esm2_t12_35m_protein_embeddings.npz"
PROTEIN_INDEX = PROJECT / "data/metadata/modeling/babayan_esm2_t12_35m_embedding_index.csv"
VIRUS_EMBEDDINGS = PROJECT / "data/processed/modeling/babayan_esm2_t12_35m_virus_embeddings.csv"
OUTPUT_DIR = PROJECT / "results/reservoir_esm2_baseline"


def configure_model(key):
    global MODEL_KEY, EXPECTED_DIM, PROTEIN_EMBEDDINGS, PROTEIN_INDEX, VIRUS_EMBEDDINGS, OUTPUT_DIR
    cfg = MODEL_CONFIGS[key]
    MODEL_KEY = key
    EXPECTED_DIM = cfg["dim"]
    tag = cfg["tag"]
    PROTEIN_EMBEDDINGS = PROJECT / f"data/processed/modeling/babayan_esm2_{tag}_protein_embeddings.npz"
    PROTEIN_INDEX = PROJECT / f"data/metadata/modeling/babayan_esm2_{tag}_embedding_index.csv"
    VIRUS_EMBEDDINGS = PROJECT / f"data/processed/modeling/babayan_esm2_{tag}_virus_embeddings.csv"
    OUTPUT_DIR = PROJECT / "results" / cfg["result_dir"]


SEED = 20260828
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3


CANDIDATES = [
    {
        "kernel": "linear",
        "C": 0.1,
        "gamma": "scale",
    },
    {
        "kernel": "linear",
        "C": 1.0,
        "gamma": "scale",
    },
    {
        "kernel": "linear",
        "C": 10.0,
        "gamma": "scale",
    },
    {
        "kernel": "rbf",
        "C": 0.1,
        "gamma": "scale",
    },
    {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
    },
    {
        "kernel": "rbf",
        "C": 10.0,
        "gamma": "scale",
    },
    {
        "kernel": "rbf",
        "C": 0.1,
        "gamma": 0.01,
    },
    {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": 0.01,
    },
    {
        "kernel": "rbf",
        "C": 10.0,
        "gamma": 0.01,
    },
]


def make_model(candidate):
    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "model",
                SVC(
                    kernel=candidate["kernel"],
                    C=candidate["C"],
                    gamma=candidate["gamma"],
                    class_weight="balanced",
                ),
            ),
        ]
    )


def safe_balanced_accuracy(
    y_true,
    y_pred,
):
    """
    Mean recall across classes actually present in y_true.

    This avoids unstable warnings when a small fold does not contain
    every reservoir class.
    """
    labels = np.unique(y_true)

    recalls = []

    for label in labels:
        mask = y_true == label

        recalls.append(
            np.mean(
                y_pred[mask] == label
            )
        )

    return float(np.mean(recalls))


def load_virus_embeddings():
    benchmark = pd.read_csv(
        BENCHMARK
    )

    protein_index = pd.read_csv(
        PROTEIN_INDEX
    )

    archive = np.load(
        PROTEIN_EMBEDDINGS,
        allow_pickle=False,
    )

    if not bool(
        archive["all_complete"].item()
    ):
        raise ValueError(
            "ESM-2 embedding file is incomplete"
        )

    embeddings = archive[
        "protein_embeddings"
    ]

    saved_keys = (
        archive["protein_keys"]
        .astype(str)
        .tolist()
    )

    index_keys = (
        protein_index["protein_key"]
        .astype(str)
        .tolist()
    )

    if saved_keys != index_keys:
        raise ValueError(
            "Protein embedding/index order mismatch"
        )

    if embeddings.shape != (
        len(protein_index),
        EXPECTED_DIM,
    ):
        raise ValueError(
            "Unexpected protein embedding shape: "
            f"{embeddings.shape}"
        )

    if not np.isfinite(
        embeddings
    ).all():
        raise ValueError(
            "Non-finite protein embeddings"
        )

    protein_index = (
        protein_index.copy()
    )

    protein_index[
        "embedding_row"
    ] = np.arange(
        len(protein_index)
    )

    benchmark_accessions = (
        benchmark[
            "genbank_accession"
        ]
        .astype(str)
        .tolist()
    )

    protein_accessions = set(
        protein_index[
            "genbank_accession"
        ].astype(str)
    )

    missing = [
        accession
        for accession
        in benchmark_accessions
        if accession
        not in protein_accessions
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} benchmark viruses "
            "have no ESM-2 proteins"
        )

    rows = []

    for virus in benchmark.itertuples(
        index=False
    ):
        accession = str(
            virus.genbank_accession
        )

        subset = protein_index[
            protein_index[
                "genbank_accession"
            ].astype(str)
            == accession
        ]

        indices = (
            subset[
                "embedding_row"
            ]
            .to_numpy(dtype=int)
        )

        lengths = (
            subset["aa_length"]
            .to_numpy(dtype=float)
        )

        if len(indices) == 0:
            raise ValueError(
                f"No proteins for {accession}"
            )

        if np.any(lengths <= 0):
            raise ValueError(
                f"Invalid protein length for "
                f"{accession}"
            )

        virus_embedding = np.average(
            embeddings[indices],
            axis=0,
            weights=lengths,
        )

        row = {
            "genbank_accession":
                accession,
        }

        for index, value in enumerate(
            virus_embedding
        ):
            row[
                f"esm2_{index:03d}"
            ] = float(value)

        rows.append(row)

    virus_features = pd.DataFrame(
        rows
    )

    if len(virus_features) != 437:
        raise ValueError(
            "Expected 437 virus embeddings"
        )

    if (
        virus_features[
            "genbank_accession"
        ].duplicated().any()
    ):
        raise ValueError(
            "Duplicate virus embeddings"
        )

    VIRUS_EMBEDDINGS.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    virus_features.to_csv(
        VIRUS_EMBEDDINGS,
        index=False,
    )

    merged = benchmark.merge(
        virus_features,
        on="genbank_accession",
        how="left",
        validate="one_to_one",
    )

    feature_columns = [
        column
        for column in merged.columns
        if column.startswith("esm2_")
    ]

    X = merged[
        feature_columns
    ].to_numpy(dtype=float)

    if X.shape != (437, EXPECTED_DIM):
        raise ValueError(
            "Unexpected virus embedding shape: "
            f"{X.shape}"
        )

    if not np.isfinite(X).all():
        raise ValueError(
            "Non-finite virus embeddings"
        )

    return merged, X


def add_matched_random_folds(
    data,
):
    """
    Create a random split using only the 370 viruses eligible for
    genus/family holdout.

    This provides a fair random-vs-taxonomy comparison on the exact
    same virus subset.
    """
    data = data.copy()

    data[
        "matched_random_fold"
    ] = np.nan

    eligible_mask = (
        data[
            "taxonomy_holdout_eligible"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    eligible_indices = np.flatnonzero(
        eligible_mask.to_numpy()
    )

    y = (
        data.loc[
            eligible_mask,
            "reservoir",
        ]
        .astype(str)
        .to_numpy()
    )

    splitter = StratifiedKFold(
        n_splits=N_OUTER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    dummy_X = np.zeros(
        (len(y), 1)
    )

    for fold, (
        _,
        test_local,
    ) in enumerate(
        splitter.split(
            dummy_X,
            y,
        ),
        start=1,
    ):
        test_global = (
            eligible_indices[
                test_local
            ]
        )

        data.loc[
            test_global,
            "matched_random_fold",
        ] = fold

    return data


def inner_splits(
    X,
    y,
    groups,
    grouped,
):
    if grouped:
        splitter = (
            StratifiedGroupKFold(
                n_splits=N_INNER_FOLDS,
                shuffle=True,
                random_state=SEED,
            )
        )

        return list(
            splitter.split(
                X,
                y,
                groups=groups,
            )
        )

    splitter = StratifiedKFold(
        n_splits=N_INNER_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    return list(
        splitter.split(
            X,
            y,
        )
    )


def select_hyperparameters(
    X,
    y,
    groups,
    grouped,
):
    splits = inner_splits(
        X,
        y,
        groups,
        grouped,
    )

    best_candidate = None
    best_score = -np.inf

    for candidate in CANDIDATES:
        fold_scores = []

        for (
            train_index,
            validation_index,
        ) in splits:
            model = make_model(
                candidate
            )

            model.fit(
                X[train_index],
                y[train_index],
            )

            prediction = model.predict(
                X[validation_index]
            )

            score = (
                safe_balanced_accuracy(
                    y[
                        validation_index
                    ],
                    prediction,
                )
            )

            fold_scores.append(score)

        mean_score = float(
            np.mean(fold_scores)
        )

        if mean_score > best_score:
            best_score = mean_score
            best_candidate = candidate

    return (
        best_candidate,
        best_score,
    )


def evaluate_scheme(
    data,
    X,
    scheme,
    fold_column,
    group_column=None,
):
    fold_values = (
        pd.to_numeric(
            data[fold_column],
            errors="coerce",
        )
    )

    usable = (
        fold_values.notna()
    ).to_numpy()

    y_all = (
        data["reservoir"]
        .astype(str)
        .to_numpy()
    )

    predictions_rows = []
    metrics_rows = []
    hyperparameter_rows = []

    for outer_fold in range(
        1,
        N_OUTER_FOLDS + 1,
    ):
        test_mask = (
            usable
            & (
                fold_values.to_numpy()
                == outer_fold
            )
        )

        train_mask = (
            usable
            & ~test_mask
        )

        train_indices = (
            np.flatnonzero(
                train_mask
            )
        )

        test_indices = (
            np.flatnonzero(
                test_mask
            )
        )

        X_train = X[
            train_indices
        ]

        y_train = y_all[
            train_indices
        ]

        X_test = X[
            test_indices
        ]

        y_test = y_all[
            test_indices
        ]

        grouped = (
            group_column is not None
        )

        if grouped:
            groups_train = (
                data.iloc[
                    train_indices
                ][
                    group_column
                ]
                .astype(str)
                .to_numpy()
            )
        else:
            groups_train = None

        (
            candidate,
            inner_score,
        ) = select_hyperparameters(
            X_train,
            y_train,
            groups_train,
            grouped,
        )

        model = make_model(
            candidate
        )

        model.fit(
            X_train,
            y_train,
        )

        prediction = model.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            prediction,
        )

        balanced = (
            safe_balanced_accuracy(
                y_test,
                prediction,
            )
        )

        macro_f1 = f1_score(
            y_test,
            prediction,
            average="macro",
            zero_division=0,
        )

        metrics_rows.append(
            {
                "evaluation":
                    scheme,
                "outer_fold":
                    outer_fold,
                "n_train":
                    len(train_indices),
                "n_test":
                    len(test_indices),
                "accuracy":
                    accuracy,
                "balanced_accuracy":
                    balanced,
                "macro_f1":
                    macro_f1,
            }
        )

        hyperparameter_rows.append(
            {
                "evaluation":
                    scheme,
                "outer_fold":
                    outer_fold,
                "kernel":
                    candidate[
                        "kernel"
                    ],
                "C":
                    candidate["C"],
                "gamma":
                    candidate[
                        "gamma"
                    ],
                "inner_balanced_accuracy":
                    inner_score,
            }
        )

        for local_index, (
            true_label,
            predicted_label,
        ) in enumerate(
            zip(
                y_test,
                prediction,
            )
        ):
            row_index = (
                test_indices[
                    local_index
                ]
            )

            predictions_rows.append(
                {
                    "evaluation":
                        scheme,
                    "outer_fold":
                        outer_fold,
                    "genbank_accession":
                        data.iloc[
                            row_index
                        ][
                            "genbank_accession"
                        ],
                    "virus_name":
                        data.iloc[
                            row_index
                        ][
                            "virus_name"
                        ],
                    "true_reservoir":
                        true_label,
                    "predicted_reservoir":
                        predicted_label,
                    "correct":
                        (
                            true_label
                            == predicted_label
                        ),
                }
            )

    return (
        metrics_rows,
        hyperparameter_rows,
        predictions_rows,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", choices=sorted(MODEL_CONFIGS), default="35m",
        help="ESM-2 size; default preserves the frozen 35M baseline.",
    )
    args = parser.parse_args()
    configure_model(args.model)

    for path in (
        BENCHMARK,
        PROTEIN_EMBEDDINGS,
        PROTEIN_INDEX,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    data, X = (
        load_virus_embeddings()
    )

    data = add_matched_random_folds(
        data
    )

    evaluations = [
        (
            "random",
            "random_fold",
            None,
        ),
        (
            "matched_random",
            "matched_random_fold",
            None,
        ),
        (
            "genus_holdout",
            "genus_fold",
            "virus_genus",
        ),
        (
            "family_holdout",
            "family_fold",
            "virus_family",
        ),
    ]

    all_metrics = []
    all_hyperparameters = []
    all_predictions = []

    print(
        f"Evaluating ESM-2 {MODEL_KEY} reservoir baseline."
    )
    print(
        "Viruses: 437"
    )
    print(
        f"ESM-2 features: {EXPECTED_DIM}"
    )

    for (
        name,
        fold_column,
        group_column,
    ) in evaluations:
        (
            metrics,
            hyperparameters,
            predictions,
        ) = evaluate_scheme(
            data,
            X,
            name,
            fold_column,
            group_column,
        )

        all_metrics.extend(
            metrics
        )

        all_hyperparameters.extend(
            hyperparameters
        )

        all_predictions.extend(
            predictions
        )

    metrics = pd.DataFrame(
        all_metrics
    )

    hyperparameters = pd.DataFrame(
        all_hyperparameters
    )

    predictions = pd.DataFrame(
        all_predictions
    )

    summary_rows = []

    for evaluation in [
        "random",
        "matched_random",
        "genus_holdout",
        "family_holdout",
    ]:
        subset = predictions[
            predictions["evaluation"] == evaluation
        ]

        y_true = (
            subset["true_reservoir"]
            .astype(str)
            .to_numpy()
        )

        y_pred = (
            subset["predicted_reservoir"]
            .astype(str)
            .to_numpy()
        )

        summary_rows.append(
            {
                "evaluation": evaluation,
                "n_test_total": len(subset),
                "accuracy": accuracy_score(
                    y_true,
                    y_pred,
                ),
                "balanced_accuracy":
                    safe_balanced_accuracy(
                        y_true,
                        y_pred,
                    ),
                "macro_f1": f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)
    
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        OUTPUT_DIR
        / "evaluation_summary.csv",
        index=False,
    )

    metrics.to_csv(
        OUTPUT_DIR
        / "outer_fold_metrics.csv",
        index=False,
    )

    hyperparameters.to_csv(
        OUTPUT_DIR
        / "selected_hyperparameters.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR
        / "predictions.csv",
        index=False,
    )

    print()
    print(
        summary.to_string(
            index=False,
            formatters={
                "accuracy":
                    "{:.3f}".format,
                "balanced_accuracy":
                    "{:.3f}".format,
                "macro_f1":
                    "{:.3f}".format,
            },
        )
    )

    print()
    print(
        f"Saved: {VIRUS_EMBEDDINGS.relative_to(PROJECT)}"
    )

    print(
        f"Saved: {OUTPUT_DIR.relative_to(PROJECT)}/"
    )


if __name__ == "__main__":
    main()
