#!/usr/bin/env python3
"""Evaluate leakage-safe Babayan-style phylogenetic-neighborhood features."""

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

PAIRWISE_BLAST = (
    PROJECT
    / "data/processed/modeling/babayan_pairwise_blast.tsv.gz"
)

OUTPUT_DIR = (
    PROJECT
    / "results/reservoir_babayan_pn"
)

SEED = 20260828
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3

MAX_NEIGHBORS = 5
EVALUE_CUTOFF = 1e-3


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


def safe_balanced_accuracy(
    y_true,
    y_pred,
):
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


def make_model(candidate):
    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "svm",
                SVC(
                    kernel=candidate["kernel"],
                    C=candidate["C"],
                    gamma=candidate["gamma"],
                    class_weight="balanced",
                    max_iter=100000,
                ),
            ),
        ]
    )


def add_matched_random_folds(
    benchmark,
):
    benchmark = benchmark.copy()

    benchmark[
        "matched_random_fold"
    ] = np.nan

    eligible = (
        benchmark[
            "taxonomy_holdout_eligible"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    eligible_indices = np.flatnonzero(
        eligible.to_numpy()
    )

    y = (
        benchmark.loc[
            eligible,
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

    for fold, (_, test_local) in enumerate(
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

        benchmark.loc[
            test_global,
            "matched_random_fold",
        ] = fold

    return benchmark


def build_hit_lookup(hits):
    lookup = {}

    for accession, group in hits.groupby(
        "query_accession",
        sort=False,
    ):
        lookup[str(accession)] = (
            group.sort_values(
                "blast_output_rank"
            )
            .reset_index(drop=True)
        )

    return lookup


def build_pn_features(
    query_indices,
    reference_indices,
    benchmark,
    hit_lookup,
    class_names,
    training_queries,
):
    """
    Construct Babayan-style reservoir support.

    Reference-virus labels come only from the supplied reference set.

    For training-query features, 100%-identity hits are excluded to
    reproduce Babayan's handling of training viruses. For held-out
    queries, 100%-identity matches to distinct training accessions
    remain eligible, matching their test-set behavior.
    """
    accessions = (
        benchmark[
            "genbank_accession"
        ]
        .astype(str)
        .to_numpy()
    )

    reservoirs = (
        benchmark[
            "reservoir"
        ]
        .astype(str)
        .to_numpy()
    )

    reference_accessions = {
        accessions[index]
        for index in reference_indices
    }

    reservoir_by_accession = {
        accessions[index]:
            reservoirs[index]
        for index in reference_indices
    }

    class_to_column = {
        label: column
        for column, label
        in enumerate(class_names)
    }

    features = np.zeros(
        (
            len(query_indices),
            len(class_names),
        ),
        dtype=float,
    )

    metadata = []

    uniform = np.full(
        len(class_names),
        1.0 / len(class_names),
        dtype=float,
    )

    for row, query_index in enumerate(
        query_indices
    ):
        query_accession = (
            accessions[
                query_index
            ]
        )

        query_hits = hit_lookup.get(
            query_accession
        )

        if query_hits is None:
            selected = pd.DataFrame()

        else:
            selected = query_hits[
                (
                    query_hits[
                        "subject_accession"
                    ]
                    .astype(str)
                    .isin(
                        reference_accessions
                    )
                )
                & (
                    query_hits[
                        "query_accession"
                    ].astype(str)
                    !=
                    query_hits[
                        "subject_accession"
                    ].astype(str)
                )
                & (
                    query_hits[
                        "evalue"
                    ]
                    < EVALUE_CUTOFF
                )
            ].copy()

            if training_queries:
                selected = selected[
                    selected[
                        "percent_identity"
                    ]
                    < 100.0
                ]

            selected = (
                selected.sort_values(
                    "blast_output_rank"
                )
                .head(
                    MAX_NEIGHBORS
                )
            )

        if selected.empty:
            features[row] = uniform

            metadata.append(
                {
                    "n_neighbors": 0,
                    "max_percent_identity":
                        np.nan,
                    "mean_percent_identity":
                        np.nan,
                }
            )

            continue

        identities = (
            selected[
                "percent_identity"
            ]
            .to_numpy(dtype=float)
        )

        identity_sum = float(
            identities.sum()
        )

        if identity_sum <= 0:
            raise ValueError(
                "Invalid BLAST identity sum"
            )

        relative_support = (
            identities
            / identity_sum
        )

        support = np.zeros(
            len(class_names),
            dtype=float,
        )

        for (
            subject_accession,
            weight,
        ) in zip(
            selected[
                "subject_accession"
            ].astype(str),
            relative_support,
        ):
            reservoir = (
                reservoir_by_accession[
                    subject_accession
                ]
            )

            support[
                class_to_column[
                    reservoir
                ]
            ] += float(weight)

        if not np.isclose(
            support.sum(),
            1.0,
            atol=1e-8,
        ):
            raise ValueError(
                "PN support does not sum to 1"
            )

        features[row] = support

        metadata.append(
            {
                "n_neighbors":
                    len(selected),
                "max_percent_identity":
                    float(
                        identities.max()
                    ),
                "mean_percent_identity":
                    float(
                        identities.mean()
                    ),
            }
        )

    return (
        features,
        pd.DataFrame(metadata),
    )


def make_inner_splits(
    outer_train_indices,
    labels,
    groups,
    grouped,
    outer_fold,
):
    y = labels[
        outer_train_indices
    ]

    dummy_X = np.zeros(
        (len(y), 1)
    )

    if grouped:
        splitter = (
            StratifiedGroupKFold(
                n_splits=N_INNER_FOLDS,
                shuffle=True,
                random_state=(
                    SEED
                    + outer_fold
                ),
            )
        )

        local_splits = splitter.split(
            dummy_X,
            y,
            groups=groups[
                outer_train_indices
            ],
        )

    else:
        splitter = StratifiedKFold(
            n_splits=N_INNER_FOLDS,
            shuffle=True,
            random_state=(
                SEED
                + outer_fold
            ),
        )

        local_splits = splitter.split(
            dummy_X,
            y,
        )

    return [
        (
            outer_train_indices[
                train_local
            ],
            outer_train_indices[
                validation_local
            ],
        )
        for (
            train_local,
            validation_local,
        ) in local_splits
    ]


def select_candidate(
    inner_data,
    labels,
):
    best_candidate = None
    best_score = -np.inf

    for candidate in CANDIDATES:
        scores = []

        for (
            train_indices,
            validation_indices,
            X_train,
            X_validation,
        ) in inner_data:
            model = make_model(
                candidate
            )

            model.fit(
                X_train,
                labels[
                    train_indices
                ],
            )

            prediction = model.predict(
                X_validation
            )

            scores.append(
                safe_balanced_accuracy(
                    labels[
                        validation_indices
                    ],
                    prediction,
                )
            )

        mean_score = float(
            np.mean(scores)
        )

        if mean_score > best_score:
            best_score = mean_score
            best_candidate = candidate

    return (
        best_candidate,
        best_score,
    )


def evaluate_scheme(
    benchmark,
    hit_lookup,
    labels,
    class_names,
    evaluation,
    fold_column,
    group_column,
):
    folds = pd.to_numeric(
        benchmark[
            fold_column
        ],
        errors="coerce",
    )

    usable = (
        folds.notna()
        .to_numpy()
    )

    if group_column is None:
        grouped = False

        groups = np.asarray(
            [""] * len(benchmark)
        )

    else:
        grouped = True

        groups = (
            benchmark[
                group_column
            ]
            .astype(str)
            .to_numpy()
        )

    metric_rows = []
    prediction_rows = []
    parameter_rows = []
    feature_rows = []

    for outer_fold in range(
        1,
        N_OUTER_FOLDS + 1,
    ):
        print(
            f"{evaluation} fold "
            f"{outer_fold}/{N_OUTER_FOLDS}"
        )

        fold_values = (
            folds.to_numpy()
        )

        test_mask = (
            usable
            & (
                fold_values
                == outer_fold
            )
        )

        train_mask = (
            usable
            & ~test_mask
        )

        train_indices = np.flatnonzero(
            train_mask
        )

        test_indices = np.flatnonzero(
            test_mask
        )

        if grouped:
            overlap = (
                set(
                    groups[
                        train_indices
                    ]
                )
                &
                set(
                    groups[
                        test_indices
                    ]
                )
            )

            if overlap:
                raise ValueError(
                    f"{evaluation} fold "
                    f"{outer_fold} has "
                    "group leakage"
                )

        inner_splits = (
            make_inner_splits(
                train_indices,
                labels,
                groups,
                grouped,
                outer_fold,
            )
        )

        inner_data = []

        for (
            inner_train,
            inner_validation,
        ) in inner_splits:
            X_inner_train, _ = (
                build_pn_features(
                    inner_train,
                    inner_train,
                    benchmark,
                    hit_lookup,
                    class_names,
                    training_queries=True,
                )
            )

            X_inner_validation, _ = (
                build_pn_features(
                    inner_validation,
                    inner_train,
                    benchmark,
                    hit_lookup,
                    class_names,
                    training_queries=False,
                )
            )

            inner_data.append(
                (
                    inner_train,
                    inner_validation,
                    X_inner_train,
                    X_inner_validation,
                )
            )

        (
            candidate,
            inner_score,
        ) = select_candidate(
            inner_data,
            labels,
        )

        X_train, _ = (
            build_pn_features(
                train_indices,
                train_indices,
                benchmark,
                hit_lookup,
                class_names,
                training_queries=True,
            )
        )

        (
            X_test,
            test_metadata,
        ) = build_pn_features(
            test_indices,
            train_indices,
            benchmark,
            hit_lookup,
            class_names,
            training_queries=False,
        )

        model = make_model(
            candidate
        )

        model.fit(
            X_train,
            labels[
                train_indices
            ],
        )

        prediction = model.predict(
            X_test
        )

        y_test = labels[
            test_indices
        ]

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

        metric_rows.append(
            {
                "evaluation":
                    evaluation,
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
                "test_no_neighbor_count":
                    int(
                        (
                            test_metadata[
                                "n_neighbors"
                            ]
                            == 0
                        ).sum()
                    ),
                "mean_test_neighbors":
                    float(
                        test_metadata[
                            "n_neighbors"
                        ].mean()
                    ),
            }
        )

        parameter_rows.append(
            {
                "evaluation":
                    evaluation,
                "outer_fold":
                    outer_fold,
                "kernel":
                    candidate[
                        "kernel"
                    ],
                "C":
                    candidate[
                        "C"
                    ],
                "gamma":
                    candidate[
                        "gamma"
                    ],
                "inner_balanced_accuracy":
                    inner_score,
            }
        )

        for local_row, virus_index in enumerate(
            test_indices
        ):
            true_index = int(
                y_test[
                    local_row
                ]
            )

            predicted_index = int(
                prediction[
                    local_row
                ]
            )

            prediction_rows.append(
                {
                    "evaluation":
                        evaluation,
                    "outer_fold":
                        outer_fold,
                    "genbank_accession":
                        benchmark.iloc[
                            virus_index
                        ][
                            "genbank_accession"
                        ],
                    "virus_name":
                        benchmark.iloc[
                            virus_index
                        ][
                            "virus_name"
                        ],
                    "true_reservoir":
                        class_names[
                            true_index
                        ],
                    "predicted_reservoir":
                        class_names[
                            predicted_index
                        ],
                    "correct":
                        (
                            true_index
                            == predicted_index
                        ),
                    "n_neighbors":
                        int(
                            test_metadata.iloc[
                                local_row
                            ][
                                "n_neighbors"
                            ]
                        ),
                    "max_percent_identity":
                        test_metadata.iloc[
                            local_row
                        ][
                            "max_percent_identity"
                        ],
                    "mean_percent_identity":
                        test_metadata.iloc[
                            local_row
                        ][
                            "mean_percent_identity"
                        ],
                }
            )

            feature_row = {
                "evaluation":
                    evaluation,
                "outer_fold":
                    outer_fold,
                "genbank_accession":
                    benchmark.iloc[
                        virus_index
                    ][
                        "genbank_accession"
                    ],
            }

            for class_column, class_name in enumerate(
                class_names
            ):
                feature_row[
                    f"pn_{class_name}"
                ] = float(
                    X_test[
                        local_row,
                        class_column,
                    ]
                )

            feature_rows.append(
                feature_row
            )

    return (
        metric_rows,
        prediction_rows,
        parameter_rows,
        feature_rows,
    )


def main():
    for path in (
        BENCHMARK,
        PAIRWISE_BLAST,
    ):
        if not path.exists():
            raise FileNotFoundError(
                path
            )

    benchmark = pd.read_csv(
        BENCHMARK
    )

    if len(benchmark) != 437:
        raise ValueError(
            "Expected 437 benchmark viruses"
        )

    benchmark = (
        add_matched_random_folds(
            benchmark
        )
    )

    hits = pd.read_csv(
        PAIRWISE_BLAST,
        sep="\t",
        compression="gzip",
    )

    required_hit_columns = {
        "query_accession",
        "subject_accession",
        "percent_identity",
        "evalue",
        "blast_output_rank",
    }

    missing = (
        required_hit_columns
        - set(hits.columns)
    )

    if missing:
        raise ValueError(
            "Pairwise BLAST file missing: "
            + ", ".join(
                sorted(missing)
            )
        )

    hit_lookup = (
        build_hit_lookup(
            hits
        )
    )

    class_names = sorted(
        benchmark[
            "reservoir"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    if len(class_names) != 11:
        raise ValueError(
            "Expected 11 reservoir classes"
        )

    class_to_index = {
        class_name: index
        for index, class_name
        in enumerate(class_names)
    }

    labels = np.asarray(
        [
            class_to_index[
                str(reservoir)
            ]
            for reservoir
            in benchmark[
                "reservoir"
            ]
        ],
        dtype=int,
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
    all_predictions = []
    all_parameters = []
    all_features = []

    print(
        "Evaluating Babayan-style "
        "phylogenetic neighborhood."
    )
    print(
        f"Viruses: {len(benchmark)}"
    )
    print(
        f"Reservoir classes: "
        f"{len(class_names)}"
    )
    print(
        f"Maximum neighbors: "
        f"{MAX_NEIGHBORS}"
    )
    print(
        f"E-value cutoff: "
        f"{EVALUE_CUTOFF}"
    )
    print()

    for (
        evaluation,
        fold_column,
        group_column,
    ) in evaluations:
        (
            metrics,
            predictions,
            parameters,
            features,
        ) = evaluate_scheme(
            benchmark,
            hit_lookup,
            labels,
            class_names,
            evaluation,
            fold_column,
            group_column,
        )

        all_metrics.extend(
            metrics
        )

        all_predictions.extend(
            predictions
        )

        all_parameters.extend(
            parameters
        )

        all_features.extend(
            features
        )

    metrics = pd.DataFrame(
        all_metrics
    )

    predictions = pd.DataFrame(
        all_predictions
    )

    parameters = pd.DataFrame(
        all_parameters
    )

    features = pd.DataFrame(
        all_features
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
                "no_neighbor_tests": int(
                    (
                        subset["n_neighbors"] == 0
                    ).sum()
                ),
                "mean_neighbors": float(
                    subset["n_neighbors"].mean()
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

    predictions.to_csv(
        OUTPUT_DIR
        / "predictions.csv",
        index=False,
    )

    parameters.to_csv(
        OUTPUT_DIR
        / "selected_hyperparameters.csv",
        index=False,
    )

    features.to_csv(
        OUTPUT_DIR
        / "test_pn_features.csv",
        index=False,
    )

    notes = pd.DataFrame(
        [
            {
                "representation":
                    (
                        "Babayan-style "
                        "phylogenetic neighborhood"
                    ),
                "max_neighbors":
                    MAX_NEIGHBORS,
                "evalue_cutoff":
                    EVALUE_CUTOFF,
                "neighbor_weight":
                    "percent_identity / sum(percent_identity)",
                "no_hit_behavior":
                    (
                        "uniform support across "
                        "11 reservoir classes"
                    ),
                "training_query_behavior":
                    (
                        "self hits and all "
                        "100%-identity hits excluded"
                    ),
                "test_query_behavior":
                    (
                        "only references belonging "
                        "to the current training set "
                        "are eligible"
                    ),
                "classifier":
                    (
                        "nested-tuned SVM using "
                        "same grid as other "
                        "representation baselines"
                    ),
                "leakage_control":
                    (
                        "PN features rebuilt inside "
                        "every inner and outer split "
                        "using only reference-virus "
                        "labels from that split's "
                        "training set"
                    ),
            }
        ]
    )

    notes.to_csv(
        OUTPUT_DIR
        / "methodological_notes.csv",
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
                "mean_neighbors":
                    "{:.2f}".format,
            },
        )
    )

    print()
    print(
        "Saved: "
        "results/reservoir_babayan_pn/"
    )


if __name__ == "__main__":
    main()
