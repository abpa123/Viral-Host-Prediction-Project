from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    make_scorer,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT = Path(__file__).resolve().parents[1]

FOLDS = (
    PROJECT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

ORIGINAL_DATA = (
    PROJECT
    / "data/original/BabayanEtAl_VirusData.csv"
)

FEATURE_IMPORTANCE = (
    PROJECT
    / "results/original_reservoir_feature_selection"
    / "featureImportance_reservoir.csv"
)

FOURMER_FEATURES = (
    PROJECT
    / "data/processed/modeling/babayan_4mer_features.csv"
)

OUTPUT_DIR = (
    PROJECT
    / "results/reservoir_baseline_nested_tuning"
)

SEED = 20260828
INNER_FOLDS = 3


def safe_balanced_accuracy(y_true, y_pred):
    """
    Mean recall over classes actually present in y_true.

    This avoids sklearn warnings when a prediction contains a class
    that happens not to occur in one small validation fold.
    """
    labels = np.unique(y_true)

    return recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )


BALANCED_SCORER = make_scorer(
    safe_balanced_accuracy,
    greater_is_better=True,
)


def make_pipeline():
    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "svm",
                SVC(
                    class_weight="balanced",
                ),
            ),
        ]
    )


PARAM_GRID = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1.0, 10.0],
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1.0, 10.0],
        "svm__gamma": ["scale", 0.01],
    },
]


def align_features(
    benchmark,
    feature_table,
    accession_column,
    feature_columns,
):
    aligned = benchmark[
        ["genbank_accession"]
    ].merge(
        feature_table[
            [accession_column] + feature_columns
        ],
        left_on="genbank_accession",
        right_on=accession_column,
        how="left",
        validate="one_to_one",
    )

    if aligned[feature_columns].isna().any().any():
        missing = aligned.loc[
            aligned[feature_columns]
            .isna()
            .any(axis=1),
            "genbank_accession",
        ].tolist()

        raise ValueError(
            "Missing features for: "
            + ", ".join(missing[:10])
        )

    return aligned[
        feature_columns
    ].to_numpy(dtype=float)


def build_inner_cv(
    y_train,
    groups_train,
    grouped,
    outer_fold,
):
    if grouped:
        return StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED + outer_fold,
        )

    return StratifiedKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + outer_fold,
    )


def evaluate_representation(
    benchmark,
    X,
    representation,
    evaluation,
    fold_column,
    group_column,
):
    eligible = benchmark[
        fold_column
    ].notna()

    indices = np.flatnonzero(
        eligible.to_numpy()
    )

    data = (
        benchmark
        .iloc[indices]
        .reset_index(drop=True)
    )

    features = X[indices]

    outer_folds = sorted(
        data[fold_column]
        .astype(int)
        .unique()
    )

    all_predictions = []
    outer_metrics = []
    selected_parameters = []

    for outer_fold in outer_folds:
        print(
            f"  {evaluation} "
            f"fold {outer_fold}/{len(outer_folds)}"
        )

        test_mask = (
            data[fold_column]
            .astype(int)
            .eq(outer_fold)
            .to_numpy()
        )

        train_mask = ~test_mask

        train = (
            data
            .loc[train_mask]
            .reset_index(drop=True)
        )

        test = (
            data
            .loc[test_mask]
            .reset_index(drop=True)
        )

        X_train = features[train_mask]
        X_test = features[test_mask]

        y_train = train[
            "reservoir"
        ].to_numpy()

        y_test = test[
            "reservoir"
        ].to_numpy()

        grouped = (
            group_column is not None
        )

        if grouped:
            train_groups = train[
                group_column
            ].to_numpy()

            test_groups = set(
                test[group_column]
                .dropna()
            )

            overlap = (
                set(train_groups)
                & test_groups
            )

            if overlap:
                raise ValueError(
                    f"{evaluation}: "
                    f"{group_column} leakage "
                    f"in outer fold {outer_fold}"
                )
        else:
            train_groups = None

        inner_cv = build_inner_cv(
            y_train=y_train,
            groups_train=train_groups,
            grouped=grouped,
            outer_fold=outer_fold,
        )

        search = GridSearchCV(
            estimator=make_pipeline(),
            param_grid=PARAM_GRID,
            scoring=BALANCED_SCORER,
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
        )

        if grouped:
            search.fit(
                X_train,
                y_train,
                groups=train_groups,
            )
        else:
            search.fit(
                X_train,
                y_train,
            )

        prediction = search.predict(
            X_test
        )

        accuracy = accuracy_score(
            y_test,
            prediction,
        )

        balanced_accuracy = (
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

        outer_metrics.append(
            {
                "representation":
                    representation,
                "evaluation":
                    evaluation,
                "fold":
                    outer_fold,
                "n_train":
                    len(train),
                "n_test":
                    len(test),
                "accuracy":
                    accuracy,
                "balanced_accuracy":
                    balanced_accuracy,
                "macro_f1":
                    macro_f1,
                "inner_best_balanced_accuracy":
                    search.best_score_,
            }
        )

        best_params = {
            "representation":
                representation,
            "evaluation":
                evaluation,
            "fold":
                outer_fold,
            "best_inner_balanced_accuracy":
                search.best_score_,
        }

        for key, value in (
            search.best_params_.items()
        ):
            best_params[
                key.replace("svm__", "")
            ] = value

        selected_parameters.append(
            best_params
        )

        fold_predictions = test[
            [
                "original_row",
                "virus_name",
                "genbank_accession",
                "reservoir",
            ]
        ].copy()

        fold_predictions[
            "representation"
        ] = representation

        fold_predictions[
            "evaluation"
        ] = evaluation

        fold_predictions[
            "fold"
        ] = outer_fold

        fold_predictions[
            "predicted_reservoir"
        ] = prediction

        fold_predictions[
            "correct"
        ] = (
            fold_predictions[
                "reservoir"
            ]
            == fold_predictions[
                "predicted_reservoir"
            ]
        )

        all_predictions.append(
            fold_predictions
        )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    summary = {
        "representation":
            representation,
        "evaluation":
            evaluation,
        "n_viruses":
            len(predictions),
        "accuracy":
            accuracy_score(
                predictions[
                    "reservoir"
                ],
                predictions[
                    "predicted_reservoir"
                ],
            ),
        "balanced_accuracy":
            safe_balanced_accuracy(
                predictions[
                    "reservoir"
                ],
                predictions[
                    "predicted_reservoir"
                ],
            ),
        "macro_f1":
            f1_score(
                predictions[
                    "reservoir"
                ],
                predictions[
                    "predicted_reservoir"
                ],
                average="macro",
                zero_division=0,
            ),
    }

    return (
        summary,
        pd.DataFrame(
            outer_metrics
        ),
        pd.DataFrame(
            selected_parameters
        ),
        predictions,
    )


def main():
    required = [
        FOLDS,
        ORIGINAL_DATA,
        FEATURE_IMPORTANCE,
        FOURMER_FEATURES,
    ]

    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)

    benchmark = pd.read_csv(
        FOLDS
    )

    # Create the matched-random split deterministically from the same
    # 370 viruses used in the genus/family holdouts.
    benchmark["matched_random_fold"] = np.nan

    eligible_mask = (
        benchmark["taxonomy_holdout_eligible"]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    eligible_indices = np.flatnonzero(
        eligible_mask.to_numpy()
    )

    y_eligible = (
        benchmark.loc[
            eligible_mask,
            "reservoir",
        ]
        .astype(str)
        .to_numpy()
    )

    n_outer_folds = int(
        pd.to_numeric(
            benchmark["random_fold"],
            errors="coerce",
        ).nunique()
    )

    matched_splitter = StratifiedKFold(
        n_splits=n_outer_folds,
        shuffle=True,
        random_state=SEED,
    )

    dummy_X = np.zeros(
        (len(y_eligible), 1)
    )

    for fold, (_, test_local) in enumerate(
        matched_splitter.split(
            dummy_X,
            y_eligible,
        ),
        start=1,
    ):
        test_global = eligible_indices[
            test_local
        ]

        benchmark.loc[
            test_global,
            "matched_random_fold",
        ] = fold

    original = pd.read_csv(
        ORIGINAL_DATA,
        low_memory=False,
    )

    feature_importance = pd.read_csv(
        FEATURE_IMPORTANCE
    )

    fourmer = pd.read_csv(
        FOURMER_FEATURES
    )

    all_genomic_features = list(
        original.columns[6:]
    )

    selected_50 = (
        feature_importance
        .iloc[-50:, 0]
        .astype(str)
        .tolist()
    )

    if len(set(selected_50)) != 50:
        raise ValueError(
            "Historical selected-50 "
            "feature list is not unique."
        )

    missing_selected = [
        feature
        for feature in selected_50
        if feature
        not in all_genomic_features
    ]

    if missing_selected:
        raise ValueError(
            "Selected genomic features "
            "missing from original data: "
            + ", ".join(
                missing_selected[:10]
            )
        )

    fourmer_columns = [
        column
        for column in fourmer.columns
        if column.startswith("kmer_")
    ]

    if len(fourmer_columns) != 256:
        raise ValueError(
            "Expected 256 4-mer features, "
            f"found {len(fourmer_columns)}."
        )

    X_fourmer = align_features(
        benchmark,
        fourmer,
        "genbank_accession",
        fourmer_columns,
    )

    X_all_genomic = align_features(
        benchmark,
        original,
        "Genbank accession",
        all_genomic_features,
    )

    X_selected_50 = align_features(
        benchmark,
        original,
        "Genbank accession",
        selected_50,
    )

    representations = [
        (
            "4mer_256",
            X_fourmer,
        ),
        (
            "babayan_genomic_all4229",
            X_all_genomic,
        ),
        (
            "babayan_selected50_historical",
            X_selected_50,
        ),
    ]

    evaluations = [
        (
            "random_437",
            "random_fold",
            None,
        ),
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

    summaries = []
    outer_metrics = []
    selected_parameters = []
    predictions = []

    print(
        "Nested tuning of reservoir baselines"
    )
    print(
        "Selection metric: "
        "inner balanced accuracy"
    )
    print(
        "Inner folds: "
        f"{INNER_FOLDS}"
    )
    print()

    for (
        representation,
        X,
    ) in representations:
        print(
            f"{representation}: "
            f"{X.shape[0]} viruses x "
            f"{X.shape[1]} features"
        )

        for (
            evaluation,
            fold_column,
            group_column,
        ) in evaluations:
            (
                summary,
                metrics,
                params,
                preds,
            ) = evaluate_representation(
                benchmark=benchmark,
                X=X,
                representation=representation,
                evaluation=evaluation,
                fold_column=fold_column,
                group_column=group_column,
            )

            summaries.append(
                summary
            )

            outer_metrics.append(
                metrics
            )

            selected_parameters.append(
                params
            )

            predictions.append(
                preds
            )

        print()

    summary_df = pd.DataFrame(
        summaries
    )

    outer_metrics_df = pd.concat(
        outer_metrics,
        ignore_index=True,
    )

    selected_parameters_df = (
        pd.concat(
            selected_parameters,
            ignore_index=True,
        )
    )

    predictions_df = pd.concat(
        predictions,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_df.to_csv(
        OUTPUT_DIR
        / "evaluation_summary.csv",
        index=False,
    )

    outer_metrics_df.to_csv(
        OUTPUT_DIR
        / "outer_fold_metrics.csv",
        index=False,
    )

    selected_parameters_df.to_csv(
        OUTPUT_DIR
        / "selected_hyperparameters.csv",
        index=False,
    )

    predictions_df.to_csv(
        OUTPUT_DIR
        / "predictions.csv",
        index=False,
    )

    config = pd.DataFrame(
        [
            {
                "seed": SEED,
                "inner_folds": INNER_FOLDS,
                "selection_metric":
                    "balanced_accuracy",
                "models":
                    "linear_svm;rbf_svm",
                "C_values":
                    "0.1;1;10",
                "rbf_gamma_values":
                    "scale;0.01",
            }
        ]
    )

    config.to_csv(
        OUTPUT_DIR
        / "tuning_config.csv",
        index=False,
    )

    notes = pd.DataFrame(
        [
            {
                "representation":
                    "babayan_selected50_historical",
                "note":
                    "The SVM hyperparameters are nested-tuned, "
                    "but the historical top-50 feature ranking "
                    "was produced using the full Babayan dataset. "
                    "Therefore this representation remains a "
                    "historical comparison rather than a completely "
                    "leakage-free feature-selection benchmark."
            }
        ]
    )

    notes.to_csv(
        OUTPUT_DIR
        / "methodological_notes.csv",
        index=False,
    )

    print()
    print("Nested-tuned results:")
    print()

    for (
        evaluation,
        _,
        _,
    ) in evaluations:
        print(evaluation)

        subset = summary_df[
            summary_df[
                "evaluation"
            ]
            == evaluation
        ]

        for row in subset.itertuples(
            index=False
        ):
            print(
                f"  "
                f"{row.representation}: "
                f"accuracy="
                f"{row.accuracy:.3f}, "
                f"balanced_accuracy="
                f"{row.balanced_accuracy:.3f}, "
                f"macro_f1="
                f"{row.macro_f1:.3f}"
            )

        print()

    print(
        "Saved: "
        "results/"
        "reservoir_baseline_nested_tuning/"
    )


if __name__ == "__main__":
    main()
