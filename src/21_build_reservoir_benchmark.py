from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


PROJECT = Path(__file__).resolve().parents[1]

INVENTORY = (
    PROJECT
    / "data/metadata/original/original_virus_inventory.csv"
)
TAXONOMY = (
    PROJECT
    / "data/metadata/taxonomy/final_original_virus_taxonomy.csv"
)
FASTA = (
    PROJECT
    / "sequences/original/BabayanEtAl_sequences.fasta"
)

OUTPUT_DIR = PROJECT / "data/metadata/modeling"
OUTPUT = OUTPUT_DIR / "reservoir_benchmark_folds.csv"

SEED = 20260828
N_FOLDS = 5


def read_fasta_headers(path):
    headers = set()

    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                headers.add(line[1:].strip().split()[0])

    return headers


def assign_stratified_folds(df):
    folds = np.full(len(df), -1, dtype=int)

    splitter = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    for fold, (_, test_idx) in enumerate(
        splitter.split(df, df["reservoir"]),
        start=1,
    ):
        folds[test_idx] = fold

    return folds


def assign_group_folds(df, eligible, group_column):
    folds = pd.Series(pd.NA, index=df.index, dtype="Int64")

    eligible_indices = np.flatnonzero(eligible.to_numpy())
    subset = df.iloc[eligible_indices].reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    for fold, (_, test_idx) in enumerate(
        splitter.split(
            subset,
            subset["reservoir"],
            groups=subset[group_column],
        ),
        start=1,
    ):
        original_indices = eligible_indices[test_idx]
        folds.iloc[original_indices] = fold

    return folds


def validate_folds(df, fold_column, eligible=None, group_column=None):
    if eligible is None:
        subset = df.copy()
    else:
        subset = df.loc[eligible].copy()

    expected_classes = set(subset["reservoir"])

    for fold in range(1, N_FOLDS + 1):
        test = subset[subset[fold_column] == fold]
        train = subset[subset[fold_column] != fold]

        if test.empty:
            raise ValueError(f"{fold_column}: fold {fold} is empty")

        missing_classes = expected_classes - set(train["reservoir"])

        if missing_classes:
            raise ValueError(
                f"{fold_column}: fold {fold} removes all training "
                f"examples of {sorted(missing_classes)}"
            )

    if group_column is not None:
        counts = subset.groupby(group_column)[fold_column].nunique()

        if (counts != 1).any():
            raise ValueError(
                f"{fold_column}: {group_column} leakage detected"
            )


def main():
    for path in (INVENTORY, TAXONOMY, FASTA):
        if not path.exists():
            raise FileNotFoundError(path)

    inventory = pd.read_csv(INVENTORY)
    taxonomy = pd.read_csv(TAXONOMY)

    benchmark = inventory[
        inventory["original_model_role"] == "primary_training"
    ].copy()

    taxonomy_columns = [
        "original_row",
        "modern_ictv_family",
        "modern_ictv_genus",
        "modern_ictv_species",
        "status",
        "confidence",
    ]

    benchmark = benchmark.merge(
        taxonomy[taxonomy_columns],
        on="original_row",
        how="left",
        validate="one_to_one",
    )

    benchmark = benchmark.rename(
        columns={
            "modern_ictv_family": "virus_family",
            "modern_ictv_genus": "virus_genus",
            "modern_ictv_species": "virus_species",
        }
    )

    fasta_headers = read_fasta_headers(FASTA)

    benchmark["sequence_available"] = (
        benchmark["genbank_accession"].isin(fasta_headers)
    )

    missing_sequences = benchmark.loc[
        ~benchmark["sequence_available"],
        "genbank_accession",
    ].tolist()

    if missing_sequences:
        raise ValueError(
            "Training sequences missing: "
            + ", ".join(missing_sequences[:10])
        )

    taxonomy_eligible = (
        benchmark["virus_genus"].notna()
        & benchmark["virus_family"].notna()
        & benchmark["status"].eq("confident_mapped")
        & benchmark["confidence"].eq("high")
    )

    benchmark["taxonomy_holdout_eligible"] = taxonomy_eligible

    benchmark["random_fold"] = assign_stratified_folds(benchmark)

    benchmark["genus_fold"] = assign_group_folds(
        benchmark,
        taxonomy_eligible,
        "virus_genus",
    )

    benchmark["family_fold"] = assign_group_folds(
        benchmark,
        taxonomy_eligible,
        "virus_family",
    )

    validate_folds(
        benchmark,
        "random_fold",
    )

    validate_folds(
        benchmark,
        "genus_fold",
        eligible=taxonomy_eligible,
        group_column="virus_genus",
    )

    validate_folds(
        benchmark,
        "family_fold",
        eligible=taxonomy_eligible,
        group_column="virus_family",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    columns = [
        "original_row",
        "virus_name",
        "genbank_accession",
        "viral_group",
        "reservoir",
        "virus_family",
        "virus_genus",
        "virus_species",
        "sequence_available",
        "taxonomy_holdout_eligible",
        "random_fold",
        "genus_fold",
        "family_fold",
    ]

    benchmark[columns].to_csv(OUTPUT, index=False)

    eligible = benchmark[taxonomy_eligible]

    print("Reservoir benchmark built.")
    print(f"Training viruses: {len(benchmark)}")
    print(f"Reservoir classes: {benchmark['reservoir'].nunique()}")
    print(
        f"Sequences matched: "
        f"{benchmark['sequence_available'].sum()}/{len(benchmark)}"
    )
    print(f"Genus/family holdout eligible: {len(eligible)}")
    print(f"Unique genera: {eligible['virus_genus'].nunique()}")
    print(f"Unique families: {eligible['virus_family'].nunique()}")
    print(f"Saved: {OUTPUT.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
