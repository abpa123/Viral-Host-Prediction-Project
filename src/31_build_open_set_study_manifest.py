#!/usr/bin/env python3
"""Lock the Babayan open-set reservoir study partitions before model development."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ORIGINAL = ROOT / "data/original/BabayanEtAl_VirusData.csv"
INVENTORY = ROOT / "data/metadata/original/original_virus_inventory.csv"
TAXONOMY = ROOT / "data/metadata/taxonomy/final_original_virus_taxonomy.csv"
FASTA = ROOT / "sequences/original/BabayanEtAl_sequences.fasta"

OUTDIR = ROOT / "data/metadata/modeling"
MANIFEST = OUTDIR / "reservoir_open_set_study_manifest.csv"
LOCK = OUTDIR / "reservoir_open_set_study_lock.json"

MODELED = [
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

EXPECTED_PARTITIONS = {
    "development_in_scope": 437,
    "locked_open_set_test": 28,
    "orphan_application": 69,
    "excluded_missing_reservoir": 2,
}

EXPECTED_RARE = {
    "Cetacean": 2,
    "Diprotodontia": 2,
    "Erinaceidae": 1,
    "Lagomorph": 6,
    "Macropod": 1,
    "Perissodactyla": 4,
    "Reptile": 8,
    "Scandentia": 3,
    "Soricomorph": 1,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def clean(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip()
    return out.mask(out.eq(""))


def parse_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)

    values = (
        series.astype("string")
        .str.strip()
        .str.lower()
    )

    out = values.map(
        {
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        }
    )

    if out.isna().any():
        raise ValueError(
            "Could not parse fasta_match as boolean."
        )

    return out.astype(bool)


def fasta_ids(path: Path) -> set[str]:
    ids = set()

    with path.open() as f:
        for line in f:
            if not line.startswith(">"):
                continue

            token = line[1:].strip().split()[0]

            if "|" in token:
                parts = [
                    x for x in token.split("|")
                    if x
                ]

                token = parts[-1]

            ids.add(token)

    return ids


def same(
    a: pd.Series,
    b: pd.Series,
) -> bool:
    return (
        clean(a)
        .fillna("<NA>")
        .equals(
            clean(b).fillna("<NA>")
        )
    )


def partition(
    row: pd.Series,
) -> str:
    if pd.isna(row["reservoir"]):
        return "excluded_missing_reservoir"

    role = row["original_model_role"]

    if role == "primary_training":
        return "development_in_scope"

    if role == "rare_host_prediction":
        return "locked_open_set_test"

    if (
        role == "orphan_prediction"
        and row["reservoir"] == "Orphan"
    ):
        return "orphan_application"

    raise ValueError(
        "Unexpected role/label for "
        f"{row['genbank_accession']}: "
        f"{role!r}, "
        f"{row['reservoir']!r}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Explicitly overwrite an "
            "existing study lock."
        ),
    )

    args = parser.parse_args()

    for path in (
        ORIGINAL,
        INVENTORY,
        TAXONOMY,
        FASTA,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    if (
        MANIFEST.exists()
        or LOCK.exists()
    ) and not args.force:
        raise FileExistsError(
            "Open-set study is already locked. "
            "Use --force only if intentionally "
            "redefining the study."
        )

    # Read the original Babayan reservoir labels.
    original = pd.read_csv(
        ORIGINAL,
        usecols=[
            "Virus name",
            "Genbank accession",
            "Viral group",
            "Reservoir",
        ],
        low_memory=False,
    ).rename(
        columns={
            "Virus name":
                "virus_name_original",
            "Genbank accession":
                "genbank_accession_original",
            "Viral group":
                "viral_group_original",
            "Reservoir":
                "reservoir_original",
        }
    )

    original.insert(
        0,
        "original_row",
        range(
            1,
            len(original) + 1,
        ),
    )

    inventory = pd.read_csv(
        INVENTORY
    )

    if (
        len(original) != 536
        or len(inventory) != 536
    ):
        raise ValueError(
            "Expected exactly 536 "
            "original viruses."
        )

    if (
        inventory[
            "original_row"
        ].duplicated().any()
        or inventory[
            "genbank_accession"
        ].duplicated().any()
    ):
        raise ValueError(
            "Original inventory contains "
            "duplicate identifiers."
        )

    for column in [
        "virus_name",
        "genbank_accession",
        "accession_without_version",
        "viral_group",
        "reservoir",
        "original_model_role",
    ]:
        inventory[column] = clean(
            inventory[column]
        )

    inventory[
        "fasta_match"
    ] = parse_bool(
        inventory["fasta_match"]
    )

    df = inventory.merge(
        original,
        on="original_row",
        validate="one_to_one",
    )

    comparisons = [
        (
            "virus_name",
            "virus_name_original",
        ),
        (
            "genbank_accession",
            "genbank_accession_original",
        ),
        (
            "viral_group",
            "viral_group_original",
        ),
        (
            "reservoir",
            "reservoir_original",
        ),
    ]

    for left, right in comparisons:
        if not same(
            df[left],
            df[right],
        ):
            raise ValueError(
                "Inventory disagrees "
                "with original data for "
                f"{left}."
            )

    df = df.drop(
        columns=[
            right
            for _, right
            in comparisons
        ]
    )

    # Attach finalized modern ICTV taxonomy.
    taxonomy = pd.read_csv(
        TAXONOMY
    )

    needed = [
        "original_row",
        "genbank_accession",
        "modern_ictv_family",
        "modern_ictv_genus",
        "modern_ictv_species",
        "match_method",
        "confidence",
        "status",
    ]

    missing = (
        set(needed)
        - set(taxonomy.columns)
    )

    if missing:
        raise ValueError(
            "Final taxonomy is missing: "
            f"{sorted(missing)}"
        )

    if taxonomy[
        "original_row"
    ].duplicated().any():
        raise ValueError(
            "Final taxonomy contains "
            "duplicate original rows."
        )

    taxonomy = (
        taxonomy[
            needed
        ]
        .rename(
            columns={
                "match_method":
                    "taxonomy_match_method",
                "confidence":
                    "taxonomy_confidence",
                "status":
                    "taxonomy_status",
            }
        )
    )

    df = df.merge(
        taxonomy,
        on=[
            "original_row",
            "genbank_accession",
        ],
        how="left",
        validate="one_to_one",
    )

    # Verify sequence availability directly.
    ids = fasta_ids(
        FASTA
    )

    df[
        "sequence_available"
    ] = df[
        "genbank_accession"
    ].isin(ids)

    if not df[
        "sequence_available"
    ].equals(
        df["fasta_match"]
    ):
        raise ValueError(
            "FASTA availability disagrees "
            "with original inventory."
        )

    # Freeze each virus to one study use.
    df[
        "study_partition"
    ] = df.apply(
        partition,
        axis=1,
    )

    df[
        "is_in_scope_reservoir"
    ] = df[
        "reservoir"
    ].isin(MODELED)

    df[
        "locked_for_open_set_test"
    ] = df[
        "study_partition"
    ].eq(
        "locked_open_set_test"
    )

    df[
        "open_set_evaluation_label"
    ] = df[
        "study_partition"
    ].map(
        {
            "development_in_scope":
                "in_scope_known",
            "locked_open_set_test":
                "out_of_scope_known",
            "orphan_application":
                "reservoir_unknown",
            "excluded_missing_reservoir":
                "missing_label",
        }
    )

    counts = (
        df[
            "study_partition"
        ]
        .value_counts()
        .to_dict()
    )

    if counts != EXPECTED_PARTITIONS:
        raise ValueError(
            "Partition counts changed. "
            f"Expected "
            f"{EXPECTED_PARTITIONS}; "
            f"got {counts}"
        )

    development = df[
        df[
            "study_partition"
        ]
        == "development_in_scope"
    ]

    rare = df[
        df[
            "study_partition"
        ]
        == "locked_open_set_test"
    ]

    orphan = df[
        df[
            "study_partition"
        ]
        == "orphan_application"
    ]

    excluded = df[
        df[
            "study_partition"
        ]
        == "excluded_missing_reservoir"
    ]

    if (
        sorted(
            development[
                "reservoir"
            ].unique()
        )
        != MODELED
    ):
        raise ValueError(
            "The 437-virus development "
            "label space changed."
        )

    if not development[
        "is_in_scope_reservoir"
    ].all():
        raise ValueError(
            "Development set contains an "
            "out-of-scope reservoir."
        )

    rare_counts = (
        rare[
            "reservoir"
        ]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    if rare_counts != EXPECTED_RARE:
        raise ValueError(
            "Rare-host composition changed. "
            f"Expected {EXPECTED_RARE}; "
            f"got {rare_counts}"
        )

    if rare[
        "is_in_scope_reservoir"
    ].any():
        raise ValueError(
            "Locked rare-host set overlaps "
            "the 11 modeled classes."
        )

    if set(
        orphan[
            "reservoir"
        ].unique()
    ) != {"Orphan"}:
        raise ValueError(
            "Orphan application set "
            "contains a known reservoir."
        )

    if excluded[
        "reservoir"
    ].notna().any():
        raise ValueError(
            "Missing-label exclusion set "
            "contains a reservoir label."
        )

    manifest = (
        df[
            [
                "original_row",
                "virus_name",
                "genbank_accession",
                "accession_without_version",
                "viral_group",
                "reservoir",
                "original_model_role",
                "study_partition",
                "open_set_evaluation_label",
                "is_in_scope_reservoir",
                "locked_for_open_set_test",
                "sequence_available",
                "modern_ictv_family",
                "modern_ictv_genus",
                "modern_ictv_species",
                "taxonomy_match_method",
                "taxonomy_confidence",
                "taxonomy_status",
            ]
        ]
        .sort_values(
            "original_row"
        )
    )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        MANIFEST,
        index=False,
    )

    lock = {
        "schema_version": 1,
        "lock_status":
            (
                "frozen_before_open_set_"
                "method_development"
            ),
        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "manifest_sha256":
            sha256(MANIFEST),
        "script_sha256":
            sha256(
                Path(
                    __file__
                ).resolve()
            ),
        "source_sha256": {
            str(
                ORIGINAL.relative_to(
                    ROOT
                )
            ):
                sha256(ORIGINAL),
            str(
                INVENTORY.relative_to(
                    ROOT
                )
            ):
                sha256(INVENTORY),
            str(
                TAXONOMY.relative_to(
                    ROOT
                )
            ):
                sha256(TAXONOMY),
            str(
                FASTA.relative_to(
                    ROOT
                )
            ):
                sha256(FASTA),
        },
        "partition_counts":
            EXPECTED_PARTITIONS,
        "modeled_reservoir_classes":
            MODELED,
        "locked_rare_reservoir_counts":
            EXPECTED_RARE,
        "study_policy": {
            "development_in_scope":
                (
                    "May be used for "
                    "feature/model/"
                    "hyperparameter/"
                    "threshold development."
                ),
            "locked_open_set_test":
                (
                    "Must not be used for "
                    "feature/model/"
                    "hyperparameter/"
                    "threshold selection; "
                    "evaluate only after "
                    "the open-set method "
                    "is frozen."
                ),
            "orphan_application":
                (
                    "Unknown truth; "
                    "post-freeze hypothesis "
                    "generation only."
                ),
            "excluded_missing_reservoir":
                (
                    "Excluded from "
                    "reservoir modeling."
                ),
        },
    }

    LOCK.write_text(
        json.dumps(
            lock,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "Open-set study manifest locked."
    )

    print()

    print(
        df[
            "study_partition"
        ]
        .value_counts()
        .reindex(
            EXPECTED_PARTITIONS
        )
        .to_string()
    )

    print()

    print(
        "Locked rare-reservoir "
        "composition:"
    )

    print(
        rare[
            "reservoir"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()

    print(
        "Manifest SHA-256: "
        f"{lock['manifest_sha256']}"
    )

    print(
        "Saved: data/metadata/modeling/"
        "reservoir_open_set_study_manifest.csv"
    )

    print(
        "Saved: data/metadata/modeling/"
        "reservoir_open_set_study_lock.json"
    )


if __name__ == "__main__":
    main()
