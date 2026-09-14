#!/usr/bin/env python3
"""Build an audited protein inventory for the Babayan reservoir benchmark."""

from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq


PROJECT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

GENBANK = (
    PROJECT
    / "data/raw/original_genbank_records.gb"
)

OUTPUT_FASTA = (
    PROJECT
    / "data/processed/modeling/babayan_proteins.fasta"
)

OUTPUT_INVENTORY = (
    PROJECT
    / "data/metadata/modeling/babayan_protein_inventory.csv"
)

OUTPUT_SUMMARY = (
    PROJECT
    / "data/metadata/modeling/babayan_protein_summary.csv"
)

# Amino-acid symbols supported by ESM-style protein alphabets.
ESM_ALLOWED_AA = set("ACDEFGHIKLMNPQRSTVWYBXZUO")

# ESM-2 models have a finite sequence window. We do not truncate here;
# this simply identifies proteins that will need chunking later.
ESM_MAX_RESIDUES = 1022


def base_accession(value):
    """Return accession without the version suffix."""
    return str(value).strip().split(".")[0]


def first_qualifier(feature, name, default=""):
    values = feature.qualifiers.get(name, [])

    if not values:
        return default

    return str(values[0]).strip()


def record_keys(record):
    """Return accession-like identifiers that may refer to this record."""
    keys = {
        str(record.id).strip(),
        str(record.name).strip(),
        base_accession(record.id),
        base_accession(record.name),
    }

    accession = record.annotations.get("accessions", [])

    for value in accession:
        keys.add(str(value).strip())
        keys.add(base_accession(value))

    return {key for key in keys if key}


def build_record_index(path):
    records = list(SeqIO.parse(path, "genbank"))

    index = {}

    for record in records:
        for key in record_keys(record):
            existing = index.get(key)

            if existing is not None and existing.id != record.id:
                raise ValueError(
                    f"Ambiguous GenBank identifier {key}: "
                    f"{existing.id} and {record.id}"
                )

            index[key] = record

    return records, index


def find_record(index, accession):
    accession = str(accession).strip()

    candidates = [
        accession,
        base_accession(accession),
    ]

    for candidate in candidates:
        if candidate in index:
            return index[candidate]

    return None


def get_segment(record):
    for feature in record.features:
        if feature.type != "source":
            continue

        return first_qualifier(
            feature,
            "segment",
            "",
        )

    return ""


def normalize_protein(sequence):
    sequence = (
        str(sequence)
        .replace(" ", "")
        .replace("\n", "")
        .replace("\r", "")
        .upper()
    )

    # A terminal stop is not an amino acid and should not be passed
    # to ESM. Internal stops are kept and flagged as invalid.
    if sequence.endswith("*"):
        sequence = sequence[:-1]

    return sequence


def translate_cds(feature, record):
    """
    Translate an annotated CDS when NCBI does not provide /translation.

    feature.extract() correctly handles reverse strands and joined CDSs.
    """
    nucleotide = str(
        feature.extract(record.seq)
    ).upper().replace("U", "T")

    codon_start = int(
        first_qualifier(
            feature,
            "codon_start",
            "1",
        )
    )

    nucleotide = nucleotide[
        codon_start - 1 :
    ]

    remainder = len(nucleotide) % 3
    trimmed_bases = 0

    if remainder:
        trimmed_bases = remainder
        nucleotide = nucleotide[:-remainder]

    if not nucleotide:
        return "", trimmed_bases

    translation_table = int(
        first_qualifier(
            feature,
            "transl_table",
            "1",
        )
    )

    protein = str(
        Seq(nucleotide).translate(
            table=translation_table,
            to_stop=False,
        )
    )

    return normalize_protein(protein), trimmed_bases


def write_fasta(records, path):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open("w", encoding="utf-8") as handle:
        for protein_id, sequence in records:
            handle.write(f">{protein_id}\n")

            for start in range(
                0,
                len(sequence),
                80,
            ):
                handle.write(
                    sequence[start : start + 80]
                    + "\n"
                )


def main():
    for path in (BENCHMARK, GENBANK):
        if not path.exists():
            raise FileNotFoundError(path)

    benchmark = pd.read_csv(BENCHMARK)

    required_columns = {
        "original_row",
        "virus_name",
        "genbank_accession",
        "reservoir",
    }

    missing_columns = (
        required_columns
        - set(benchmark.columns)
    )

    if missing_columns:
        raise ValueError(
            "Benchmark missing columns: "
            + ", ".join(
                sorted(missing_columns)
            )
        )

    records, record_index = (
        build_record_index(GENBANK)
    )

    inventory_rows = []
    summary_rows = []
    fasta_records = []

    matched_records = 0

    for virus in benchmark.itertuples(
        index=False
    ):
        accession = str(
            virus.genbank_accession
        ).strip()

        record = find_record(
            record_index,
            accession,
        )

        if record is None:
            summary_rows.append(
                {
                    "original_row":
                        virus.original_row,
                    "virus_name":
                        virus.virus_name,
                    "genbank_accession":
                        accession,
                    "reservoir":
                        virus.reservoir,
                    "genbank_record_id":
                        "",
                    "segment":
                        "",
                    "n_cds":
                        0,
                    "n_usable_proteins":
                        0,
                    "total_usable_aa":
                        0,
                    "has_usable_protein":
                        False,
                    "used_fallback_translation":
                        False,
                    "has_internal_stop":
                        False,
                    "has_unsupported_aa":
                        False,
                    "n_long_proteins":
                        0,
                }
            )

            continue

        matched_records += 1

        segment = get_segment(record)

        cds_features = [
            feature
            for feature in record.features
            if feature.type == "CDS"
        ]

        virus_inventory = []

        for cds_index, feature in enumerate(
            cds_features,
            start=1,
        ):
            qualifiers = feature.qualifiers

            is_pseudo = (
                "pseudo" in qualifiers
                or "pseudogene" in qualifiers
            )

            annotated_translation = (
                first_qualifier(
                    feature,
                    "translation",
                    "",
                )
            )

            trimmed_bases = 0

            if annotated_translation:
                protein = normalize_protein(
                    annotated_translation
                )
                translation_source = (
                    "ncbi_translation"
                )
            elif not is_pseudo:
                protein, trimmed_bases = (
                    translate_cds(
                        feature,
                        record,
                    )
                )
                translation_source = (
                    "translated_from_cds"
                )
            else:
                protein = ""
                translation_source = (
                    "none_pseudo"
                )

            internal_stop = (
                "*" in protein
            )

            unsupported = sorted(
                set(protein)
                - ESM_ALLOWED_AA
                - {"*"}
            )

            usable = (
                bool(protein)
                and not is_pseudo
                and not internal_stop
                and not unsupported
            )

            protein_key = (
                f"{accession}"
                f"__cds{cds_index:03d}"
            )

            protein_id = first_qualifier(
                feature,
                "protein_id",
                "",
            )

            gene = first_qualifier(
                feature,
                "gene",
                "",
            )

            product = first_qualifier(
                feature,
                "product",
                "",
            )

            row = {
                "original_row":
                    virus.original_row,
                "virus_name":
                    virus.virus_name,
                "genbank_accession":
                    accession,
                "reservoir":
                    virus.reservoir,
                "genbank_record_id":
                    record.id,
                "segment":
                    segment,
                "cds_index":
                    cds_index,
                "protein_key":
                    protein_key,
                "protein_id":
                    protein_id,
                "gene":
                    gene,
                "product":
                    product,
                "cds_location":
                    str(feature.location),
                "codon_start":
                    first_qualifier(
                        feature,
                        "codon_start",
                        "1",
                    ),
                "translation_table":
                    first_qualifier(
                        feature,
                        "transl_table",
                        "1",
                    ),
                "translation_source":
                    translation_source,
                "trimmed_nt_bases":
                    trimmed_bases,
                "is_pseudo":
                    is_pseudo,
                "aa_length":
                    len(protein),
                "internal_stop":
                    internal_stop,
                "unsupported_aa":
                    "".join(unsupported),
                "needs_esm_chunking":
                    len(protein)
                    > ESM_MAX_RESIDUES,
                "include_in_esm":
                    usable,
            }

            virus_inventory.append(row)
            inventory_rows.append(row)

            if usable:
                fasta_records.append(
                    (
                        protein_key,
                        protein,
                    )
                )

        usable_rows = [
            row
            for row in virus_inventory
            if row["include_in_esm"]
        ]

        summary_rows.append(
            {
                "original_row":
                    virus.original_row,
                "virus_name":
                    virus.virus_name,
                "genbank_accession":
                    accession,
                "reservoir":
                    virus.reservoir,
                "genbank_record_id":
                    record.id,
                "segment":
                    segment,
                "n_cds":
                    len(cds_features),
                "n_usable_proteins":
                    len(usable_rows),
                "total_usable_aa":
                    sum(
                        row["aa_length"]
                        for row in usable_rows
                    ),
                "has_usable_protein":
                    bool(usable_rows),
                "used_fallback_translation":
                    any(
                        row[
                            "translation_source"
                        ]
                        == "translated_from_cds"
                        for row
                        in virus_inventory
                    ),
                "has_internal_stop":
                    any(
                        row["internal_stop"]
                        for row
                        in virus_inventory
                    ),
                "has_unsupported_aa":
                    any(
                        bool(
                            row[
                                "unsupported_aa"
                            ]
                        )
                        for row
                        in virus_inventory
                    ),
                "n_long_proteins":
                    sum(
                        row[
                            "needs_esm_chunking"
                        ]
                        for row
                        in usable_rows
                    ),
            }
        )

    inventory = pd.DataFrame(
        inventory_rows
    )

    summary = pd.DataFrame(
        summary_rows
    )

    OUTPUT_INVENTORY.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    inventory.to_csv(
        OUTPUT_INVENTORY,
        index=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    write_fasta(
        fasta_records,
        OUTPUT_FASTA,
    )

    usable_viruses = int(
        summary[
            "has_usable_protein"
        ].sum()
    )

    fallback_proteins = int(
        (
            inventory[
                "translation_source"
            ]
            == "translated_from_cds"
        ).sum()
    )

    ncbi_translations = int(
        (
            inventory[
                "translation_source"
            ]
            == "ncbi_translation"
        ).sum()
    )

    long_proteins = int(
        inventory[
            "needs_esm_chunking"
        ].sum()
    )

    print("Protein inventory built.")
    print(
        f"Benchmark viruses: "
        f"{len(benchmark)}"
    )
    print(
        f"GenBank records matched: "
        f"{matched_records}/{len(benchmark)}"
    )
    print(
        f"Annotated CDS features: "
        f"{len(inventory)}"
    )
    print(
        f"Usable proteins: "
        f"{len(fasta_records)}"
    )
    print(
        f"Viruses with usable protein: "
        f"{usable_viruses}/{len(benchmark)}"
    )
    print(
        f"NCBI protein translations used: "
        f"{ncbi_translations}"
    )
    print(
        f"Fallback CDS translations used: "
        f"{fallback_proteins}"
    )
    print(
        f"Proteins needing ESM chunking: "
        f"{long_proteins}"
    )

    problem_viruses = summary[
        ~summary[
            "has_usable_protein"
        ]
    ]

    if not problem_viruses.empty:
        print()
        print(
            "Viruses without a usable protein:"
        )

        for accession in (
            problem_viruses[
                "genbank_accession"
            ]
        ):
            print(f"  {accession}")

    print()
    print(
        "Saved: "
        f"{OUTPUT_INVENTORY.relative_to(PROJECT)}"
    )
    print(
        "Saved: "
        f"{OUTPUT_SUMMARY.relative_to(PROJECT)}"
    )
    print(
        "Saved: "
        f"{OUTPUT_FASTA.relative_to(PROJECT)}"
    )


if __name__ == "__main__":
    main()
