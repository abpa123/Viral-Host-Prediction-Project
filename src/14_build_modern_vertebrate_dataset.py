#!/usr/bin/env python3
"""Build a current ICTV vertebrate-virus manifest and genomic feature table"""

import argparse
import csv
import math
import re
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord
from openpyxl import load_workbook

from genomic_bias_features import calculate_all_bias_features


VMR = Path("data/raw/VMR_MSL41.v1.20260729.xlsx")
MANIFEST = Path("data/metadata/modern/modern_vertebrate_accession_manifest.csv")
GENBANK = Path("data/raw/modern_vertebrate_genbank_records.gb")
FEATURES = Path("data/processed/modern_vertebrate_features.csv")
EXCLUSIONS = Path("data/metadata/modern/modern_vertebrate_dataset_exclusions.csv")
SUMMARY = Path("data/metadata/modern/modern_vertebrate_dataset_summary.csv")
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
MODEL_COMPATIBLE_GENOME_TYPES = {
    "ssRNA(+)",
    "ssRNA(-)",
    "ssRNA(+/-)",
    "ssRNA(-); ssRNA(+/-)",
}
ACCESSION_PATTERN = re.compile(
    r"(?<![A-Z0-9_])(?:[A-Z]{1,6}_)?[A-Z]{0,4}\d{5,10}(?:\.\d+)?"
    r"(?![A-Z0-9_])"
)
MANIFEST_FIELDS = [
    "ictv_id",
    "ictv_species",
    "realm",
    "order",
    "family",
    "genus",
    "virus_name",
    "host_source",
    "genome_coverage",
    "genome_type",
    "isolate_id",
    "vmr_accession_field",
    "accession",
    "segment_index",
    "segment_count",
    "selection_reason",
    "vmr_release",
    "retrieval_date",
    "ncbi_accession_version",
    "ncbi_taxid",
    "ncbi_description",
    "sequence_length",
    "molecule_type",
    "topology",
    "cds_count_raw",
    "cds_count_used",
    "duplicate_cds_removed",
    "translation_tables",
    "ambiguous_cds_nucleotides",
    "validation_status",
    "exclusion_reason",
]


def text(value: object) -> str:
    return "" if value is None else str(value).strip()


def batches(values: list[str], size: int) -> list[list[str]]:
    return [values[index:index + size] for index in range(0, len(values), size)]


def extract_accessions(value: str) -> list[str]:
    accessions = ACCESSION_PATTERN.findall(value.upper())
    if not accessions:
        raise ValueError(f"No accession found in VMR value: {value!r}")
    return accessions


def build_manifest(vmr_path: Path, output_path: Path) -> list[dict[str, object]]:
    worksheet = load_workbook(
        vmr_path,
        read_only=True,
        data_only=True,
    )["VMR MSL41"]
    values = worksheet.iter_rows(values_only=True)
    header = next(values)
    columns = {text(name): index for index, name in enumerate(header)}

    manifest: list[dict[str, object]] = []
    species_ids: set[str] = set()
    accession_ids: set[str] = set()
    retrieval_date = date.today().isoformat()

    for row in values:
        if text(row[columns["Exemplar or additional isolate"]]) != "E":
            continue

        host_source = text(row[columns["Host source"]])
        genome_coverage = text(row[columns["Genome coverage"]])
        accession_field = text(row[columns["Virus GENBANK accession"]])
        host_categories = {
            category.strip().lower()
            for category in host_source.split(",")
        }
        if "vertebrates" not in host_categories:
            continue
        if "(s)" in host_source.lower():
            continue
        if genome_coverage not in {"Complete genome", "Coding-complete genome"}:
            continue
        if not accession_field:
            continue

        ictv_id = text(row[columns["ICTV_ID"]])
        if not ictv_id or ictv_id in species_ids:
            raise ValueError(f"Expected one unique exemplar row for {ictv_id!r}")
        species_ids.add(ictv_id)

        accessions = extract_accessions(accession_field)
        for segment_index, accession in enumerate(accessions, start=1):
            accession_root = accession.split(".", 1)[0]
            if accession_root in accession_ids:
                raise ValueError(f"Duplicate selected accession: {accession_root}")
            accession_ids.add(accession_root)
            manifest.append(
                {
                    "ictv_id": ictv_id,
                    "ictv_species": text(row[columns["Species"]]),
                    "realm": text(row[columns["Realm"]]),
                    "order": text(row[columns["Order"]]),
                    "family": text(row[columns["Family"]]),
                    "genus": text(row[columns["Genus"]]),
                    "virus_name": text(row[columns["Virus name(s)"]]),
                    "host_source": host_source,
                    "genome_coverage": genome_coverage,
                    "genome_type": text(row[columns["Genome"]]),
                    "isolate_id": text(row[columns["Isolate ID"]]),
                    "vmr_accession_field": accession_field,
                    "accession": accession_root,
                    "segment_index": segment_index,
                    "segment_count": len(accessions),
                    "selection_reason": (
                        "Current ICTV MSL41 exemplar; vertebrate host source; "
                        "complete or coding-complete genome; explicit accession"
                    ),
                    "vmr_release": "MSL41.v1.20260729",
                    "retrieval_date": retrieval_date,
                    **{field: "" for field in MANIFEST_FIELDS[18:]},
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_rows(output_path, MANIFEST_FIELDS, manifest)
    print(
        f"Manifest: {len(species_ids)} species, "
        f"{len(manifest)} unique accessions"
    )
    return manifest


def write_rows(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, object]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def download_genbank(
    manifest: list[dict[str, object]],
    output_path: Path,
    batch_size: int,
) -> None:
    accessions = [str(row["accession"]) for row in manifest]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_suffix(output_path.suffix + ".part")

    with partial_path.open("w", encoding="utf-8") as output:
        accession_batches = batches(accessions, batch_size)
        for index, accession_batch in enumerate(accession_batches, start=1):
            query = urllib.parse.urlencode(
                {
                    "db": "nuccore",
                    "id": ",".join(accession_batch),
                    "rettype": "gbwithparts",
                    "retmode": "text",
                    "tool": "ViralHostPredictionProject",
                }
            )
            request = urllib.request.Request(
                f"{EFETCH}?{query}",
                headers={"User-Agent": "ViralHostPredictionProject/1.0"},
            )
            for attempt in range(1, 4):
                try:
                    with urllib.request.urlopen(request, timeout=180) as response:
                        response_text = response.read().decode("utf-8")
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(attempt * 2)
            if "LOCUS" in response_text:
                output.write(response_text)
                if not response_text.endswith("\n"):
                    output.write("\n")
            print(f"Downloaded batch {index}/{len(accession_batches)}")
            time.sleep(0.4)

    partial_path.replace(output_path)
    print(f"Created {output_path}")


def source_taxid(record: SeqRecord) -> str:
    for feature in record.features:
        if feature.type != "source":
            continue
        for cross_reference in feature.qualifiers.get("db_xref", []):
            if cross_reference.startswith("taxon:"):
                return cross_reference.removeprefix("taxon:")
    return ""


def validated_cds(
    record: SeqRecord,
) -> tuple[list[str], dict[str, object], str]:
    coding_sequences: list[str] = []
    seen: set[tuple[str, int, int, str]] = set()
    translation_tables: set[int] = set()
    duplicate_count = 0
    ambiguous_count = 0
    raw_count = 0

    for feature in record.features:
        if feature.type != "CDS":
            continue
        raw_count += 1
        codon_start = int(feature.qualifiers.get("codon_start", ["1"])[0])
        translation_table = int(feature.qualifiers.get("transl_table", ["1"])[0])
        translation_tables.add(translation_table)
        sequence = str(feature.extract(record.seq)).upper().replace("U", "T")
        sequence = sequence[codon_start - 1:]
        key = (str(feature.location), codon_start, translation_table, sequence)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        ambiguous_count += sum(base not in "ACGT" for base in sequence)
        coding_sequences.append(sequence)

    statistics = {
        "cds_count_raw": raw_count,
        "cds_count_used": len(coding_sequences),
        "duplicate_cds_removed": duplicate_count,
        "translation_tables": ";".join(map(str, sorted(translation_tables))),
        "ambiguous_cds_nucleotides": ambiguous_count,
    }
    if not coding_sequences:
        return coding_sequences, statistics, "no_annotated_cds"
    if translation_tables - {1}:
        return coding_sequences, statistics, "nonstandard_translation_table"
    if ambiguous_count:
        return coding_sequences, statistics, "ambiguous_cds_nucleotides"
    return coding_sequences, statistics, ""


def enrich_manifest_and_generate_features(
    manifest: list[dict[str, str]],
    manifest_path: Path,
    genbank_path: Path,
    feature_path: Path,
    exclusion_path: Path,
    summary_path: Path,
) -> None:
    records: dict[str, SeqRecord] = {}
    duplicate_roots: set[str] = set()
    for record in SeqIO.parse(genbank_path, "genbank"):
        root = record.id.split(".", 1)[0]
        if root in records:
            duplicate_roots.add(root)
        records[root] = record
    if duplicate_roots:
        raise ValueError(f"Duplicate GenBank accession roots: {sorted(duplicate_roots)}")

    cds_by_accession: dict[str, list[str]] = {}
    enriched: list[dict[str, object]] = []
    for row in manifest:
        output_row: dict[str, object] = dict(row)
        if row["genome_type"] not in MODEL_COMPATIBLE_GENOME_TYPES:
            output_row["validation_status"] = "excluded"
            output_row["exclusion_reason"] = (
                f"out_of_babayan_model_scope_genome_type:{row['genome_type']}"
            )
            enriched.append(output_row)
            continue
        accession = row["accession"]
        record = records.get(accession)
        if record is None:
            output_row["validation_status"] = "excluded"
            output_row["exclusion_reason"] = "not_returned_by_ncbi"
            enriched.append(output_row)
            continue

        coding_sequences, cds_statistics, exclusion_reason = validated_cds(record)
        output_row.update(
            {
                "ncbi_accession_version": record.id,
                "ncbi_taxid": source_taxid(record),
                "ncbi_description": record.description,
                "sequence_length": len(record.seq),
                "molecule_type": text(record.annotations.get("molecule_type")),
                "topology": text(record.annotations.get("topology")),
                **cds_statistics,
                "validation_status": "excluded" if exclusion_reason else "included",
                "exclusion_reason": exclusion_reason,
            }
        )
        if not exclusion_reason:
            cds_by_accession[accession] = coding_sequences
        enriched.append(output_row)

    write_rows(manifest_path, MANIFEST_FIELDS, enriched)
    species_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in enriched:
        species_rows[str(row["ictv_id"])].append(row)

    feature_path.parent.mkdir(parents=True, exist_ok=True)
    exclusions: list[dict[str, object]] = []
    included_species = 0
    included_accessions = 0
    feature_names: list[str] | None = None
    metadata_fields = [
        "ictv_id",
        "ictv_species",
        "family",
        "genus",
        "virus_name",
        "host_source",
        "genome_coverage",
        "genome_type",
        "selected_accessions",
        "ncbi_accession_versions",
        "segment_count",
        "cds_count",
        "coding_nt",
        "retrieval_date",
        "selection_reason",
        "reservoir_label",
        "vector_borne_label",
        "vector_label",
    ]

    with feature_path.open("w", newline="", encoding="utf-8") as handle:
        writer: csv.DictWriter | None = None
        for species_index, (ictv_id, rows) in enumerate(species_rows.items(), start=1):
            failed = [row for row in rows if row["validation_status"] != "included"]
            if failed:
                exclusions.append(
                    {
                        "ictv_id": ictv_id,
                        "ictv_species": rows[0]["ictv_species"],
                        "selected_accessions": ";".join(
                            str(row["accession"]) for row in rows
                        ),
                        "exclusion_reason": ";".join(
                            sorted({str(row["exclusion_reason"]) for row in failed})
                        ),
                    }
                )
                continue

            coding_sequences = [
                sequence
                for row in rows
                for sequence in cds_by_accession[str(row["accession"])]
            ]
            try:
                features = calculate_all_bias_features(coding_sequences)
            except (ValueError, ZeroDivisionError) as error:
                exclusions.append(
                    {
                        "ictv_id": ictv_id,
                        "ictv_species": rows[0]["ictv_species"],
                        "selected_accessions": ";".join(
                            str(row["accession"]) for row in rows
                        ),
                        "exclusion_reason": f"feature_calculation_error:{error}",
                    }
                )
                continue
            if any(not math.isfinite(value) for value in features.values()):
                exclusions.append(
                    {
                        "ictv_id": ictv_id,
                        "ictv_species": rows[0]["ictv_species"],
                        "selected_accessions": ";".join(
                            str(row["accession"]) for row in rows
                        ),
                        "exclusion_reason": "nonfinite_feature_value",
                    }
                )
                continue

            if feature_names is None:
                feature_names = list(features)
                writer = csv.DictWriter(
                    handle,
                    fieldnames=metadata_fields + feature_names,
                    lineterminator="\n",
                )
                writer.writeheader()
            elif list(features) != feature_names:
                raise ValueError(f"Feature schema changed for {ictv_id}")

            first = rows[0]
            output = {
                "ictv_id": ictv_id,
                "ictv_species": first["ictv_species"],
                "family": first["family"],
                "genus": first["genus"],
                "virus_name": first["virus_name"],
                "host_source": first["host_source"],
                "genome_coverage": first["genome_coverage"],
                "genome_type": first["genome_type"],
                "selected_accessions": ";".join(str(row["accession"]) for row in rows),
                "ncbi_accession_versions": ";".join(
                    str(row["ncbi_accession_version"]) for row in rows
                ),
                "segment_count": len(rows),
                "cds_count": sum(int(row["cds_count_used"]) for row in rows),
                "coding_nt": sum(len(sequence) for sequence in coding_sequences),
                "retrieval_date": first["retrieval_date"],
                "selection_reason": (
                    f"{first['selection_reason']}; genome type represented in "
                    "the original Babayan ssRNA training data"
                ),
                "reservoir_label": "",
                "vector_borne_label": "",
                "vector_label": "",
                **features,
            }
            assert writer is not None
            writer.writerow(output)
            included_species += 1
            included_accessions += len(rows)
            if species_index % 250 == 0:
                print(f"Processed {species_index}/{len(species_rows)} species")

    write_rows(
        exclusion_path,
        ["ictv_id", "ictv_species", "selected_accessions", "exclusion_reason"],
        exclusions,
    )
    summary_rows = [
        {"measure": "model_scope", "value": "single_stranded_RNA"},
        {"measure": "selected_species", "value": len(species_rows)},
        {"measure": "selected_accessions", "value": len(manifest)},
        {"measure": "ncbi_records_returned", "value": len(records)},
        {
            "measure": "scope_eligible_species",
            "value": sum(
                rows[0]["genome_type"] in MODEL_COMPATIBLE_GENOME_TYPES
                for rows in species_rows.values()
            ),
        },
        {
            "measure": "scope_excluded_species",
            "value": sum(
                rows[0]["genome_type"] not in MODEL_COMPATIBLE_GENOME_TYPES
                for rows in species_rows.values()
            ),
        },
        {"measure": "included_species", "value": included_species},
        {"measure": "included_accessions", "value": included_accessions},
        {"measure": "excluded_species", "value": len(exclusions)},
        {"measure": "feature_count", "value": len(feature_names or [])},
    ]
    write_rows(summary_path, ["measure", "value"], summary_rows)
    print(
        f"Features: {included_species} species included, "
        f"{len(exclusions)} excluded"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("manifest", "download", "features", "all"),
        default="all",
    )
    parser.add_argument("--vmr", type=Path, default=VMR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--genbank", type=Path, default=GENBANK)
    parser.add_argument("--features", type=Path, default=FEATURES)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    if args.stage in {"manifest", "all"}:
        manifest = build_manifest(args.vmr, args.manifest)
    else:
        manifest = read_manifest(args.manifest)
    if args.stage in {"download", "all"}:
        download_genbank(manifest, args.genbank, args.batch_size)
    if args.stage in {"features", "all"}:
        enrich_manifest_and_generate_features(
            manifest,
            args.manifest,
            args.genbank,
            args.features,
            EXCLUSIONS,
            SUMMARY,
        )


if __name__ == "__main__":
    main()
