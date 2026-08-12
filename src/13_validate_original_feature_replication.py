#!/usr/bin/env python3
"""Recalculate and compare all original Babayan genomic-bias features"""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from Bio import SeqIO

from genbank_cds import extract_cds_sequences
from genomic_bias_features import calculate_all_bias_features


ORIGINAL = Path("data/original/BabayanEtAl_VirusData.csv")
GENBANK = Path("data/raw/original_genbank_records.gb")
RECALCULATED = Path("data/processed/original_features_recalculated.csv")
BY_RECORD = Path("data/metadata/original/original_feature_replication_by_record.csv")
SUMMARY = Path("data/metadata/original/original_feature_replication_summary.csv")
SENTINELS = {-9999.0, -10000.0}


def feature_class(index: int) -> str:
    if index < 16:
        return "dinucleotide_all_positions"
    if index < 32:
        return "dinucleotide_bridge"
    if index < 48:
        return "dinucleotide_nonbridge"
    if index < 4144:
        return "codon_pair"
    if index < 4165:
        return "amino_acid"
    return "codon"


def parse_number(value: str) -> float:
    if value.strip() == "":
        return float("nan")
    return float(value)


def correlation(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    x_mean = mean(xs)
    y_mean = mean(ys)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    x_ss = sum((x - x_mean) ** 2 for x in xs)
    y_ss = sum((y - y_mean) ** 2 for y in ys)
    denominator = math.sqrt(x_ss * y_ss)
    return numerator / denominator if denominator else float("nan")


def main() -> None:
    with ORIGINAL.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        original_rows = list(reader)

    metadata_names = header[:6]
    feature_names = header[6:]
    records = {record.id: record for record in SeqIO.parse(GENBANK, "genbank")}

    if len(original_rows) != 536 or len(feature_names) != 4229:
        raise ValueError("Unexpected original dataset dimensions")
    if len(records) != 536:
        raise ValueError("Expected 536 unique GenBank records")

    comparison = defaultdict(
        lambda: {
            "total": 0,
            "both_finite": 0,
            "original_missing": 0,
            "recalculated_missing": 0,
            "original_sentinel": 0,
            "recalculated_sentinel": 0,
            "sentinel_agreement": 0,
            "differences": [],
            "original_values": [],
            "recalculated_values": [],
        }
    )
    recalculated_rows: list[list[object]] = []
    record_rows: list[dict[str, object]] = []

    for row_number, original_row in enumerate(original_rows, start=1):
        accession = original_row[1]
        record = records.get(accession)
        if record is None:
            raise ValueError(f"Missing GenBank record: {accession}")

        coding_sequences = extract_cds_sequences(record)
        recalculated = calculate_all_bias_features(coding_sequences)
        if list(recalculated) != feature_names:
            raise ValueError(f"Feature schema mismatch for {accession}")

        recalculated_rows.append(original_row[:6] + list(recalculated.values()))
        record_differences: list[float] = []
        record_within_tolerance = 0
        record_comparable = 0

        for index, name in enumerate(feature_names):
            group = feature_class(index)
            stats = comparison[group]
            original_value = parse_number(original_row[index + 6])
            recalculated_value = recalculated[name]
            stats["total"] += 1

            if not math.isfinite(original_value):
                stats["original_missing"] += 1
            if not math.isfinite(recalculated_value):
                stats["recalculated_missing"] += 1
            original_is_sentinel = original_value in SENTINELS
            recalculated_is_sentinel = recalculated_value in SENTINELS
            if original_is_sentinel:
                stats["original_sentinel"] += 1
            if recalculated_is_sentinel:
                stats["recalculated_sentinel"] += 1
            if original_is_sentinel and recalculated_is_sentinel:
                stats["sentinel_agreement"] += 1

            comparable = (
                math.isfinite(original_value)
                and math.isfinite(recalculated_value)
                and not original_is_sentinel
                and not recalculated_is_sentinel
            )
            if comparable:
                difference = abs(original_value - recalculated_value)
                stats["both_finite"] += 1
                stats["differences"].append(difference)
                stats["original_values"].append(original_value)
                stats["recalculated_values"].append(recalculated_value)
                record_differences.append(difference)
                record_comparable += 1
                record_within_tolerance += difference <= 1e-6

        record_rows.append(
            {
                "original_row": row_number,
                "virus_name": original_row[0],
                "genbank_accession": accession,
                "cds_count": len(coding_sequences),
                "coding_nt": sum(len(sequence) for sequence in coding_sequences),
                "comparable_non_sentinel_features": record_comparable,
                "features_within_1e-6": record_within_tolerance,
                "proportion_within_1e-6": (
                    record_within_tolerance / record_comparable
                    if record_comparable
                    else float("nan")
                ),
                "median_absolute_error": (
                    median(record_differences) if record_differences else float("nan")
                ),
                "maximum_absolute_error": (
                    max(record_differences) if record_differences else float("nan")
                ),
            }
        )

    RECALCULATED.parent.mkdir(parents=True, exist_ok=True)
    with RECALCULATED.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(recalculated_rows)

    with BY_RECORD.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(record_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(record_rows)

    summary_rows: list[dict[str, object]] = []
    for group in (
        "dinucleotide_all_positions",
        "dinucleotide_bridge",
        "dinucleotide_nonbridge",
        "codon_pair",
        "amino_acid",
        "codon",
    ):
        stats = comparison[group]
        differences = stats["differences"]
        summary_rows.append(
            {
                "feature_class": group,
                "total_cells": stats["total"],
                "comparable_non_sentinel_cells": stats["both_finite"],
                "original_missing_cells": stats["original_missing"],
                "recalculated_missing_cells": stats["recalculated_missing"],
                "original_sentinel_cells": stats["original_sentinel"],
                "recalculated_sentinel_cells": stats["recalculated_sentinel"],
                "sentinel_agreement_cells": stats["sentinel_agreement"],
                "cells_within_1e-6": sum(value <= 1e-6 for value in differences),
                "proportion_within_1e-6": (
                    sum(value <= 1e-6 for value in differences) / len(differences)
                    if differences
                    else float("nan")
                ),
                "mean_absolute_error": (
                    mean(differences) if differences else float("nan")
                ),
                "median_absolute_error": (
                    median(differences) if differences else float("nan")
                ),
                "maximum_absolute_error": (
                    max(differences) if differences else float("nan")
                ),
                "pearson_correlation": correlation(
                    stats["original_values"],
                    stats["recalculated_values"],
                ),
            }
        )

    with SUMMARY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Compared {len(original_rows)} records and {len(feature_names)} features")
    for row in summary_rows:
        print(
            row["feature_class"],
            f"within_1e-6={row['proportion_within_1e-6']:.3f}",
            f"correlation={row['pearson_correlation']:.3f}",
        )


if __name__ == "__main__":
    main()
