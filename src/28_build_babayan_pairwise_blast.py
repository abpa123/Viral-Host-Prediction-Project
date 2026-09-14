#!/usr/bin/env python3
"""Build reusable all-vs-all BLAST similarities for the Babayan benchmark."""

import gzip
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
from Bio import SeqIO


PROJECT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

ORIGINAL_FASTA = (
    PROJECT
    / "sequences/original/BabayanEtAl_sequences.fasta"
)

BENCHMARK_FASTA = (
    PROJECT
    / "data/processed/modeling/babayan_benchmark_sequences.fasta"
)

OUTPUT = (
    PROJECT
    / "data/processed/modeling/babayan_pairwise_blast.tsv.gz"
)

RUN_METADATA = (
    PROJECT
    / "data/metadata/modeling/babayan_pairwise_blast_run.csv"
)

OUTFMT_COLUMNS = [
    "query_accession",
    "subject_accession",
    "percent_identity",
    "alignment_length",
    "mismatches",
    "gap_opens",
    "query_start",
    "query_end",
    "subject_start",
    "subject_end",
    "evalue",
    "bit_score",
]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def require_program(name):
    path = shutil.which(name)

    if path is None:
        raise RuntimeError(
            f"{name} was not found on PATH"
        )

    return path


def program_version(program):
    result = subprocess.run(
        [program, "-version"],
        check=True,
        capture_output=True,
        text=True,
    )

    for line in result.stdout.splitlines():
        if line.strip():
            return line.strip()

    return "unknown"


def build_benchmark_fasta(
    benchmark,
):
    records = {
        record.id: record
        for record in SeqIO.parse(
            ORIGINAL_FASTA,
            "fasta",
        )
    }

    accessions = (
        benchmark[
            "genbank_accession"
        ]
        .astype(str)
        .tolist()
    )

    missing = [
        accession
        for accession in accessions
        if accession not in records
    ]

    if missing:
        raise ValueError(
            "Missing benchmark sequences: "
            + ", ".join(missing[:10])
        )

    BENCHMARK_FASTA.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = [
        records[accession]
        for accession in accessions
    ]

    SeqIO.write(
        selected,
        BENCHMARK_FASTA,
        "fasta",
    )

    return selected


def run_command(command):
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(command)
            + "\n\nSTDOUT:\n"
            + result.stdout
            + "\nSTDERR:\n"
            + result.stderr
        )

    return result


def normalize_blast_id(value):
    """Convert BLAST sequence IDs such as ref|NC_010253.1| to accession form."""
    value = str(value).strip()

    if "|" not in value:
        return value

    parts = [
        part
        for part in value.split("|")
        if part
    ]

    if not parts:
        return value

    return parts[-1]


def main():
    for path in (
        BENCHMARK,
        ORIGINAL_FASTA,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    blastn = require_program(
        "blastn"
    )

    makeblastdb = require_program(
        "makeblastdb"
    )

    benchmark = pd.read_csv(
        BENCHMARK
    )

    if len(benchmark) != 437:
        raise ValueError(
            "Expected 437 benchmark viruses"
        )

    if (
        benchmark[
            "genbank_accession"
        ].duplicated().any()
    ):
        raise ValueError(
            "Benchmark accessions are not unique"
        )

    records = build_benchmark_fasta(
        benchmark
    )

    if len(records) != 437:
        raise ValueError(
            "Expected 437 FASTA records"
        )

    threads = max(
        1,
        min(
            os.cpu_count() or 1,
            8,
        ),
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUN_METADATA.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "Building Babayan pairwise BLAST similarities."
    )
    print(
        f"Viruses: {len(records)}"
    )
    print(
        f"Threads: {threads}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        database = (
            tmp
            / "babayan_db"
        )

        raw_output = (
            tmp
            / "pairwise.tsv"
        )

        run_command(
            [
                makeblastdb,
                "-in",
                str(BENCHMARK_FASTA),
                "-dbtype",
                "nucl",
                "-parse_seqids",
                "-out",
                str(database),
            ]
        )

        print(
            "BLAST database built."
        )

        command = [
            blastn,
            "-db",
            str(database),
            "-query",
            str(BENCHMARK_FASTA),
            "-out",
            str(raw_output),
            "-num_threads",
            str(threads),
            "-outfmt",
            (
                "6 qseqid sseqid pident "
                "length mismatch gapopen "
                "qstart qend sstart send "
                "evalue bitscore"
            ),
            "-max_target_seqs",
            "500",
            "-max_hsps",
            "1",
            "-reward",
            "2",
            "-task",
            "blastn",
            "-evalue",
            "10",
            "-word_size",
            "8",
            "-gapopen",
            "2",
            "-gapextend",
            "2",
        ]

        run_command(command)

        print(
            "All-vs-all BLAST complete."
        )

        hits = pd.read_csv(
            raw_output,
            sep="\t",
            names=OUTFMT_COLUMNS,
        )

    if hits.empty:
        raise ValueError(
            "BLAST produced no hits"
        )

    hits["query_accession"] = (
        hits["query_accession"]
        .map(normalize_blast_id)
    )

    hits["subject_accession"] = (
        hits["subject_accession"]
        .map(normalize_blast_id)
    )

    expected_accessions = set(
        benchmark[
            "genbank_accession"
        ].astype(str)
    )

    unknown_queries = (
        set(
            hits[
                "query_accession"
            ].astype(str)
        )
        - expected_accessions
    )

    unknown_subjects = (
        set(
            hits[
                "subject_accession"
            ].astype(str)
        )
        - expected_accessions
    )

    if unknown_queries:
        raise ValueError(
            "Unexpected BLAST query IDs"
        )

    if unknown_subjects:
        raise ValueError(
            "Unexpected BLAST subject IDs"
        )

    duplicate_pairs = hits.duplicated(
        [
            "query_accession",
            "subject_accession",
        ]
    )

    if duplicate_pairs.any():
        raise ValueError(
            "Multiple HSPs found for a "
            "query-subject pair"
        )

    hits[
        "is_self"
    ] = (
        hits[
            "query_accession"
        ].astype(str)
        ==
        hits[
            "subject_accession"
        ].astype(str)
    )

    # Preserve BLAST's ranking order within each query.
    hits[
        "blast_output_rank"
    ] = (
        hits.groupby(
            "query_accession",
            sort=False,
        )
        .cumcount()
        + 1
    )

    self_hits = hits[
        hits["is_self"]
    ]

    if (
        self_hits[
            "query_accession"
        ].nunique()
        != 437
    ):
        raise ValueError(
            "Expected one self hit for "
            "every benchmark virus"
        )

    significant = hits[
        (~hits["is_self"])
        & (hits["evalue"] < 1e-3)
    ]

    significant_counts = (
        significant.groupby(
            "query_accession"
        )
        .size()
        .reindex(
            benchmark[
                "genbank_accession"
            ].astype(str),
            fill_value=0,
        )
    )

    with gzip.open(
        OUTPUT,
        "wt",
        encoding="utf-8",
    ) as handle:
        hits.to_csv(
            handle,
            sep="\t",
            index=False,
        )

    metadata = pd.DataFrame(
        [
            {
                "n_viruses":
                    len(benchmark),
                "n_blast_rows":
                    len(hits),
                "n_self_hits":
                    int(
                        hits[
                            "is_self"
                        ].sum()
                    ),
                "n_significant_nonself_hits":
                    len(significant),
                "median_significant_neighbors":
                    float(
                        significant_counts.median()
                    ),
                "viruses_with_no_significant_neighbor":
                    int(
                        (
                            significant_counts
                            == 0
                        ).sum()
                    ),
                "blastn_version":
                    program_version(
                        blastn
                    ),
                "makeblastdb_version":
                    program_version(
                        makeblastdb
                    ),
                "threads":
                    threads,
                "task":
                    "blastn",
                "max_target_seqs":
                    500,
                "max_hsps":
                    1,
                "reward":
                    2,
                "evalue_search":
                    10,
                "pn_evalue_cutoff":
                    1e-3,
                "word_size":
                    8,
                "gapopen":
                    2,
                "gapextend":
                    2,
                "benchmark_sha256":
                    sha256_file(
                        BENCHMARK
                    ),
                "benchmark_fasta_sha256":
                    sha256_file(
                        BENCHMARK_FASTA
                    ),
                "blast_output_sha256":
                    sha256_file(
                        OUTPUT
                    ),
            }
        ]
    )

    metadata.to_csv(
        RUN_METADATA,
        index=False,
    )

    print()
    print(
        f"BLAST rows: {len(hits)}"
    )
    print(
        "Significant non-self hits "
        f"(E < 1e-3): {len(significant)}"
    )
    print(
        "Median significant neighbors "
        f"per virus: "
        f"{significant_counts.median():.0f}"
    )
    print(
        "Viruses with no significant "
        f"neighbor: "
        f"{(significant_counts == 0).sum()}"
    )
    print()
    print(
        "Saved: "
        "data/processed/modeling/"
        "babayan_benchmark_sequences.fasta"
    )
    print(
        "Saved: "
        "data/processed/modeling/"
        "babayan_pairwise_blast.tsv.gz"
    )
    print(
        "Saved: "
        "data/metadata/modeling/"
        "babayan_pairwise_blast_run.csv"
    )


if __name__ == "__main__":
    main()
