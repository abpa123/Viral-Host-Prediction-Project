#!/usr/bin/env python3
"""Build continuous sequence-novelty scores for the 92 accepted modern viruses.

This reproducibility script does not modify frozen historical results.
It writes only to results/modern_continuous_novelty_20260921/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO


OUTFMT = [
    "query_id",
    "subject_accession",
    "percent_identity",
    "alignment_length",
    "query_length",
    "subject_length",
    "mismatches",
    "gap_opens",
    "query_start",
    "query_end",
    "subject_start",
    "subject_end",
    "evalue",
    "bit_score",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_id(value: str) -> str:
    value = str(value).strip()
    if "|" not in value:
        return value
    parts = [p for p in value.split("|") if p]
    return parts[-1] if parts else value


def base_accession(value: str) -> str:
    return str(value).strip().split(".")[0]


def split_accessions(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in re.split(r"[;,|]", str(value)) if x.strip()]


def run(command: list[str]) -> None:
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            "Command failed:\n"
            + " ".join(command)
            + "\n\nSTDOUT:\n"
            + result.stdout
            + "\nSTDERR:\n"
            + result.stderr
        )


def program_version(program: str) -> str:
    result = subprocess.run([program, "-version"], text=True, capture_output=True, check=True)
    for line in result.stdout.splitlines():
        if line.strip():
            return line.strip()
    return "unknown"


def record_index(path: Path):
    records = list(SeqIO.parse(path, "genbank"))
    index = {}
    for record in records:
        keys = {
            str(record.id).strip(),
            str(record.name).strip(),
            base_accession(record.id),
            base_accession(record.name),
        }
        for accession in record.annotations.get("accessions", []):
            keys.add(str(accession).strip())
            keys.add(base_accession(accession))
        for key in keys:
            if key:
                index[key] = record
    return records, index


def find_record(index, accession: str):
    return index.get(str(accession).strip()) or index.get(base_accession(accession))


def write_fasta(records, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    SeqIO.write(records, path, "fasta")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.project_root.expanduser().resolve()

    benchmark = root / "data/metadata/modeling/reservoir_benchmark_folds.csv"
    historical_source = root / "sequences/original/BabayanEtAl_sequences.fasta"
    modern_validation = root / "data/metadata/validation/modern_reservoir_validation_set.csv"
    modern_genbank = root / "data/raw/modern_vertebrate_genbank_records.gb"
    outdir = root / "results/modern_continuous_novelty_20260921"
    outdir.mkdir(parents=True, exist_ok=True)

    for path in [benchmark, historical_source, modern_validation, modern_genbank]:
        if not path.exists():
            raise FileNotFoundError(path)

    blastn = shutil.which("blastn")
    makeblastdb = shutil.which("makeblastdb")
    if blastn is None or makeblastdb is None:
        raise RuntimeError("blastn and makeblastdb must be on PATH")

    bench = pd.read_csv(benchmark)
    if len(bench) != 437 or bench.genbank_accession.duplicated().any():
        raise ValueError("Expected 437 unique historical benchmark viruses")

    validation = pd.read_csv(modern_validation)
    accepted = validation[validation.validation_status.eq("accepted")].copy()
    if len(accepted) != 92:
        raise ValueError(f"Expected 92 accepted modern viruses, found {len(accepted)}")

    # Historical FASTA restricted to the exact 437 benchmark accessions.
    historical_records = {str(r.id): r for r in SeqIO.parse(historical_source, "fasta")}
    missing_hist = [a for a in bench.genbank_accession.astype(str) if a not in historical_records]
    if missing_hist:
        raise ValueError("Missing historical FASTA accessions: " + ", ".join(missing_hist[:10]))
    benchmark_records = [historical_records[a] for a in bench.genbank_accession.astype(str)]
    hist_fasta = outdir / "babayan_437_reference.fasta"
    write_fasta(benchmark_records, hist_fasta)

    # Modern query FASTA: preserve every selected accession/segment. Virus-level
    # familiarity is later defined as the maximum segment-to-historical similarity.
    all_modern_records, modern_index = record_index(modern_genbank)
    query_records = []
    query_map = []
    qnum = 0
    for row in accepted.itertuples(index=False):
        accessions = split_accessions(row.selected_accessions)
        matched = []
        for accession in accessions:
            record = find_record(modern_index, accession)
            if record is None:
                continue
            matched.append((accession, record))
        if not matched:
            raise ValueError(f"No modern GenBank sequence found for {row.ictv_id}")
        for seg_index, (accession, record) in enumerate(matched, start=1):
            qnum += 1
            query_id = f"q{qnum:04d}"
            rec = record[:]
            rec.id = query_id
            rec.name = query_id
            rec.description = ""
            query_records.append(rec)
            query_map.append(
                {
                    "query_id": query_id,
                    "ictv_id": row.ictv_id,
                    "ictv_species": row.ictv_species,
                    "virus_name": row.virus_name,
                    "family": row.family,
                    "genus": row.genus,
                    "documented_reservoir": row.documented_reservoir,
                    "selected_accession": accession,
                    "record_id": record.id,
                    "segment_index_within_virus": seg_index,
                    "query_length": len(record.seq),
                    "eligible_exact_species_holdout": bool(row.eligible_exact_species_holdout),
                    "eligible_genus_holdout": bool(row.eligible_genus_holdout),
                    "eligible_family_holdout": bool(row.eligible_family_holdout),
                }
            )

    if len(query_records) != 125:
        raise ValueError(f"Expected 125 modern query records from the current files, found {len(query_records)}")

    query_fasta = outdir / "modern_92_queries.fasta"
    write_fasta(query_records, query_fasta)
    qmap = pd.DataFrame(query_map)
    qmap.to_csv(outdir / "modern_query_map.csv", index=False)

    threads = max(1, min(os.cpu_count() or 1, 8))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        hist_db = tmp / "babayan437"
        modern_db = tmp / "modern125"
        raw_hist = tmp / "modern_vs_historical.tsv"
        raw_self = tmp / "modern_self.tsv"

        run([
            makeblastdb,
            "-in", str(hist_fasta),
            "-dbtype", "nucl",
            "-parse_seqids",
            "-out", str(hist_db),
        ])
        run([
            makeblastdb,
            "-in", str(query_fasta),
            "-dbtype", "nucl",
            "-parse_seqids",
            "-out", str(modern_db),
        ])

        outfmt = (
            "6 qseqid sseqid pident length qlen slen mismatch gapopen "
            "qstart qend sstart send evalue bitscore"
        )
        common = [
            "-num_threads", str(threads),
            "-outfmt", outfmt,
            "-max_hsps", "1",
            "-reward", "2",
            "-task", "blastn",
            "-evalue", "10",
            "-word_size", "8",
            "-gapopen", "2",
            "-gapextend", "2",
        ]

        run([
            blastn,
            "-db", str(hist_db),
            "-query", str(query_fasta),
            "-out", str(raw_hist),
            "-max_target_seqs", "500",
            *common,
        ])

        # A modern-vs-modern run provides an exact self bit score for every query,
        # allowing the Stage-1 self-normalized-bit-score sensitivity metric.
        run([
            blastn,
            "-db", str(modern_db),
            "-query", str(query_fasta),
            "-out", str(raw_self),
            "-max_target_seqs", "500",
            *common,
        ])

        hist_hits = pd.read_csv(raw_hist, sep="\t", names=OUTFMT)
        self_hits = pd.read_csv(raw_self, sep="\t", names=OUTFMT)

    hist_hits["query_id"] = hist_hits.query_id.astype(str).map(normalize_id)
    hist_hits["subject_accession"] = hist_hits.subject_accession.astype(str).map(normalize_id)
    self_hits["query_id"] = self_hits.query_id.astype(str).map(normalize_id)
    self_hits["subject_accession"] = self_hits.subject_accession.astype(str).map(normalize_id)

    # Preserve raw outputs for reproducibility.
    with gzip.open(outdir / "modern_vs_babayan_blast.tsv.gz", "wt", encoding="utf-8") as handle:
        hist_hits.to_csv(handle, sep="\t", index=False)
    with gzip.open(outdir / "modern_self_blast.tsv.gz", "wt", encoding="utf-8") as handle:
        self_hits.to_csv(handle, sep="\t", index=False)

    self_scores = (
        self_hits[self_hits.query_id.eq(self_hits.subject_accession)]
        .groupby("query_id", as_index=False)
        .bit_score.max()
        .rename(columns={"bit_score": "self_bit_score"})
    )
    if self_scores.query_id.nunique() != len(query_records):
        raise ValueError("Expected an exact self BLAST hit for every modern query")

    hit = hist_hits.merge(qmap[["query_id", "ictv_id"]], on="query_id", how="left", validate="many_to_one")
    hit = hit.merge(self_scores, on="query_id", how="left", validate="many_to_one")
    hit["alignment_coverage"] = np.minimum(1.0, hit.alignment_length / hit.query_length)
    hit["coverage_adjusted_similarity"] = (hit.percent_identity / 100.0) * hit.alignment_coverage
    hit["self_normalized_bit_score"] = np.minimum(1.0, hit.bit_score / hit.self_bit_score)

    # Attach historical taxonomy for interpretability of the nearest match.
    hist_meta = bench[[
        "genbank_accession", "virus_name", "reservoir", "virus_family", "virus_genus", "virus_species"
    ]].rename(
        columns={
            "genbank_accession": "subject_accession",
            "virus_name": "nearest_historical_virus_name",
            "reservoir": "nearest_historical_reservoir",
            "virus_family": "nearest_historical_family",
            "virus_genus": "nearest_historical_genus",
            "virus_species": "nearest_historical_species",
        }
    )
    hit = hit.merge(hist_meta, on="subject_accession", how="left", validate="many_to_one")

    # Segment-level best hit under each frozen metric.
    best_primary = hit.sort_values(
        ["query_id", "coverage_adjusted_similarity", "bit_score"], ascending=[True, False, False]
    ).groupby("query_id", as_index=False).first()
    best_bit = hit.sort_values(
        ["query_id", "self_normalized_bit_score", "bit_score"], ascending=[True, False, False]
    ).groupby("query_id", as_index=False).first()

    segment = qmap.merge(
        best_primary[[
            "query_id", "subject_accession", "percent_identity", "alignment_length",
            "alignment_coverage", "evalue", "bit_score", "coverage_adjusted_similarity",
            "nearest_historical_virus_name", "nearest_historical_reservoir",
            "nearest_historical_family", "nearest_historical_genus", "nearest_historical_species",
        ]],
        on="query_id", how="left", validate="one_to_one",
    ).merge(
        best_bit[["query_id", "self_normalized_bit_score"]],
        on="query_id", how="left", validate="one_to_one",
    )
    for col in ["coverage_adjusted_similarity", "self_normalized_bit_score"]:
        segment[col] = segment[col].fillna(0.0)
    segment.to_csv(outdir / "modern_sequence_novelty_per_segment.csv", index=False)

    # Virus-level familiarity: maximum across selected accessions/segments.
    primary_idx = segment.groupby("ictv_id").coverage_adjusted_similarity.idxmax()
    virus = segment.loc[primary_idx].copy().rename(
        columns={
            "query_id": "primary_best_query_id",
            "selected_accession": "primary_best_modern_accession",
            "record_id": "primary_best_record_id",
        }
    )
    max_bit = segment.groupby("ictv_id", as_index=False).self_normalized_bit_score.max()
    virus = virus.drop(columns=["self_normalized_bit_score"]).merge(max_bit, on="ictv_id", how="left", validate="one_to_one")
    virus["n_selected_segments"] = segment.groupby("ictv_id").size().reindex(virus.ictv_id).to_numpy()

    # Add the pre-existing novelty flags from the accepted validation table.
    flags = accepted[[
        "ictv_id", "training_species_overlap_any", "training_genus_overlap", "training_family_overlap",
        "eligible_exact_species_holdout", "eligible_genus_holdout", "eligible_family_holdout",
    ]].copy()
    # Avoid duplicate eligibility columns already in the query map.
    virus = virus.drop(columns=[c for c in [
        "eligible_exact_species_holdout", "eligible_genus_holdout", "eligible_family_holdout"
    ] if c in virus.columns])
    virus = virus.merge(flags, on="ictv_id", how="left", validate="one_to_one")
    virus.to_csv(outdir / "modern_sequence_novelty.csv", index=False)

    metadata = {
        "analysis": "modern historical-sequence familiarity",
        "n_accepted_modern_viruses": int(len(accepted)),
        "n_modern_query_records": int(len(query_records)),
        "n_historical_benchmark_viruses": int(len(bench)),
        "primary_metric": "max across selected modern segments and historical viruses of (pident/100) * min(1, alignment_length/query_length)",
        "sensitivity_metric": "max across selected modern segments and historical viruses of bit_score(query, historical) / bit_score(query, query), capped at 1",
        "blast_search_evalue": 10,
        "word_size": 8,
        "reward": 2,
        "gapopen": 2,
        "gapextend": 2,
        "max_hsps": 1,
        "blastn_version": program_version(blastn),
        "makeblastdb_version": program_version(makeblastdb),
        "threads": threads,
        "benchmark_sha256": sha256(benchmark),
        "historical_source_fasta_sha256": sha256(historical_source),
        "modern_validation_sha256": sha256(modern_validation),
        "modern_genbank_sha256": sha256(modern_genbank),
        "modern_sequence_novelty_sha256": sha256(outdir / "modern_sequence_novelty.csv"),
    }
    (outdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    print("Modern continuous novelty build complete.")
    print(f"Viruses: {len(virus)}")
    print(f"Query records: {len(query_records)}")
    print(f"Historical references: {len(bench)}")
    print(f"Saved: {outdir / 'modern_sequence_novelty.csv'}")
    print(f"Saved: {outdir / 'modern_vs_babayan_blast.tsv.gz'}")


if __name__ == "__main__":
    main()
