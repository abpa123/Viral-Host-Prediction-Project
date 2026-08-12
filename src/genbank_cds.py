#!/usr/bin/env python3
"""Extract annotated coding sequences from a single GenBank record."""

import argparse
from pathlib import Path

from Bio import SeqIO
from Bio.SeqRecord import SeqRecord


def extract_cds_sequences(record: SeqRecord) -> list[str]:
    """Return strand-aware nucleotide sequences for annotated CDS features."""
    coding_sequences: list[str] = []

    for feature in record.features:
        if feature.type != "CDS":
            continue
        sequence = str(feature.extract(record.seq)).upper()
        codon_start = int(feature.qualifiers.get("codon_start", ["1"])[0])
        sequence = sequence[codon_start - 1 :]
        coding_sequences.append(sequence)

    return coding_sequences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("genbank_file", type=Path)
    args = parser.parse_args()

    record = SeqIO.read(args.genbank_file, "genbank")
    coding_sequences = extract_cds_sequences(record)
    print(f"{record.id}: {len(coding_sequences)} CDS features")


if __name__ == "__main__":
    main()
