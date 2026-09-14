from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]

BENCHMARK = (
    PROJECT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

FASTA = (
    PROJECT
    / "sequences/original/BabayanEtAl_sequences.fasta"
)

OUTPUT = (
    PROJECT
    / "data/processed/modeling/babayan_4mer_features.csv"
)

K = 4
KMERS = ["".join(chars) for chars in product("ACGT", repeat=K)]
KMER_INDEX = {kmer: index for index, kmer in enumerate(KMERS)}


def read_fasta(path):
    sequences = {}
    current_id = None
    parts = []

    with path.open() as handle:
        for line in handle:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(parts)

                current_id = line[1:].split()[0]
                parts = []
            else:
                parts.append(line)

    if current_id is not None:
        sequences[current_id] = "".join(parts)

    return sequences


def four_mer_frequencies(sequence):
    sequence = sequence.upper().replace("U", "T")

    counts = np.zeros(len(KMERS), dtype=float)
    valid_windows = 0

    for index in range(len(sequence) - K + 1):
        kmer = sequence[index : index + K]
        feature_index = KMER_INDEX.get(kmer)

        if feature_index is not None:
            counts[feature_index] += 1
            valid_windows += 1

    if valid_windows == 0:
        raise ValueError("Sequence contains no valid 4-mers")

    return counts / valid_windows


def main():
    if not BENCHMARK.exists():
        raise FileNotFoundError(BENCHMARK)

    if not FASTA.exists():
        raise FileNotFoundError(FASTA)

    benchmark = pd.read_csv(BENCHMARK)
    sequences = read_fasta(FASTA)

    rows = []

    for accession in benchmark["genbank_accession"]:
        sequence = sequences.get(accession)

        if sequence is None:
            raise ValueError(
                f"Missing sequence for {accession}"
            )

        rows.append(
            four_mer_frequencies(sequence)
        )

    features = pd.DataFrame(
        rows,
        columns=[f"kmer_{kmer}" for kmer in KMERS],
    )

    features.insert(
        0,
        "genbank_accession",
        benchmark["genbank_accession"].values,
    )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_csv(
        OUTPUT,
        index=False,
    )

    print("4-mer features built.")
    print(f"Viruses: {len(features)}")
    print(f"Features per virus: {len(KMERS)}")
    print(f"Saved: {OUTPUT.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
