#!/usr/bin/env python3
"""Genomic-bias calculations compatible with the Babayan feature definitions."""

from collections import Counter
from itertools import product
from math import log
from statistics import mean
from typing import Iterable


DNA_BASES = "ACGT"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWYX"
ORIGINAL_AMINO_ACID_ORDER = "LPHQRIMTNKSVADEGFYCWX"
ORIGINAL_DINUCLEOTIDE_ORDER = (
    "CG",
    "TA",
    *(
        "".join(pair)
        for pair in product(DNA_BASES, repeat=2)
        if "".join(pair) not in {"CG", "TA"}
    ),
)

# NCBI standard genetic code in T/C/A/G codon order. Stops are represented by
# X because that is the convention used in the original feature names.
_GENETIC_CODE_ORDER = "TCAG"
_GENETIC_CODE_AA = (
    "FFLLSSSSYYXXCCXW" "LLLLPPPPHHQQRRRR" "IIIMTTTTNNKKSSRR" "VVVVAAAADDEEGGGG"
)
CODON_TO_AMINO_ACID = dict(
    zip(
        ("".join(codon) for codon in product(_GENETIC_CODE_ORDER, repeat=3)),
        _GENETIC_CODE_AA,
    )
)


def _calculate_pair_biases(pairs: list[str]) -> dict[str, float]:
    """Calculate pair bias using combined nucleotide marginals."""
    if not pairs:
        raise ValueError("At least one dinucleotide observation is required")

    pair_counts = Counter(pairs)
    nucleotide_counts = Counter("".join(pairs))
    pair_total = len(pairs)
    nucleotide_total = pair_total * 2

    biases: dict[str, float] = {}
    for first in DNA_BASES:
        for second in DNA_BASES:
            pair = first + second
            observed = pair_counts[pair] / pair_total
            expected = (
                nucleotide_counts[first]
                / nucleotide_total
                * nucleotide_counts[second]
                / nucleotide_total
            )
            biases[pair] = observed / expected if expected else float("nan")
    return biases


def calculate_dinucleotide_biases(coding_sequences: Iterable[str]) -> dict[str, float]:
    """Calculate observed/expected bias for all 16 DNA dinucleotides.

    Counts are pooled across CDS records, but pairs are never created across
    CDS boundaries. Ambiguous bases contribute to total lengths but not to the
    A/C/G/T numerator counts, matching the published definition.
    """
    sequences = [sequence.upper().replace("U", "T") for sequence in coding_sequences]
    nucleotide_counts = Counter("".join(sequences))
    dinucleotide_counts: Counter[str] = Counter()

    for sequence in sequences:
        dinucleotide_counts.update(
            sequence[index : index + 2] for index in range(len(sequence) - 1)
        )

    nucleotide_total = sum(len(sequence) for sequence in sequences)
    dinucleotide_total = sum(max(0, len(sequence) - 1) for sequence in sequences)

    if nucleotide_total == 0 or dinucleotide_total == 0:
        raise ValueError("At least one CDS of length two or greater is required")

    biases: dict[str, float] = {}
    for first in DNA_BASES:
        for second in DNA_BASES:
            pair = first + second
            observed = dinucleotide_counts[pair] / dinucleotide_total
            expected = (
                nucleotide_counts[first]
                / nucleotide_total
                * nucleotide_counts[second]
                / nucleotide_total
            )
            biases[pair] = observed / expected if expected else float("nan")

    return biases


def calculate_codon_position_dinucleotide_biases(
    coding_sequences: Iterable[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Calculate bridge and non-bridge dinucleotide biases.

    Each CDS is treated independently. Incomplete trailing codons are ignored.
    """
    bridge_pairs: list[str] = []
    nonbridge_pairs: list[str] = []
    nucleotide_counts: Counter[str] = Counter()
    nucleotide_total = 0

    for raw_sequence in coding_sequences:
        sequence = raw_sequence.upper().replace("U", "T")
        nucleotide_counts.update(sequence)
        nucleotide_total += len(sequence)
        sequence = sequence[: len(sequence) - len(sequence) % 3]
        codons = [sequence[index : index + 3] for index in range(0, len(sequence), 3)]

        for codon in codons:
            nonbridge_pairs.extend((codon[:2], codon[1:]))
        for first, second in zip(codons, codons[1:]):
            bridge_pairs.append(first[-1] + second[0])

    bridge_biases = _calculate_pair_biases(bridge_pairs)
    nonbridge_counts = Counter(nonbridge_pairs)
    nonbridge_total = len(nonbridge_pairs)
    nonbridge_biases: dict[str, float] = {}
    for first in DNA_BASES:
        for second in DNA_BASES:
            pair = first + second
            observed = nonbridge_counts[pair] / nonbridge_total
            expected = (
                nucleotide_counts[first]
                / nucleotide_total
                * nucleotide_counts[second]
                / nucleotide_total
            )
            nonbridge_biases[pair] = observed / expected if expected else float("nan")

    return bridge_biases, nonbridge_biases


def calculate_codon_and_amino_acid_biases(
    coding_sequences: Iterable[str],
) -> tuple[dict[str, float], dict[str, float]]:
    """Calculate 64 synonymous-codon and 21 amino-acid frequencies."""
    codon_counts: Counter[str] = Counter()
    amino_acid_counts: Counter[str] = Counter()

    for raw_sequence in coding_sequences:
        sequence = raw_sequence.upper().replace("U", "T")
        sequence = sequence[: len(sequence) - len(sequence) % 3]
        for index in range(0, len(sequence), 3):
            codon = sequence[index : index + 3]
            amino_acid = CODON_TO_AMINO_ACID.get(codon)
            if amino_acid is None:
                continue
            codon_counts[codon] += 1
            amino_acid_counts[amino_acid] += 1

    amino_acid_total = sum(amino_acid_counts.values())
    if amino_acid_total == 0:
        raise ValueError("At least one unambiguous coding codon is required")

    codon_biases: dict[str, float] = {}
    for codon, amino_acid in CODON_TO_AMINO_ACID.items():
        synonymous_total = amino_acid_counts[amino_acid]
        codon_biases[codon] = (
            codon_counts[codon] / synonymous_total if synonymous_total else float("nan")
        )

    amino_acid_biases = {
        amino_acid: amino_acid_counts[amino_acid] / amino_acid_total
        for amino_acid in AMINO_ACIDS
    }
    return codon_biases, amino_acid_biases


def count_codon_and_amino_acid_pairs(
    coding_sequences: Iterable[str],
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str]]]:
    """Count adjacent codon and encoded amino-acid pairs within each CDS."""
    codon_pair_counts: Counter[tuple[str, str]] = Counter()
    amino_acid_pair_counts: Counter[tuple[str, str]] = Counter()

    for raw_sequence in coding_sequences:
        sequence = raw_sequence.upper().replace("U", "T")
        sequence = sequence[: len(sequence) - len(sequence) % 3]
        codons = [sequence[index : index + 3] for index in range(0, len(sequence), 3)]

        for first, second in zip(codons, codons[1:]):
            first_amino_acid = CODON_TO_AMINO_ACID.get(first)
            second_amino_acid = CODON_TO_AMINO_ACID.get(second)
            if first_amino_acid is None or second_amino_acid is None:
                continue
            codon_pair_counts[(first, second)] += 1
            amino_acid_pair_counts[(first_amino_acid, second_amino_acid)] += 1

    return codon_pair_counts, amino_acid_pair_counts


def calculate_observed_codon_pair_scores(
    coding_sequences: Iterable[str],
) -> dict[tuple[str, str], float]:
    """Calculate codon-pair scores only for pairs observed at least once."""
    sequences = list(coding_sequences)
    codon_pair_counts, amino_acid_pair_counts = count_codon_and_amino_acid_pairs(
        sequences
    )
    codon_counts: Counter[str] = Counter()
    amino_acid_counts: Counter[str] = Counter()

    for raw_sequence in sequences:
        sequence = raw_sequence.upper().replace("U", "T")
        sequence = sequence[: len(sequence) - len(sequence) % 3]
        for index in range(0, len(sequence), 3):
            codon = sequence[index : index + 3]
            amino_acid = CODON_TO_AMINO_ACID.get(codon)
            if amino_acid is None:
                continue
            codon_counts[codon] += 1
            amino_acid_counts[amino_acid] += 1

    scores: dict[tuple[str, str], float] = {}
    for (first, second), observed in codon_pair_counts.items():
        first_amino_acid = CODON_TO_AMINO_ACID[first]
        second_amino_acid = CODON_TO_AMINO_ACID[second]
        expected = (
            codon_counts[first]
            * codon_counts[second]
            / (
                amino_acid_counts[first_amino_acid]
                * amino_acid_counts[second_amino_acid]
            )
            * amino_acid_pair_counts[(first_amino_acid, second_amino_acid)]
        )
        scores[(first, second)] = log(observed / expected)

    return scores


def calculate_non_pair_bias_features(
    coding_sequences: Iterable[str],
) -> dict[str, float]:
    """Return the implemented 133 features in original CSV name/order."""
    sequences = list(coding_sequences)
    all_positions = calculate_dinucleotide_biases(sequences)
    bridge, nonbridge = calculate_codon_position_dinucleotide_biases(sequences)
    codon_bias, amino_acid = calculate_codon_and_amino_acid_biases(sequences)

    def rna_name(pair: str) -> str:
        return pair.replace("T", "U")[0] + "p" + pair.replace("T", "U")[1]

    features: dict[str, float] = {}
    for pair in ORIGINAL_DINUCLEOTIDE_ORDER:
        features[rna_name(pair)] = all_positions[pair]
    for pair in ("".join(value) for value in product(DNA_BASES, repeat=2)):
        features["br" + rna_name(pair)] = bridge[pair]
    for pair in ("".join(value) for value in product(DNA_BASES, repeat=2)):
        features["NonBr" + rna_name(pair)] = nonbridge[pair]
    for residue in ORIGINAL_AMINO_ACID_ORDER:
        features[f"{residue}.Bias"] = amino_acid[residue]
    for codon in ("".join(value) for value in product(DNA_BASES, repeat=3)):
        features[f"{codon}.Bias"] = codon_bias[codon]

    return features


def calculate_codon_pair_scores(
    coding_sequences: Iterable[str],
) -> dict[tuple[str, str], float]:
    """Calculate codon-pair scores for all 64 x 64 possible pairs."""
    codon_counts: Counter[str] = Counter()
    amino_acid_counts: Counter[str] = Counter()
    codon_pair_counts: Counter[tuple[str, str]] = Counter()
    amino_acid_pair_counts: Counter[tuple[str, str]] = Counter()

    for raw_sequence in coding_sequences:
        sequence = raw_sequence.upper().replace("U", "T")
        sequence = sequence[: len(sequence) - len(sequence) % 3]
        codons = [sequence[index : index + 3] for index in range(0, len(sequence), 3)]

        valid_codons = [
            codon if codon in CODON_TO_AMINO_ACID else None for codon in codons
        ]
        for codon in valid_codons:
            if codon is not None:
                codon_counts[codon] += 1
                amino_acid_counts[CODON_TO_AMINO_ACID[codon]] += 1

        for first, second in zip(valid_codons, valid_codons[1:]):
            if first is None or second is None:
                continue
            codon_pair_counts[(first, second)] += 1
            amino_acid_pair_counts[
                (CODON_TO_AMINO_ACID[first], CODON_TO_AMINO_ACID[second])
            ] += 1

    scores: dict[tuple[str, str], float | None] = {}
    observed_scores: list[float] = []
    codons = sorted(CODON_TO_AMINO_ACID)

    for first, second in product(codons, repeat=2):
        amino_first = CODON_TO_AMINO_ACID[first]
        amino_second = CODON_TO_AMINO_ACID[second]
        amino_pair_count = amino_acid_pair_counts[(amino_first, amino_second)]
        observed = codon_pair_counts[(first, second)]

        if amino_pair_count == 0:
            scores[(first, second)] = None
        elif observed == 0:
            scores[(first, second)] = -9999.0
        else:
            expected = (
                codon_counts[first]
                * codon_counts[second]
                / (amino_acid_counts[amino_first] * amino_acid_counts[amino_second])
                * amino_pair_count
            )
            score = log(observed / expected)
            scores[(first, second)] = score
            observed_scores.append(score)

    if not observed_scores:
        raise ValueError("At least one unambiguous adjacent codon pair is required")

    average_score = mean(observed_scores)
    return {
        pair: average_score if score is None else score
        for pair, score in scores.items()
    }


def calculate_codon_pair_bias_features(
    coding_sequences: Iterable[str],
) -> dict[str, float]:
    """Return all 4,096 codon-pair scores in original CSV name/order."""
    scores = calculate_codon_pair_scores(coding_sequences)
    features: dict[str, float] = {}

    for first, second in product(
        ("".join(value) for value in product(DNA_BASES, repeat=3)),
        repeat=2,
    ):
        first_amino_acid = CODON_TO_AMINO_ACID[first]
        second_amino_acid = CODON_TO_AMINO_ACID[second]
        name = f"{first}.{first_amino_acid}." f".{second}.{second_amino_acid}."
        features[name] = scores[(first, second)]

    return features


def calculate_all_bias_features(coding_sequences: Iterable[str]) -> dict[str, float]:
    """Return all 4,229 features in original Babayan CSV name/order."""
    sequences = list(coding_sequences)
    non_pair_features = calculate_non_pair_bias_features(sequences)
    codon_pair_features = calculate_codon_pair_bias_features(sequences)
    non_pair_items = list(non_pair_features.items())

    return dict(
        non_pair_items[:48] + list(codon_pair_features.items()) + non_pair_items[48:]
    )
