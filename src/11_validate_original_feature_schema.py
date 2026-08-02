#!/usr/bin/env python3
"""Validate the feature layout expected by the original Babayan models."""

import csv
import re
from pathlib import Path


INPUT = Path("data/original/BabayanEtAl_VirusData.csv")
METADATA_COLUMNS = 6


with INPUT.open(newline="", encoding="utf-8-sig") as handle:
    header = next(csv.reader(handle))

features = header[METADATA_COLUMNS:]
dinucleotides = features[:48]
codon_pairs = features[48:4144]
biases = features[4144:]

assert len(header) == 4235
assert len(features) == 4229
assert len(dinucleotides) == 48
assert len(codon_pairs) == 4096
assert len(biases) == 85
assert len(set(header)) == len(header)
assert all(re.fullmatch(r"[ACGT]{3}\.[A-Z]\.\.[ACGT]{3}\.[A-Z]\.", name)
           for name in codon_pairs)
assert sum(name.endswith(".Bias") for name in biases) == 85

print("Original feature schema validated")
print("  dinucleotide features: 48")
print("  codon-pair features:    4096")
print("  amino-acid/codon bias:  85")
print("  total features:         4229")
