#!/usr/bin/env python3
"""Download annotated GenBank records for the original 536 accessions"""

import argparse
import csv
import time
import urllib.parse
import urllib.request
from pathlib import Path


EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def batches(values: list[str], size: int) -> list[list[str]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inventory",
        type=Path,
        default=Path("data/metadata/original/original_virus_inventory.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/original_genbank_records.gb"),
    )
    args = parser.parse_args()

    with args.inventory.open(newline="", encoding="utf-8") as handle:
        accessions = [row["genbank_accession"] for row in csv.DictReader(handle)]

    if len(accessions) != 536 or len(set(accessions)) != 536:
        raise ValueError("Expected 536 unique original accessions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for index, accession_batch in enumerate(batches(accessions, 100), start=1):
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
            with urllib.request.urlopen(request, timeout=120) as response:
                text = response.read().decode("utf-8")
            if "LOCUS" not in text:
                raise RuntimeError(
                    f"NCBI returned no GenBank records for batch {index}"
                )
            output.write(text)
            if not text.endswith("\n"):
                output.write("\n")
            print(f"Downloaded batch {index}")
            time.sleep(0.4)

    print(f"Created {args.output}")


if __name__ == "__main__":
    main()
