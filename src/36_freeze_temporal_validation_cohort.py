#!/usr/bin/env python3

import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ROOT / "data/metadata/validation/temporal_validation_candidates_final.csv"
OUTPUT = ROOT / "data/metadata/validation/temporal_validation_cohort_frozen.csv"

EVIDENCE = {
    "ICTV202420500": {
        "evidence_publication_date": "2025-09-18",
        "evidence_citation": "10.1038/s44298-025-00153-6",
        "host_taxon": "Microtus ochrogaster",
        "mapped_babayan_class": "Rodent",
        "evidence_tier": "A",
        "adjudication_notes":
            "Longitudinal wild prairie-vole monitoring; approximately 20% prevalence "
            "through reproductive seasons; ecological evidence supports reservoir maintenance.",
    },
    "ICTV202113338": {
        "evidence_publication_date": "2021-05-25",
        "evidence_citation": "10.3390/v13060982",
        "host_taxon": "Micaelamys namaquensis",
        "mapped_babayan_class": "Rodent",
        "evidence_tier": "A",
        "adjudication_notes":
            "21 of 75 animals positive; virus detected at two localities with local "
            "prevalence estimates of 40.5% and 54.5%; strong host association.",
    },
    "ICTV202319015": {
        "evidence_publication_date": "2022-11-15",
        "evidence_citation": "10.3201/eid2812.220980",
        "host_taxon": "Carollia perspicillata",
        "mapped_babayan_class": "Vespbat",
        "evidence_tier": "A",
        "adjudication_notes":
            "12 Carollia perspicillata positive during multi-year bat surveillance; "
            "study reports evidence consistent with maintenance in bat populations. "
            "Phyllostomidae maps to Babayan Vespertilioniformes/Vespbat.",
    },
    "ICTV202214201": {
        "evidence_publication_date": "2020-06-19",
        "evidence_citation": "10.25225/jvb.20018",
        "host_taxon": "Mastomys natalensis",
        "mapped_babayan_class": "Rodent",
        "evidence_tier": "B",
        "adjudication_notes":
            "Eight Mastomys natalensis positive among 203 small mammals; one additional "
            "positive Mastomys awashensis may represent spillover; M. natalensis is the "
            "probable reservoir association.",
    },
    "ICTV202113339": {
        "evidence_publication_date": "2021-05-25",
        "evidence_citation": "10.3390/v13060982",
        "host_taxon": "Mus triton",
        "mapped_babayan_class": "Rodent",
        "evidence_tier": "B",
        "adjudication_notes":
            "Two of six Mus triton positive for the newly characterized Kwanza virus; "
            "probable host association but based on a small sample.",
    },
}

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with CANDIDATES.open(newline="", encoding="utf-8-sig") as f:
        candidates = {r["ictv_id"]: r for r in csv.DictReader(f)}

    missing = set(EVIDENCE) - set(candidates)
    if missing:
        raise ValueError(f"Evidence viruses missing from frozen candidate universe: {sorted(missing)}")

    rows = []

    for ictv_id, evidence in EVIDENCE.items():
        row = dict(candidates[ictv_id])

        if row["training_species_overlap"] != "false":
            raise ValueError(f"{ictv_id} has training-species overlap")

        row["evidence_review_status"] = "accepted"
        row.update(evidence)
        rows.append(row)

    rows.sort(key=lambda r: r["ictv_id"])

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print("Frozen temporal validation cohort")
    print(f"Viruses: {len(rows)}")
    print(f"Tier A: {sum(r['evidence_tier'] == 'A' for r in rows)}")
    print(f"Tier B: {sum(r['evidence_tier'] == 'B' for r in rows)}")
    print()

    for r in rows:
        print(
            f"{r['virus_name']} | {r['mapped_babayan_class']} | "
            f"Tier {r['evidence_tier']} | {r['evidence_citation']}"
        )

    print()
    print(f"SHA-256: {sha256(OUTPUT)}")
    print(f"Saved: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
