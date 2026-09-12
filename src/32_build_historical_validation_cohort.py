#!/usr/bin/env python3

from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/metadata/original/original_virus_inventory.csv"
OUTPUT = ROOT / "data/metadata/validation/historical_reservoir_validation_cohort.csv"

S14 = [
    "Alkhumra hemorrhagic fever virus",
    "Bas-Congo virus",
    "Bundibugyo virus",
    "Bunyamwera virus",
    "Cacipacore virus",
    "Candiru virus",
    "Chandipura virus",
    "Crimean-Congo hemorrhagic fever virus",
    "Getah virus",
    "Heartland virus",
    "Human enteric coronavirus strain 4408",
    "Ikoma lyssavirus",
    "Jurona virus",
    "Langat virus",
    "Lone Star virus",
    "Malpais Spring virus",
    "Mayaro virus",
    "Middle East respiratory syndrome coronavirus",
    "Middelburg virus",
    "Mokola virus",
    "Ndumu virus",
    "Ntaya virus",
    "O'nyong-nyong virus",
    "Oropouche virus",
    "Porcine pestivirus isolate Bungowannah",
    "Reston ebolavirus",
    "Sandfly fever Naples virus",
    "Severe fever with thrombocytopenia syndrome virus",
    "Spanish goat encephalitis virus",
    "Spondweni virus",
    "Sudan ebolavirus",
    "Tai Forest ebolavirus",
    "Tembusu virus",
    "Uukuniemi virus",
    "Wesselsbron virus",
    "Zika virus",
]

S15 = [
    "Aguacate virus",
    "Arboretum virus",
    "Astrovirus Er/SZAL6/HUN/2011",
    "Aura virus",
    "Bastrovirus/VietNam/Porcine/17489_85",
    "Bastrovirus BAS-2",
    "Bastrovirus-like_virus/VietNam/Bat/17819_21",
    "Bat Hp-betacoronavirus",
    "Bebaru virus",
    "Brazoran virus",
    "Curionopolis virus",
    "Karshi virus",
    "Kedougou virus",
    "Kolente virus",
    "Kotonkan virus",
    "Kyzylagach virus",
    "Long Island tick rhabdovirus",
    "Malakal virus",
    "Maprik virus",
    "Maraba virus",
    "Moussa virus",
    "Murrumbidgee virus",
    "Niakha virus",
    "Oak-Vale virus",
    "Obodhiang virus",
    "Perinet virus",
    "Puerto Almendras virus",
    "Royal Farm virus",
    "Wongabel virus",
    "Xiburema virus",
    "Yug Bogdanovac virus",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    df = pd.read_csv(INPUT)

    if len(S14) != 36 or len(S15) != 31:
        raise ValueError("Published cohort size is incorrect.")

    names = set(S14 + S15)

    if len(names) != 67:
        raise ValueError("Expected 67 unique published viruses.")

    orphans = df[
        df["original_model_role"] == "orphan_prediction"
    ].copy()

    if len(orphans) != 69:
        raise ValueError(f"Expected 69 dataset orphans, found {len(orphans)}.")

    missing = names - set(orphans["virus_name"])

    if missing:
        raise ValueError(f"Missing published viruses: {sorted(missing)}")

    cohort = orphans[
        orphans["virus_name"].isin(names)
    ].copy()

    cohort["published_figure"] = cohort["virus_name"].map(
        lambda x: "S14" if x in S14 else "S15"
    )

    cohort["historical_context"] = cohort["published_figure"].map(
        {
            "S14": "emerging_orphan",
            "S15": "active_surveillance",
        }
    )

    cohort["evidence_review_status"] = "not_started"
    cohort["current_resolution_status"] = ""
    cohort["current_reservoir"] = ""
    cohort["evidence_strength"] = ""

    cohort = cohort[
        [
            "original_row",
            "virus_name",
            "genbank_accession",
            "viral_group",
            "published_figure",
            "historical_context",
            "evidence_review_status",
            "current_resolution_status",
            "current_reservoir",
            "evidence_strength",
        ]
    ].sort_values("original_row")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(OUTPUT, index=False)

    excluded = orphans[
        ~orphans["virus_name"].isin(names)
    ][["virus_name", "genbank_accession"]]

    print(f"Published historical cohort: {len(cohort)}")
    print(f"S14 emerging viruses: {(cohort['published_figure'] == 'S14').sum()}")
    print(f"S15 surveillance viruses: {(cohort['published_figure'] == 'S15').sum()}")

    print()
    print("Dataset orphans not in published reservoir figures:")
    print(excluded.to_string(index=False))

    print()
    print("Viruses by viral group:")
    print(cohort["viral_group"].value_counts().to_string())

    print()
    print(f"SHA-256: {sha256(OUTPUT)}")
    print(f"Saved: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
