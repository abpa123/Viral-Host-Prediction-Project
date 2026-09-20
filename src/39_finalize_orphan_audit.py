#!/usr/bin/env python3
"""Finalize the 69-virus Babayan Orphan reservoir-evidence audit."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

AUDIT_PATH = (
    ROOT
    / "data/metadata/validation/orphan_reservoir_evidence_audit.csv"
)

MODERN_PATH = (
    ROOT
    / "data/metadata/validation/modern_reservoir_validation_set.csv"
)

SUMMARY_PATH = (
    ROOT
    / "data/metadata/validation/orphan_reservoir_evidence_audit_summary.csv"
)


# Cases with qualifying reservoir/host evidence already available before 2018.
# These cannot serve as post-2018 temporal resolutions.
PRE2018_KNOWN = {
    "Human enteric coronavirus strain 4408": (
        "Knipe2013",
        "Human",
        "Primate",
    ),
    "Alkhumra hemorrhagic fever virus": (
        "Calisher2003",
        "NonHumanPrimate",
        "Primate",
    ),
    "Middle East respiratory syndrome coronavirus": (
        "PMID:24355866",
        "Camelus dromedarius",
        "Artiodactyl",
    ),
    "Zika virus": (
        "10.1128/CMR.00072-15",
        "NonHumanPrimate",
        "Primate",
    ),
}


# Orphans absent from the modern-validation table that remain unresolved
# under our reservoir-maintenance evidence standard.
MANUAL_UNRESOLVED = {
    "Brazoran virus":
        "PMCID:PMC11066360",

    "Murrumbidgee virus":
        "PMCID:PMC3870893",

    "Maprik virus":
        "PMID:25588016",

    "Spondweni virus":
        "PMCID:PMC6106418",

    "Spanish goat encephalitis virus":
        "PMID:28433396",

    "Bas-Congo virus":
        "10.1371/journal.ppat.1002924",

    "Wongabel virus":
        "PMID:25392228",

    "Curionopolis virus":
        "historical arthropod isolation",

    "Oak-Vale virus":
        "PMCID:PMC3174045",

    "Moussa virus":
        "historical mosquito isolation",

    "Xiburema virus":
        "historical mosquito isolation",

    "Arboretum virus":
        "historical arthropod isolation",

    "Puerto Almendras virus":
        "historical arthropod isolation",

    "Long Island tick rhabdovirus":
        "historical tick detection",

    "Barmah Forest virus":
        "reservoir remains unestablished",
}


# Later evidence exists, but it does not meet our Tier A/B
# reservoir-maintenance standard.
SUPPORTIVE_POST2018 = {
    "Obodhiang virus": {
        "citation": "PMID:35271887",
        "date": "2022",
        "host": "Cattle",
        "babayan_class": "Artiodactyl",
        "tier": "C",
        "note": (
            "Detected in Ugandan cattle, but the study provides "
            "supportive host association rather than strong evidence "
            "of reservoir maintenance."
        ),
    },
    "Mokola virus": {
        "citation": "PMID:34342470",
        "date": "2021",
        "host": "Gerbilliscus leucogaster",
        "babayan_class": "Rodent",
        "tier": "C",
        "note": (
            "High gerbil seropositivity supports a rodent-reservoir "
            "hypothesis, but the reservoir remains unresolved and "
            "serologic cross-reactivity is a limitation."
        ),
    },
}


# These had host evidence before 2018, so they are not clean
# post-2018 reservoir-resolution cases.
PRE2018_SUGGESTIVE = {
    "Malpais Spring virus": (
        "10.4269/ajtmh.1988.39.586",
        "Ungulates",
        "Artiodactyl",
    ),
}


# Detection in a host species is not, by itself, evidence that the host
# maintains the virus in nature.
HOST_DETECTION_ONLY = {
    "Bastrovirus-like_virus/VietNam/Bat/17819_21": (
        "PMID:29644096",
        "Chiroptera",
        "",
    ),
    "Bastrovirus BAS-2": (
        "PMID:29644096",
        "Chiroptera",
        "",
    ),
    "Bastrovirus/VietNam/Porcine/17489_85": (
        "PMID:29644096",
        "Sus scrofa",
        "Artiodactyl",
    ),
    "Astrovirus Er/SZAL6/HUN/2011": (
        "PMID:26096774",
        "Coracias garrulus",
        "Neoaves",
    ),
}


def set_values(df, index, **values):
    for column, value in values.items():
        df.at[index, column] = value


def main():
    audit = pd.read_csv(
        AUDIT_PATH,
        dtype=str,
        keep_default_na=False,
    )

    modern = pd.read_csv(
        MODERN_PATH,
        dtype=str,
        keep_default_na=False,
    )

    if len(audit) != 69:
        raise ValueError(
            f"Expected 69 Orphan viruses, found {len(audit)}"
        )

    output_columns = [
        "pre2018_evidence_status",
        "pre2018_primary_citation",
        "post2018_evidence_status",
        "post2018_primary_citation",
        "evidence_publication_date",
        "host_taxon",
        "mapped_babayan_class",
        "evidence_tier",
        "temporal_eligibility",
        "adjudication_notes",
    ]

    for column in output_columns:
        audit[column] = ""

    modern_by_id = {
        row["ictv_id"]: row
        for _, row in modern.iterrows()
        if row["ictv_id"]
    }

    # First use the already-completed modern reservoir curation.
    for index, row in audit.iterrows():
        modern_row = modern_by_id.get(
            row["modern_ictv_id"]
        )

        if modern_row is None:
            continue

        status = (
            modern_row["validation_status"]
            .strip()
            .lower()
        )

        if status == "unresolved":
            set_values(
                audit,
                index,
                pre2018_evidence_status=(
                    "not_required_after_current_unresolved_screen"
                ),
                post2018_evidence_status="still_unresolved_current",
                post2018_primary_citation=(
                    "none_qualifying_in_modern_validation"
                ),
                temporal_eligibility="exclude_still_unresolved",
                adjudication_notes=(
                    "Independent modern validation found no "
                    "qualifying reservoir-maintenance evidence."
                ),
            )

        elif status == "accepted":
            set_values(
                audit,
                index,
                post2018_evidence_status="current_label_available",
                host_taxon=modern_row["host_taxon"],
                mapped_babayan_class=(
                    modern_row["mapped_babayan_class"]
                ),
                evidence_tier=modern_row["confidence"],
                temporal_eligibility="requires_historical_review",
            )

    name_to_index = {
        row["virus_name"]: index
        for index, row in audit.iterrows()
    }

    # Known pre-2018 cases.
    for name, (citation, host, reservoir_class) in PRE2018_KNOWN.items():
        index = name_to_index[name]

        set_values(
            audit,
            index,
            pre2018_evidence_status="qualifying_pre2018",
            pre2018_primary_citation=citation,
            post2018_evidence_status="not_temporal_resolution",
            host_taxon=host,
            mapped_babayan_class=reservoir_class,
            evidence_tier="pre2018",
            temporal_eligibility="exclude_pre2018_known",
            adjudication_notes=(
                "Qualifying host/reservoir evidence predates "
                "the temporal-validation cutoff."
            ),
        )

    # Manually reviewed cases that remain unresolved.
    for name, citation in MANUAL_UNRESOLVED.items():
        index = name_to_index[name]

        set_values(
            audit,
            index,
            pre2018_evidence_status="no_qualifying_resolution",
            post2018_evidence_status="still_unresolved_current",
            post2018_primary_citation=citation,
            temporal_eligibility="exclude_still_unresolved",
            adjudication_notes=(
                "Manual literature review found no Tier A/B "
                "reservoir-maintenance evidence."
            ),
        )

    # Post-2018 evidence that is suggestive but not strong enough.
    for name, info in SUPPORTIVE_POST2018.items():
        index = name_to_index[name]

        set_values(
            audit,
            index,
            pre2018_evidence_status="no_qualifying_pre2018_evidence",
            post2018_evidence_status=(
                "supportive_post2018_not_qualifying"
            ),
            post2018_primary_citation=info["citation"],
            evidence_publication_date=info["date"],
            host_taxon=info["host"],
            mapped_babayan_class=info["babayan_class"],
            evidence_tier=info["tier"],
            temporal_eligibility=(
                "exclude_insufficient_reservoir_evidence"
            ),
            adjudication_notes=info["note"],
        )

    # Pre-2018 suggestive host evidence prevents clean temporal use.
    for name, (citation, host, reservoir_class) in (
        PRE2018_SUGGESTIVE.items()
    ):
        index = name_to_index[name]

        set_values(
            audit,
            index,
            pre2018_evidence_status="suggestive_pre2018",
            pre2018_primary_citation=citation,
            post2018_evidence_status="no_clean_post2018_resolution",
            host_taxon=host,
            mapped_babayan_class=reservoir_class,
            temporal_eligibility="exclude_pre2018_host_evidence",
            adjudication_notes=(
                "Substantial host evidence already existed before "
                "2018, preventing a clean post-2018 resolution test."
            ),
        )

    # Host detections that do not establish reservoir maintenance.
    for name, (citation, host, reservoir_class) in (
        HOST_DETECTION_ONLY.items()
    ):
        index = name_to_index[name]

        set_values(
            audit,
            index,
            pre2018_evidence_status="host_detection_not_reservoir",
            pre2018_primary_citation=citation,
            post2018_evidence_status=(
                "insufficient_reservoir_evidence"
            ),
            host_taxon=host,
            mapped_babayan_class=reservoir_class,
            temporal_eligibility=(
                "exclude_insufficient_reservoir_evidence"
            ),
            adjudication_notes=(
                "Detection in the sampled host does not establish "
                "reservoir maintenance."
            ),
        )

    incomplete = audit[
        audit["temporal_eligibility"].eq("")
        | audit["temporal_eligibility"].eq(
            "requires_historical_review"
        )
    ]

    if len(incomplete):
        print("Incomplete Orphan adjudications:")

        print(
            incomplete[
                [
                    "virus_name",
                    "modern_ictv_id",
                    "temporal_eligibility",
                ]
            ].to_string(index=False)
        )

        raise SystemExit(1)

    audit.to_csv(
        AUDIT_PATH,
        index=False,
    )

    summary = (
        audit["temporal_eligibility"]
        .value_counts()
        .rename_axis("temporal_eligibility")
        .reset_index(name="n")
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    qualifying = audit[
        audit["temporal_eligibility"].eq(
            "include_temporal_validation"
        )
    ]

    print("Orphan evidence audit complete.")
    print(f"Viruses reviewed: {len(audit)}")
    print()

    print(summary.to_string(index=False))

    print()
    print(
        "New clean post-2018 temporal cases: "
        f"{len(qualifying)}"
    )

    print(
        "Saved: "
        "data/metadata/validation/"
        "orphan_reservoir_evidence_audit.csv"
    )

    print(
        "Saved: "
        "data/metadata/validation/"
        "orphan_reservoir_evidence_audit_summary.csv"
    )


if __name__ == "__main__":
    main()