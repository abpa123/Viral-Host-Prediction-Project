#!/usr/bin/env python3

import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


ROOT = Path(__file__).resolve().parents[1]

ORPHAN_AUDIT = (
    ROOT
    / "data/metadata/validation/orphan_reservoir_evidence_audit.csv"
)

MODERN = (
    ROOT
    / "data/metadata/validation/modern_reservoir_validation_set.csv"
)

INVENTORY = (
    ROOT
    / "data/metadata/original/original_virus_inventory.csv"
)

BENCHMARK = (
    ROOT
    / "data/metadata/modeling/reservoir_benchmark_folds.csv"
)

ESM_META = (
    ROOT
    / "data/metadata/modeling/babayan_esm2_t12_35m_run.csv"
)

TEMPORAL_IN = (
    ROOT
    / "results/temporal_validation_extension/in_scope_results.csv"
)

TEMPORAL_OUT = (
    ROOT
    / "results/temporal_validation_extension/out_of_scope_results.csv"
)

HPC = Path(
    os.path.expanduser(
        "~/Downloads/hpc_reservoir_model"
    )
)

REPRO = (
    ROOT
    / "data/metadata/reproducibility"
)

SNAP = REPRO / "snapshots"

EXPECTED_ROLES = {
    "primary_training": 437,
    "orphan_prediction": 69,
    "rare_host_prediction": 28,
    "missing_label": 2,
}

EXPECTED_BASELINE_BA = {
    ("2mer_16", "matched_random_370"): 0.532,
    ("2mer_16", "genus_holdout_370"): 0.174,
    ("2mer_16", "family_holdout_370"): 0.113,

    ("4mer_256", "matched_random_370"): 0.575,
    ("4mer_256", "genus_holdout_370"): 0.180,
    ("4mer_256", "family_holdout_370"): 0.125,

    ("esm2_480", "matched_random_370"): 0.589,
    ("esm2_480", "genus_holdout_370"): 0.224,
    ("esm2_480", "family_holdout_370"): 0.132,

    ("phylogenetic_neighborhood", "matched_random_370"): 0.612,
    ("phylogenetic_neighborhood", "genus_holdout_370"): 0.244,
    ("phylogenetic_neighborhood", "family_holdout_370"): 0.098,
}


def as_bool(value):
    if isinstance(value, bool):
        return value

    return str(value).strip().lower() == "true"


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def r_type7_quantile(values, p):
    x = sorted(
        float(value)
        for value in values
    )

    h = (len(x) - 1) * p
    lo = int(np.floor(h))
    hi = int(np.ceil(h))

    if lo == hi:
        return x[lo]

    return (
        x[lo]
        + (h - lo)
        * (x[hi] - x[lo])
    )


def apply_values(df, index, values):
    for key, value in values.items():
        df.at[index, key] = value


def orphan_manual_overrides():
    unresolved = (
        "No qualifying reservoir-maintenance "
        "evidence sufficient for temporal validation."
    )

    return {
        "Human enteric coronavirus strain 4408": {
            "pre2018_evidence_status":
                "qualifying_pre2018",
            "pre2018_primary_citation":
                "Knipe2013; modern validation curation",
            "post2018_evidence_status":
                "not_applicable_pre2018_known",
            "host_taxon":
                "Human",
            "mapped_babayan_class":
                "Primate",
            "evidence_tier":
                "pre2018",
            "temporal_eligibility":
                "exclude_pre2018_known",
            "adjudication_notes":
                "Independent curated evidence predates "
                "the temporal cutoff.",
        },

        "Alkhumra hemorrhagic fever virus": {
            "pre2018_evidence_status":
                "qualifying_pre2018",
            "pre2018_primary_citation":
                "Calisher2003; modern validation curation",
            "post2018_evidence_status":
                "not_applicable_pre2018_known",
            "host_taxon":
                "NonHumanPrimate",
            "mapped_babayan_class":
                "Primate",
            "evidence_tier":
                "pre2018",
            "temporal_eligibility":
                "exclude_pre2018_known",
            "adjudication_notes":
                "Independent curated evidence predates "
                "the temporal cutoff.",
        },

        "Middle East respiratory syndrome coronavirus": {
            "pre2018_evidence_status":
                "qualifying_pre2018",
            "pre2018_primary_citation":
                "10.3201/eid2008.140663",
            "post2018_evidence_status":
                "not_applicable_pre2018_known",
            "host_taxon":
                "Camelus dromedarius",
            "mapped_babayan_class":
                "Artiodactyl",
            "evidence_tier":
                "pre2018",
            "temporal_eligibility":
                "exclude_pre2018_known",
            "adjudication_notes":
                "MERS-CoV was isolated from dromedary "
                "camels before the 2018 cutoff.",
        },

        "Zika virus": {
            "pre2018_evidence_status":
                "qualifying_pre2018",
            "pre2018_primary_citation":
                "PMCID:PMC4861986",
            "post2018_evidence_status":
                "not_applicable_pre2018_known",
            "host_taxon":
                "NonHumanPrimate",
            "mapped_babayan_class":
                "Primate",
            "evidence_tier":
                "pre2018",
            "temporal_eligibility":
                "exclude_pre2018_known",
            "adjudication_notes":
                "A sylvatic nonhuman-primate cycle "
                "was established in the literature "
                "before the temporal cutoff.",
        },

        "Brazoran virus": {
            "pre2018_evidence_status":
                "no_qualifying_pre2018_evidence",
            "post2018_evidence_status":
                "still_unresolved_current",
            "post2018_primary_citation":
                "10.4269/ajtmh.23-0799",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "2024 field/vector-host study states "
                "that the vertebrate host range remains "
                "undefined. " + unresolved,
        },

        "Murrumbidgee virus": {
            "pre2018_evidence_status":
                "mosquito_association_only_pre2018",
            "pre2018_primary_citation":
                "PMCID:PMC3870893",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Originally characterized from "
                "Anopheles mosquito pools; no qualifying "
                "vertebrate reservoir evidence identified.",
        },

        "Maprik virus": {
            "pre2018_evidence_status":
                "mosquito_association_only_pre2018",
            "pre2018_primary_citation":
                "PMCID:PMC4294684",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Historical isolation was from "
                "mosquitoes; no qualifying vertebrate "
                "reservoir-maintenance evidence identified.",
        },

        "Spondweni virus": {
            "pre2018_evidence_status":
                "no_qualifying_pre2018_evidence",
            "post2018_evidence_status":
                "still_unresolved_current",
            "post2018_primary_citation":
                "PMCID:PMC6106418",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Vertebrate host remains unknown; "
                "serologic detections are insufficient "
                "for reservoir assignment.",
        },

        "Spanish goat encephalitis virus": {
            "pre2018_evidence_status":
                "suggestive_pre2018",
            "pre2018_primary_citation":
                "PMID:28433396",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "2017 work explicitly noted uncertainty "
                "over the primary host despite goat/sheep "
                "susceptibility.",
        },

        "Bas-Congo virus": {
            "pre2018_evidence_status":
                "no_qualifying_pre2018_evidence",
            "pre2018_primary_citation":
                "10.1371/journal.ppat.1002924",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Natural animal reservoir and route of "
                "transmission remain unresolved.",
        },

        "Wongabel virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1016/j.virol.2008.03.004",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Virus was isolated from biting midges; "
                "no qualifying vertebrate reservoir "
                "evidence identified.",
        },

        "Curionopolis virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1007/s00705-006-0812-1",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Natural isolation was from Culicoides; "
                "experimental mouse infection does not "
                "establish a reservoir.",
        },

        "Oak-Vale virus": {
            "pre2018_evidence_status":
                "suggestive_pre2018",
            "pre2018_primary_citation":
                "PMID:21740935",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Pre-2018 work suggested vertebrate "
                "hosts, including pigs, but did not "
                "establish reservoir maintenance.",
        },

        "Obodhiang virus": {
            "pre2018_evidence_status":
                "no_qualifying_pre2018_evidence",
            "post2018_evidence_status":
                "supportive_post2018_not_qualifying",
            "post2018_primary_citation":
                "10.1016/j.virusres.2022.198739",
            "evidence_publication_date":
                "2022-05",
            "host_taxon":
                "Cattle",
            "mapped_babayan_class":
                "Artiodactyl",
            "evidence_tier":
                "C",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "Detected in Ugandan cattle in 2022, "
                "but the study provides supportive host "
                "association rather than strong evidence "
                "of reservoir maintenance.",
        },

        "Moussa virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1016/j.virusres.2009.09.013",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Isolated from Culex mosquitoes; "
                "no qualifying vertebrate reservoir "
                "evidence identified.",
        },

        "Malpais Spring virus": {
            "pre2018_evidence_status":
                "suggestive_pre2018",
            "pre2018_primary_citation":
                "10.4269/ajtmh.1988.39.586",
            "post2018_evidence_status":
                "no_clean_post2018_resolution",
            "host_taxon":
                "Ungulates",
            "mapped_babayan_class":
                "Artiodactyl",
            "temporal_eligibility":
                "exclude_pre2018_host_evidence",
            "adjudication_notes":
                "Field serology in 1988 already implicated "
                "mule deer, pronghorn and gemsbok as hosts, "
                "so this is not a clean post-2018 resolution.",
        },

        "Xiburema virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1128/genomeA.00454-14",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Characterized from mosquitoes; no "
                "qualifying vertebrate reservoir evidence.",
        },

        "Arboretum virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1099/vir.0.058685-0",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Original study states that vertebrate "
                "host range and epidemiology were unknown.",
        },

        "Puerto Almendras virus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1099/vir.0.058685-0",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Original study states that vertebrate "
                "host range and epidemiology were unknown.",
        },

        "Long Island tick rhabdovirus": {
            "pre2018_evidence_status":
                "arthropod_association_only_pre2018",
            "pre2018_primary_citation":
                "10.1186/1743-422X-11-26",
            "post2018_evidence_status":
                "still_unresolved_current",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Detected in Amblyomma americanum ticks; "
                "no qualifying vertebrate reservoir "
                "evidence identified.",
        },

        "Mokola virus": {
            "pre2018_evidence_status":
                "suggestive_pre2018",
            "pre2018_primary_citation":
                "historical shrew/rodent isolations",
            "post2018_evidence_status":
                "supportive_post2018_not_qualifying",
            "post2018_primary_citation":
                "PMID:34342470",
            "evidence_publication_date":
                "2021",
            "host_taxon":
                "Gerbilliscus leucogaster",
            "mapped_babayan_class":
                "Rodent",
            "evidence_tier":
                "C",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "High 2021 gerbil seropositivity supports "
                "a rodent hypothesis, but the study itself "
                "states that the reservoir remains unknown "
                "and notes possible serologic cross-reactivity.",
        },

        "Barmah Forest virus": {
            "pre2018_evidence_status":
                "suggestive_pre2018",
            "pre2018_primary_citation":
                "PMCID:PMC3730995",
            "post2018_evidence_status":
                "still_unresolved_current",
            "post2018_primary_citation":
                "Victoria Health: Barmah Forest virus disease",
            "temporal_eligibility":
                "exclude_still_unresolved",
            "adjudication_notes":
                "Marsupials and birds have been proposed, "
                "but the natural reservoir remains "
                "unestablished.",
        },

        "Bastrovirus-like_virus/VietNam/Bat/17819_21": {
            "pre2018_evidence_status":
                "host_detection_not_reservoir",
            "pre2018_primary_citation":
                "PMID:29644096",
            "post2018_evidence_status":
                "insufficient_reservoir_evidence",
            "host_taxon":
                "Chiroptera",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "Bat-associated sequence detection does "
                "not establish reservoir maintenance.",
        },

        "Bastrovirus BAS-2": {
            "pre2018_evidence_status":
                "host_detection_not_reservoir",
            "pre2018_primary_citation":
                "PMID:29644096",
            "post2018_evidence_status":
                "insufficient_reservoir_evidence",
            "host_taxon":
                "Chiroptera",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "Bat-associated sequence detection does "
                "not establish reservoir maintenance.",
        },

        "Bastrovirus/VietNam/Porcine/17489_85": {
            "pre2018_evidence_status":
                "host_detection_not_reservoir",
            "pre2018_primary_citation":
                "PMID:29644096",
            "post2018_evidence_status":
                "insufficient_reservoir_evidence",
            "host_taxon":
                "Sus scrofa",
            "mapped_babayan_class":
                "Artiodactyl",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "Porcine-associated sequence detection "
                "does not establish reservoir maintenance.",
        },

        "Astrovirus Er/SZAL6/HUN/2011": {
            "pre2018_evidence_status":
                "host_detection_not_reservoir",
            "pre2018_primary_citation":
                "PMID:26096774",
            "post2018_evidence_status":
                "insufficient_reservoir_evidence",
            "host_taxon":
                "Coracias garrulus",
            "mapped_babayan_class":
                "Neoaves",
            "temporal_eligibility":
                "exclude_insufficient_reservoir_evidence",
            "adjudication_notes":
                "Detected in a European roller, but the "
                "original study explicitly called for "
                "further work to determine the natural "
                "host range and origin.",
        },
    }


def finalize_orphan_audit():
    audit = pd.read_csv(
        ORPHAN_AUDIT,
        dtype=str,
        keep_default_na=False,
    )

    modern = pd.read_csv(
        MODERN,
        dtype=str,
        keep_default_na=False,
    )

    if len(audit) != 69:
        raise ValueError(
            f"Expected 69 orphan rows; found {len(audit)}"
        )

    modern_by_id = {
        row["ictv_id"]: row
        for _, row in modern.iterrows()
        if row["ictv_id"]
    }

    target_columns = [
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

    for column in target_columns:
        audit[column] = ""

    manual = orphan_manual_overrides()

    unmatched = []

    for index, row in audit.iterrows():
        ictv_id = row["modern_ictv_id"]
        virus_name = row["virus_name"]

        modern_row = modern_by_id.get(
            ictv_id
        )

        if modern_row is not None:
            status = (
                modern_row[
                    "validation_status"
                ]
                .strip()
                .lower()
            )

            if status == "unresolved":
                apply_values(
                    audit,
                    index,
                    {
                        "pre2018_evidence_status":
                            "not_required_after_current_unresolved_screen",
                        "post2018_evidence_status":
                            "still_unresolved_current",
                        "post2018_primary_citation":
                            "none_qualifying_identified_in_modern_validation",
                        "temporal_eligibility":
                            "exclude_still_unresolved",
                        "adjudication_notes":
                            "Independent modern reservoir "
                            "validation found no qualifying "
                            "reservoir-maintenance evidence. "
                            "Because the virus remains unresolved "
                            "under the frozen evidence criterion, "
                            "its exact pre-2018 status cannot make "
                            "it eligible as a post-2018 resolution.",
                    },
                )

            elif status == "accepted":
                apply_values(
                    audit,
                    index,
                    {
                        "post2018_evidence_status":
                            "current_reservoir_label_available",
                        "host_taxon":
                            modern_row[
                                "host_taxon"
                            ],
                        "mapped_babayan_class":
                            modern_row[
                                "mapped_babayan_class"
                            ],
                        "evidence_tier":
                            modern_row[
                                "confidence"
                            ],
                        "temporal_eligibility":
                            "requires_pre2018_adjudication",
                        "adjudication_notes":
                            "Modern validation contains an "
                            "accepted reservoir label; historical "
                            "timing requires adjudication.",
                    },
                )

        elif virus_name not in manual:
            unmatched.append(
                virus_name
            )

    if unmatched:
        raise ValueError(
            "Orphan rows absent from modern validation "
            "and manual review: "
            + "; ".join(unmatched)
        )

    name_to_index = {
        row["virus_name"]: index
        for index, row in audit.iterrows()
    }

    missing_manual_names = (
        set(manual)
        - set(name_to_index)
    )

    if missing_manual_names:
        raise ValueError(
            "Manual-review names absent from audit: "
            + "; ".join(
                sorted(missing_manual_names)
            )
        )

    for virus_name, values in manual.items():
        apply_values(
            audit,
            name_to_index[virus_name],
            values,
        )

    unresolved_final = audit[
        audit[
            "temporal_eligibility"
        ].eq("")
    ]

    if len(unresolved_final):
        raise ValueError(
            "Incomplete Orphan adjudication: "
            + "; ".join(
                unresolved_final[
                    "virus_name"
                ].tolist()
            )
        )

    audit.to_csv(
        ORPHAN_AUDIT,
        index=False,
    )

    summary = (
        audit[
            "temporal_eligibility"
        ]
        .value_counts()
        .rename_axis(
            "temporal_eligibility"
        )
        .reset_index(
            name="n"
        )
    )

    summary.to_csv(
        REPRO
        / "orphan_audit_summary.csv",
        index=False,
    )

    return audit, summary


def copy_snapshot(source, destination_name):
    source = Path(source)

    if not source.exists():
        raise FileNotFoundError(
            source
        )

    destination = (
        SNAP
        / destination_name
    )

    shutil.copyfile(
        source,
        destination,
    )

    return destination


def build_reproducibility_package():
    REPRO.mkdir(
        parents=True,
        exist_ok=True,
    )

    SNAP.mkdir(
        parents=True,
        exist_ok=True,
    )

    core = {
        "baseline_4mer_summary.csv":
            ROOT
            / "results/reservoir_baseline_nested_tuning/evaluation_summary.csv",

        "baseline_esm2_summary.csv":
            ROOT
            / "results/reservoir_esm2_baseline/evaluation_summary.csv",

        "baseline_pn_summary.csv":
            ROOT
            / "results/reservoir_babayan_pn/evaluation_summary.csv",

        "baseline_2mer_summary.csv":
            ROOT
            / "results/methodology_robustness/dinucleotide_baseline.csv",

        "modern_bps_with_novelty.csv":
            ROOT
            / "results/methodology_robustness/modern_bps_with_novelty.csv",

        "modern_bps_operating_points.csv":
            ROOT
            / "results/methodology_robustness/modern_bps_operating_points.csv",

        "modern_bps_novelty_summary.csv":
            ROOT
            / "results/methodology_robustness/modern_bps_novelty_summary.csv",

        "modern_bps_risk_coverage.csv":
            ROOT
            / "results/methodology_robustness/modern_bps_risk_coverage.csv",

        "adaptive_policy_comparison.csv":
            ROOT
            / "results/methodology_robustness/adaptive_policy_comparison.csv",

        "adaptive_policy_per_virus.csv":
            ROOT
            / "results/adaptive_reservoir_policy/adaptive_policy_per_virus.csv",

        "temporal_extension_in_scope.csv":
            TEMPORAL_IN,

        "temporal_extension_out_of_scope.csv":
            TEMPORAL_OUT,
    }

    copied = []

    for name, source in core.items():
        copied.append(
            copy_snapshot(
                source,
                name,
            )
        )

    optional_dirs = [
        (
            ROOT
            / "results/adaptive_reservoir_policy",
            "adaptive",
        ),
        (
            ROOT
            / "results/methodology_robustness",
            "robustness",
        ),
        (
            ROOT
            / "results/modern_bps_reliability",
            "bps",
        ),
    ]

    for directory, prefix in optional_dirs:
        if not directory.exists():
            continue

        for source in sorted(
            directory.glob("*.csv")
        ):
            if source.stat().st_size > (
                10 * 1024 * 1024
            ):
                continue

            destination = (
                SNAP
                / f"{prefix}__{source.name}"
            )

            if destination.exists():
                continue

            shutil.copyfile(
                source,
                destination,
            )

            copied.append(
                destination
            )

    checkpoint = (
        HPC
        / "checkpoint_accuracy_by_run.csv"
    )

    if not checkpoint.exists():
        raise FileNotFoundError(
            checkpoint
        )

    run_accuracy = pd.read_csv(
        checkpoint
    )

    if not {
        "run",
        "accuracy",
    }.issubset(
        run_accuracy.columns
    ):
        raise ValueError(
            "Unexpected HPC checkpoint schema"
        )

    cutoff = r_type7_quantile(
        run_accuracy["accuracy"],
        0.75,
    )

    run_accuracy["retained_top_quartile"] = (
        run_accuracy["accuracy"]
        >= cutoff
    )

    run_accuracy = (
        run_accuracy
        .sort_values("run")
        .reset_index(drop=True)
    )

    run_accuracy.to_csv(
        REPRO
        / "hpc_run_selection_manifest.csv",
        index=False,
    )

    retained_runs = (
        run_accuracy.loc[
            run_accuracy[
                "retained_top_quartile"
            ],
            "run",
        ]
        .astype(int)
        .tolist()
    )

    hash_rows = [
        {
            "type": "checkpoint",
            "run": "",
            "path":
                str(
                    checkpoint.relative_to(
                        HPC
                    )
                ),
            "size_bytes":
                checkpoint.stat().st_size,
            "sha256":
                sha256(checkpoint),
        }
    ]

    test_prediction_files = sorted(
        HPC.glob(
            "TestPred_*_.csv"
        )
    )

    for path in test_prediction_files:
        hash_rows.append(
            {
                "type":
                    "held_out_test_prediction",
                "run":
                    path.stem
                    .replace(
                        "TestPred_",
                        ""
                    )
                    .replace(
                        "_",
                        ""
                    ),
                "path":
                    path.name,
                "size_bytes":
                    path.stat().st_size,
                "sha256":
                    sha256(path),
            }
        )

    missing_modern = []

    for run in retained_runs:
        path = (
            HPC
            / f"Modern_ReservoirPred_{run}.csv"
        )

        if not path.exists():
            missing_modern.append(
                run
            )
            continue

        hash_rows.append(
            {
                "type":
                    "retained_modern_prediction",
                "run":
                    run,
                "path":
                    path.name,
                "size_bytes":
                    path.stat().st_size,
                "sha256":
                    sha256(path),
            }
        )

    pd.DataFrame(
        hash_rows
    ).to_csv(
        REPRO
        / "hpc_prediction_file_hashes.csv",
        index=False,
    )

    metadata = {
        "hpc_directory":
            str(HPC),

        "completed_runs":
            int(
                len(run_accuracy)
            ),

        "top_quartile_cutoff":
            float(cutoff),

        "retained_runs":
            int(
                sum(
                    run_accuracy[
                        "retained_top_quartile"
                    ]
                )
            ),

        "held_out_test_prediction_files":
            len(test_prediction_files),

        "missing_retained_modern_prediction_runs":
            missing_modern,

        "python_version":
            platform.python_version(),

        "pandas_version":
            pd.__version__,

        "numpy_version":
            np.__version__,

        "sklearn_version":
            sklearn.__version__,

        "git_head_before_closeout_commit":
            subprocess.check_output(
                [
                    "git",
                    "rev-parse",
                    "HEAD",
                ],
                cwd=ROOT,
                text=True,
            ).strip(),

        "note":
            (
                "Raw HPC prediction files remain external "
                "to Git. This package archives their run "
                "selection, SHA-256 hashes, and the compact "
                "derived per-virus/result tables needed to "
                "reproduce manuscript statistics."
            ),
    }

    with (
        REPRO
        / "methodology_closeout_metadata.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
            sort_keys=True,
        )

    return {
        "cutoff": cutoff,
        "run_accuracy": run_accuracy,
        "retained_runs":
            retained_runs,
        "test_prediction_files":
            test_prediction_files,
        "missing_modern":
            missing_modern,
        "copied":
            copied,
    }


def build_headline_metrics():
    rows = []

    four = pd.read_csv(
        SNAP
        / "baseline_4mer_summary.csv"
    )

    four = four[
        four[
            "representation"
        ].eq("4mer_256")
    ]

    for evaluation in [
        "matched_random_370",
        "genus_holdout_370",
        "family_holdout_370",
    ]:
        row = four[
            four[
                "evaluation"
            ].eq(evaluation)
        ].iloc[0]

        rows.append(
            {
                "representation":
                    "4mer_256",
                "evaluation":
                    evaluation,
                "n":
                    row.get(
                        "n_test_total",
                        np.nan,
                    ),
                "accuracy":
                    row["accuracy"],
                "balanced_accuracy":
                    row[
                        "balanced_accuracy"
                    ],
                "macro_f1":
                    row["macro_f1"],
            }
        )

    esm = pd.read_csv(
        SNAP
        / "baseline_esm2_summary.csv"
    )

    eval_map = {
        "matched_random":
            "matched_random_370",
        "genus_holdout":
            "genus_holdout_370",
        "family_holdout":
            "family_holdout_370",
    }

    for source_eval, target_eval in (
        eval_map.items()
    ):
        row = esm[
            esm["evaluation"].eq(
                source_eval
            )
        ].iloc[0]

        rows.append(
            {
                "representation":
                    "esm2_480",
                "evaluation":
                    target_eval,
                "n":
                    row[
                        "n_test_total"
                    ],
                "accuracy":
                    row["accuracy"],
                "balanced_accuracy":
                    row[
                        "balanced_accuracy"
                    ],
                "macro_f1":
                    row["macro_f1"],
            }
        )

    pn = pd.read_csv(
        SNAP
        / "baseline_pn_summary.csv"
    )

    for source_eval, target_eval in (
        eval_map.items()
    ):
        row = pn[
            pn["evaluation"].eq(
                source_eval
            )
        ].iloc[0]

        rows.append(
            {
                "representation":
                    "phylogenetic_neighborhood",
                "evaluation":
                    target_eval,
                "n":
                    row[
                        "n_test_total"
                    ],
                "accuracy":
                    row["accuracy"],
                "balanced_accuracy":
                    row[
                        "balanced_accuracy"
                    ],
                "macro_f1":
                    row["macro_f1"],
            }
        )

    dinuc = pd.read_csv(
        SNAP
        / "baseline_2mer_summary.csv"
    )

    for evaluation in [
        "matched_random_370",
        "genus_holdout_370",
        "family_holdout_370",
    ]:
        row = dinuc[
            dinuc[
                "evaluation"
            ].eq(evaluation)
        ].iloc[0]

        rows.append(
            {
                "representation":
                    "2mer_16",
                "evaluation":
                    evaluation,
                "n":
                    row.get(
                        "n_test_total",
                        np.nan,
                    ),
                "accuracy":
                    row["accuracy"],
                "balanced_accuracy":
                    row[
                        "balanced_accuracy"
                    ],
                "macro_f1":
                    row["macro_f1"],
            }
        )

    metrics = pd.DataFrame(
        rows
    )

    metrics.to_csv(
        REPRO
        / "headline_generalization_metrics.csv",
        index=False,
    )

    return metrics


def run_integrity_audit(
    orphan_audit,
    repro_info,
    headline,
):
    checks = []

    def check(name, passed, detail):
        checks.append(
            {
                "check":
                    name,
                "status":
                    (
                        "PASS"
                        if bool(passed)
                        else "FAIL"
                    ),
                "detail":
                    str(detail),
            }
        )

    inventory = pd.read_csv(
        INVENTORY
    )

    role_counts = (
        inventory[
            "original_model_role"
        ]
        .value_counts()
        .to_dict()
    )

    check(
        "original_cohort_counts",
        role_counts
        == EXPECTED_ROLES,
        role_counts,
    )

    benchmark = pd.read_csv(
        BENCHMARK
    )

    eligible = benchmark[
        benchmark[
            "taxonomy_holdout_eligible"
        ]
        .map(as_bool)
    ]

    check(
        "benchmark_total_437",
        len(benchmark) == 437,
        len(benchmark),
    )

    check(
        "taxonomy_eligible_370",
        len(eligible) == 370,
        len(eligible),
    )

    genus_grouped = (
        eligible
        .groupby(
            "virus_genus",
            dropna=False,
        )[
            "genus_fold"
        ]
        .nunique(
            dropna=True
        )
        .max()
    )

    family_grouped = (
        eligible
        .groupby(
            "virus_family",
            dropna=False,
        )[
            "family_fold"
        ]
        .nunique(
            dropna=True
        )
        .max()
    )

    check(
        "genus_holdout_no_group_leakage",
        genus_grouped == 1,
        f"max folds/genus={genus_grouped}",
    )

    check(
        "family_holdout_no_group_leakage",
        family_grouped == 1,
        f"max folds/family={family_grouped}",
    )

    for column in [
        "random_fold",
        "genus_fold",
        "family_fold",
    ]:
        values = sorted(
            pd.to_numeric(
                (
                    benchmark[
                        column
                    ]
                    if column
                    == "random_fold"
                    else eligible[
                        column
                    ]
                ),
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )

        check(
            f"{column}_has_five_folds",
            values
            == [1, 2, 3, 4, 5],
            values,
        )

    modern = pd.read_csv(
        MODERN
    )

    accepted = modern[
        modern[
            "validation_status"
        ].eq("accepted")
    ]

    strict = accepted[
        accepted[
            "eligible_exact_species_holdout"
        ]
        .map(as_bool)
    ]

    check(
        "modern_accepted_92",
        len(accepted) == 92,
        len(accepted),
    )

    check(
        "strict_exact_species_holdout_36",
        len(strict) == 36,
        len(strict),
    )

    check(
        "orphan_audit_69",
        len(orphan_audit) == 69,
        len(orphan_audit),
    )

    blank_orphans = int(
        orphan_audit[
            "temporal_eligibility"
        ]
        .eq("")
        .sum()
    )

    check(
        "orphan_audit_complete",
        blank_orphans == 0,
        f"blank eligibility rows={blank_orphans}",
    )

    run_manifest = (
        repro_info[
            "run_accuracy"
        ]
    )

    retained_n = int(
        run_manifest[
            "retained_top_quartile"
        ].sum()
    )

    check(
        "hpc_completed_runs_263",
        len(run_manifest) == 263,
        len(run_manifest),
    )

    check(
        "hpc_retained_runs_73",
        retained_n == 73,
        retained_n,
    )

    check(
        "hpc_top_quartile_cutoff",
        abs(
            repro_info["cutoff"]
            - 0.646153846154
        ) < 1e-12,
        f"{repro_info['cutoff']:.12f}",
    )

    check(
        "hpc_test_prediction_files_263",
        len(
            repro_info[
                "test_prediction_files"
            ]
        ) == 263,
        len(
            repro_info[
                "test_prediction_files"
            ]
        ),
    )

    check(
        "retained_modern_predictions_present",
        not repro_info[
            "missing_modern"
        ],
        repro_info[
            "missing_modern"
        ],
    )

    esm_meta = pd.read_csv(
        ESM_META
    ).iloc[0]

    check(
        "esm2_model_identity",
        (
            esm_meta[
                "model_name"
            ]
            == "facebook/esm2_t12_35M_UR50D"
            and int(
                esm_meta[
                    "embedding_dimension"
                ]
            )
            == 480
            and str(
                esm_meta[
                    "model_commit"
                ]
            )
            == "6fbf070e65b0b7291e7bbcd451118c216cff79d8"
        ),
        (
            f"{esm_meta['model_name']} "
            f"{esm_meta['model_commit']}"
        ),
    )

    for (
        representation,
        evaluation,
    ), expected in (
        EXPECTED_BASELINE_BA.items()
    ):
        subset = headline[
            headline[
                "representation"
            ].eq(
                representation
            )
            & headline[
                "evaluation"
            ].eq(
                evaluation
            )
        ]

        if len(subset) != 1:
            check(
                (
                    "headline_"
                    + representation
                    + "_"
                    + evaluation
                ),
                False,
                f"rows={len(subset)}",
            )
            continue

        actual = float(
            subset.iloc[0][
                "balanced_accuracy"
            ]
        )

        check(
            (
                "headline_"
                + representation
                + "_"
                + evaluation
            ),
            round(
                actual,
                3,
            )
            == round(
                expected,
                3,
            ),
            f"BA={actual:.6f}",
        )

    bps = pd.read_csv(
        SNAP
        / "modern_bps_with_novelty.csv"
    )

    novelty_counts = (
        bps[
            "novelty"
        ]
        .value_counts()
        .to_dict()
    )

    check(
        "modern_bps_n_92",
        len(bps) == 92,
        len(bps),
    )

    check(
        "novelty_strata_counts",
        novelty_counts
        == {
            "species_overlap": 56,
            "new_species_same_genus": 25,
            "unseen_genus_same_family": 7,
            "unseen_family": 4,
        },
        novelty_counts,
    )

    operating = pd.read_csv(
        SNAP
        / "modern_bps_operating_points.csv"
    )

    thresholds = sorted(
        operating[
            "threshold"
        ]
        .astype(float)
        .tolist()
    )

    check(
        "frozen_bps_thresholds",
        np.allclose(
            thresholds,
            [0.80, 0.90],
        ),
        thresholds,
    )

    auc = float(
        operating[
            "bps_correctness_auroc"
        ].iloc[0]
    )

    check(
        "bps_correctness_auroc",
        round(
            auc,
            3,
        )
        == 0.764,
        f"{auc:.6f}",
    )

    adaptive = pd.read_csv(
        SNAP
        / "adaptive_policy_per_virus.csv"
    )

    check(
        "adaptive_policy_n_437",
        len(adaptive) == 437,
        len(adaptive),
    )

    adaptive_summary = []

    for threshold in [
        0.80,
        0.90,
    ]:
        fine = adaptive[
            adaptive[
                "fine_bps"
            ]
            >= threshold
        ]

        accepted_policy = adaptive[
            (
                adaptive[
                    "fine_bps"
                ]
                >= threshold
            )
            | (
                adaptive[
                    "broad_bps"
                ]
                >= threshold
            )
        ]

        fine_correct = int(
            fine[
                "fine_correct"
            ]
            .map(as_bool)
            .sum()
        )

        adaptive_correct = 0

        for _, row in (
            accepted_policy
            .iterrows()
        ):
            if (
                float(
                    row["fine_bps"]
                )
                >= threshold
            ):
                adaptive_correct += int(
                    as_bool(
                        row[
                            "fine_correct"
                        ]
                    )
                )
            else:
                adaptive_correct += int(
                    as_bool(
                        row[
                            "broad_correct"
                        ]
                    )
                )

        adaptive_summary.append(
            {
                "threshold":
                    threshold,
                "fine_n":
                    len(fine),
                "fine_correct":
                    fine_correct,
                "adaptive_n":
                    len(
                        accepted_policy
                    ),
                "adaptive_correct":
                    adaptive_correct,
            }
        )

    adaptive_summary_df = (
        pd.DataFrame(
            adaptive_summary
        )
    )

    adaptive_summary_df.to_csv(
        REPRO
        / "adaptive_policy_recomputed_summary.csv",
        index=False,
    )

    expected_adaptive = {
        0.80: (233, 359),
        0.90: (181, 321),
    }

    for row in (
        adaptive_summary_df
        .itertuples(
            index=False
        )
    ):
        expected = (
            expected_adaptive[
                row.threshold
            ]
        )

        check(
            (
                "adaptive_counts_"
                f"{row.threshold:.2f}"
            ),
            (
                row.fine_n
                == expected[0]
                and row.adaptive_n
                == expected[1]
            ),
            (
                f"fine={row.fine_n}, "
                f"adaptive={row.adaptive_n}"
            ),
        )

    temporal_in = pd.read_csv(
        TEMPORAL_IN
    )

    temporal_out = pd.read_csv(
        TEMPORAL_OUT
    )

    check(
        "prediction_blind_temporal_in_scope_n_7",
        len(temporal_in) == 7,
        len(temporal_in),
    )

    check(
        "prediction_blind_out_of_scope_n_2",
        len(temporal_out) == 2,
        len(temporal_out),
    )

    check(
        "temporal_predictions_available_7_of_7",
        temporal_in[
            "prediction_available"
        ]
        .map(as_bool)
        .sum()
        == 7,
        int(
            temporal_in[
                "prediction_available"
            ]
            .map(as_bool)
            .sum()
        ),
    )

    check(
        "temporal_raw_fine_correct_4_of_7",
        temporal_in[
            "fine_correct"
        ]
        .map(as_bool)
        .sum()
        == 4,
        int(
            temporal_in[
                "fine_correct"
            ]
            .map(as_bool)
            .sum()
        ),
    )

    for threshold in [
        "0.80",
        "0.90",
    ]:
        resolution = (
            temporal_in[
                f"adaptive_{threshold}_resolution"
            ]
        )

        correct = (
            temporal_in[
                f"adaptive_{threshold}_correct"
            ]
            .map(as_bool)
        )

        check(
            (
                "temporal_adaptive_"
                + threshold
                + "_7_of_7"
            ),
            (
                (
                    resolution
                    != "abstain"
                ).sum()
                == 7
                and correct.sum()
                == 7
            ),
            (
                f"accepted="
                f"{int((resolution != 'abstain').sum())}, "
                f"correct={int(correct.sum())}"
            ),
        )

        out_abstain = (
            temporal_out[
                f"adaptive_{threshold}_abstained"
            ]
            .map(as_bool)
            .sum()
        )

        check(
            (
                "out_of_scope_"
                + threshold
                + "_behavior_recorded"
            ),
            out_abstain == 0,
            (
                f"abstained="
                f"{int(out_abstain)}/2; "
                "both backed off to broad Mammal"
            ),
        )

    source_text = {
        "adaptive":
            (
                ROOT
                / "src/33_evaluate_adaptive_reservoir_policy.py"
            ).read_text(),

        "robustness":
            (
                ROOT
                / "src/37_run_methodology_robustness.py"
            ).read_text(),

        "temporal":
            (
                ROOT
                / "src/38_evaluate_temporal_extension.py"
            ).read_text(),
    }

    check(
        "adaptive_seed_and_bootstrap_frozen",
        (
            "SEED = 20260913"
            in source_text[
                "adaptive"
            ]
            and "N_BOOT = 5000"
            in source_text[
                "adaptive"
            ]
            and "THRESHOLDS = (0.80, 0.90)"
            in source_text[
                "adaptive"
            ]
        ),
        "SEED=20260913; N_BOOT=5000; thresholds=.80/.90",
    )

    check(
        "robustness_seed_and_bootstrap_frozen",
        (
            "SEED = 20260920"
            in source_text[
                "robustness"
            ]
            and "N_BOOT = 5000"
            in source_text[
                "robustness"
            ]
            and "THRESHOLDS = (0.80, 0.90)"
            in source_text[
                "robustness"
            ]
        ),
        "SEED=20260920; N_BOOT=5000; thresholds=.80/.90",
    )

    hash_paths = [
        ROOT
        / "docs/frozen_analysis_plan.md",

        ROOT
        / "data/metadata/validation/temporal_validation_extension_frozen.csv",

        ROOT
        / "data/metadata/validation/temporal_out_of_scope_extension_frozen.csv",

        ROOT
        / "src/33_evaluate_adaptive_reservoir_policy.py",

        ROOT
        / "src/37_run_methodology_robustness.py",

        ROOT
        / "src/38_evaluate_temporal_extension.py",

        ROOT
        / "src/39_finalize_methodology_closeout.py",

        ORPHAN_AUDIT,
    ]

    hash_rows = []

    for path in hash_paths:
        hash_rows.append(
            {
                "path":
                    str(
                        path.relative_to(
                            ROOT
                        )
                    ),
                "sha256":
                    sha256(path),
            }
        )

    pd.DataFrame(
        hash_rows
    ).to_csv(
        REPRO
        / "frozen_analysis_file_hashes.csv",
        index=False,
    )

    report = pd.DataFrame(
        checks
    )

    report.to_csv(
        REPRO
        / "final_integrity_audit.csv",
        index=False,
    )

    failures = report[
        report[
            "status"
        ].eq("FAIL")
    ]

    return report, failures


def main():
    REPRO.mkdir(
        parents=True,
        exist_ok=True,
    )

    SNAP.mkdir(
        parents=True,
        exist_ok=True,
    )

    orphan_audit, orphan_summary = (
        finalize_orphan_audit()
    )

    repro_info = (
        build_reproducibility_package()
    )

    headline = (
        build_headline_metrics()
    )

    report, failures = (
        run_integrity_audit(
            orphan_audit,
            repro_info,
            headline,
        )
    )

    print(
        "Final methodology closeout"
    )

    print(
        f"Integrity checks: "
        f"{(report['status'] == 'PASS').sum()}/"
        f"{len(report)} PASS"
    )

    print()
    print(
        "Orphan audit:"
    )

    for row in (
        orphan_summary
        .itertuples(
            index=False
        )
    ):
        print(
            f"  {row.temporal_eligibility}: "
            f"{row.n}"
        )

    print()
    print(
        "Generalization balanced accuracy:"
    )

    for row in (
        headline
        .itertuples(
            index=False
        )
    ):
        print(
            f"  {row.representation} "
            f"{row.evaluation}: "
            f"{row.balanced_accuracy:.3f}"
        )

    print()
    print(
        f"HPC: "
        f"{len(repro_info['run_accuracy'])} runs, "
        f"{len(repro_info['retained_runs'])} "
        f"globally retained"
    )

    print(
        "Reproducibility package: "
        "data/metadata/reproducibility/"
    )

    if len(failures):
        print()
        print("FAILED CHECKS:")

        for row in (
            failures
            .itertuples(
                index=False
            )
        ):
            print(
                f"  {row.check}: "
                f"{row.detail}"
            )

        raise SystemExit(1)

    print()
    print(
        "METHODOLOGY CLOSEOUT: PASS"
    )


if __name__ == "__main__":
    main()
