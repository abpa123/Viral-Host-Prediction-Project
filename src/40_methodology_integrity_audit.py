#!/usr/bin/env python3
"""Package reproducibility metadata and run the final methodology audit."""

from pathlib import Path
import hashlib
import json
import os
import platform
import shutil

import numpy as np
import pandas as pd
import sklearn


ROOT = Path(__file__).resolve().parents[1]
HPC = Path(os.path.expanduser("~/Downloads/hpc_reservoir_model"))

REPRO = ROOT / "data/metadata/reproducibility"
SNAP = REPRO / "results"

INVENTORY = ROOT / "data/metadata/original/original_virus_inventory.csv"
BENCHMARK = ROOT / "data/metadata/modeling/reservoir_benchmark_folds.csv"
MODERN = ROOT / "data/metadata/validation/modern_reservoir_validation_set.csv"
ORPHAN = ROOT / "data/metadata/validation/orphan_reservoir_evidence_audit.csv"
ESM_META = ROOT / "data/metadata/modeling/babayan_esm2_t12_35m_run.csv"

TEMP_IN = ROOT / "results/temporal_validation_extension/in_scope_results.csv"
TEMP_OUT = ROOT / "results/temporal_validation_extension/out_of_scope_results.csv"

SUMMARY_FILES = {
    "4mer_summary.csv":
        ROOT / "results/reservoir_baseline_nested_tuning/evaluation_summary.csv",
    "esm2_summary.csv":
        ROOT / "results/reservoir_esm2_baseline/evaluation_summary.csv",
    "pn_summary.csv":
        ROOT / "results/reservoir_babayan_pn/evaluation_summary.csv",
    "2mer_summary.csv":
        ROOT / "results/methodology_robustness/dinucleotide_baseline.csv",
    "bps_operating_points.csv":
        ROOT / "results/methodology_robustness/modern_bps_operating_points.csv",
    "bps_novelty_summary.csv":
        ROOT / "results/methodology_robustness/modern_bps_novelty_summary.csv",
    "adaptive_policy_summary.csv":
        ROOT / "results/methodology_robustness/adaptive_policy_comparison.csv",
    "modern_bps_per_virus.csv":
        ROOT / "results/modern_bps_reliability/modern_bps_per_virus.csv",
    "adaptive_policy_per_virus.csv":
        ROOT / "results/adaptive_reservoir_policy/adaptive_policy_per_virus.csv",
    "temporal_in_scope.csv":
        TEMP_IN,
    "temporal_out_of_scope.csv":
        TEMP_OUT,
    "esm2_metadata.csv":
        ESM_META,
}


def as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() == "true"


def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def r_type7(values, p):
    x = sorted(float(v) for v in values)
    h = (len(x) - 1) * p
    lo = int(np.floor(h))
    hi = int(np.ceil(h))

    if lo == hi:
        return x[lo]

    return x[lo] + (h - lo) * (x[hi] - x[lo])


def require(path):
    if not Path(path).exists():
        raise FileNotFoundError(path)


def package_results():
    REPRO.mkdir(parents=True, exist_ok=True)
    SNAP.mkdir(parents=True, exist_ok=True)

    manifest = []

    for name, source in SUMMARY_FILES.items():
        require(source)

        dest = SNAP / name
        shutil.copyfile(source, dest)

        manifest.append({
            "snapshot": str(dest.relative_to(ROOT)),
            "source": str(source.relative_to(ROOT)),
            "sha256": sha256(source),
        })

    pd.DataFrame(manifest).to_csv(
        REPRO / "result_snapshot_manifest.csv",
        index=False,
    )


def package_hpc():
    checkpoint = HPC / "checkpoint_accuracy_by_run.csv"
    require(checkpoint)

    runs = pd.read_csv(checkpoint)

    if len(runs) != 263:
        raise ValueError(
            f"Expected 263 HPC runs, found {len(runs)}"
        )

    cutoff = r_type7(runs["accuracy"], 0.75)

    runs["retained_top_quartile"] = (
        runs["accuracy"] >= cutoff
    )

    runs = runs.sort_values("run")

    runs.to_csv(
        REPRO / "hpc_run_selection_manifest.csv",
        index=False,
    )

    retained = set(
        runs.loc[
            runs["retained_top_quartile"],
            "run",
        ].astype(int)
    )

    hashes = [{
        "type": "run_accuracy",
        "run": "",
        "file": checkpoint.name,
        "sha256": sha256(checkpoint),
    }]

    test_files = sorted(
        HPC.glob("TestPred_*_.csv")
    )

    for path in test_files:
        hashes.append({
            "type": "held_out_prediction",
            "run": "",
            "file": path.name,
            "sha256": sha256(path),
        })

    missing_modern = []

    for run in sorted(retained):
        path = HPC / f"Modern_ReservoirPred_{run}.csv"

        if not path.exists():
            missing_modern.append(run)
            continue

        hashes.append({
            "type": "modern_prediction",
            "run": run,
            "file": path.name,
            "sha256": sha256(path),
        })

    pd.DataFrame(hashes).to_csv(
        REPRO / "hpc_file_hashes.csv",
        index=False,
    )

    return {
        "runs": runs,
        "cutoff": cutoff,
        "retained": retained,
        "test_files": test_files,
        "missing_modern": missing_modern,
    }


def audit(hpc):
    checks = []

    def check(name, condition, detail):
        checks.append({
            "check": name,
            "status": "PASS" if condition else "FAIL",
            "detail": str(detail),
        })

    # Original cohort
    inventory = pd.read_csv(INVENTORY)

    counts = (
        inventory["original_model_role"]
        .value_counts()
        .to_dict()
    )

    expected_counts = {
        "primary_training": 437,
        "orphan_prediction": 69,
        "rare_host_prediction": 28,
        "missing_label": 2,
    }

    check(
        "original cohort counts",
        counts == expected_counts,
        counts,
    )

    # Benchmark and evolutionary leakage
    benchmark = pd.read_csv(BENCHMARK)

    eligible = benchmark[
        benchmark["taxonomy_holdout_eligible"].map(as_bool)
    ]

    check(
        "benchmark n=437",
        len(benchmark) == 437,
        len(benchmark),
    )

    check(
        "taxonomy-eligible n=370",
        len(eligible) == 370,
        len(eligible),
    )

    genus_max = (
        eligible.groupby("virus_genus")["genus_fold"]
        .nunique()
        .max()
    )

    family_max = (
        eligible.groupby("virus_family")["family_fold"]
        .nunique()
        .max()
    )

    check(
        "no genus leakage",
        genus_max == 1,
        f"max folds/genus={genus_max}",
    )

    check(
        "no family leakage",
        family_max == 1,
        f"max folds/family={family_max}",
    )

    # Modern validation
    modern = pd.read_csv(MODERN)

    accepted = modern[
        modern["validation_status"].eq("accepted")
    ]

    strict = accepted[
        accepted["eligible_exact_species_holdout"].map(as_bool)
    ]

    check(
        "modern accepted n=92",
        len(accepted) == 92,
        len(accepted),
    )

    check(
        "strict species holdout n=36",
        len(strict) == 36,
        len(strict),
    )

    # Orphan audit
    orphan = pd.read_csv(
        ORPHAN,
        dtype=str,
        keep_default_na=False,
    )

    check(
        "Orphan audit n=69",
        len(orphan) == 69,
        len(orphan),
    )

    check(
        "Orphan audit complete",
        orphan["temporal_eligibility"].ne("").all(),
        orphan["temporal_eligibility"].value_counts().to_dict(),
    )

    check(
        "no post-2018 Orphan cases forced into validation",
        (~orphan["temporal_eligibility"].eq(
            "include_temporal_validation"
        )).all(),
        "0 additional cases",
    )

    # HPC / BPS reconstruction
    check(
        "HPC completed runs n=263",
        len(hpc["runs"]) == 263,
        len(hpc["runs"]),
    )

    check(
        "BPS global top-quartile cutoff",
        abs(hpc["cutoff"] - 0.646153846154) < 1e-12,
        f"{hpc['cutoff']:.12f}",
    )

    check(
        "BPS retained runs n=73",
        len(hpc["retained"]) == 73,
        len(hpc["retained"]),
    )

    check(
        "all retained modern files present",
        len(hpc["missing_modern"]) == 0,
        hpc["missing_modern"],
    )

    # Generalization results
    four = pd.read_csv(SNAP / "4mer_summary.csv")
    esm = pd.read_csv(SNAP / "esm2_summary.csv")
    pn = pd.read_csv(SNAP / "pn_summary.csv")
    two = pd.read_csv(SNAP / "2mer_summary.csv")

    expected = {
        ("4mer", "matched_random_370"): 0.575,
        ("4mer", "genus_holdout_370"): 0.180,
        ("4mer", "family_holdout_370"): 0.125,
        ("esm", "matched_random"): 0.589,
        ("esm", "genus_holdout"): 0.224,
        ("esm", "family_holdout"): 0.132,
        ("pn", "matched_random"): 0.612,
        ("pn", "genus_holdout"): 0.244,
        ("pn", "family_holdout"): 0.098,
        ("2mer", "matched_random_370"): 0.532,
        ("2mer", "genus_holdout_370"): 0.174,
        ("2mer", "family_holdout_370"): 0.113,
    }

    sources = {
        "4mer": four[four["representation"].eq("4mer_256")],
        "esm": esm,
        "pn": pn,
        "2mer": two,
    }

    for (kind, evaluation), target in expected.items():
        row = sources[kind][
            sources[kind]["evaluation"].eq(evaluation)
        ]

        actual = float(
            row.iloc[0]["balanced_accuracy"]
        )

        check(
            f"{kind} {evaluation}",
            round(actual, 3) == target,
            f"BA={actual:.3f}",
        )

    # BPS robustness
    operating = pd.read_csv(
        SNAP / "bps_operating_points.csv"
    )

    check(
        "BPS thresholds frozen at 0.80 and 0.90",
        np.allclose(
            sorted(operating["threshold"]),
            [0.80, 0.90],
        ),
        sorted(operating["threshold"].tolist()),
    )

    auc = float(
        operating["bps_correctness_auroc"].iloc[0]
    )

    check(
        "BPS correctness AUROC",
        round(auc, 3) == 0.764,
        f"{auc:.3f}",
    )

    novelty = pd.read_csv(
        SNAP / "bps_novelty_summary.csv"
    )

    novelty_counts = dict(
        zip(novelty["novelty"], novelty["n"])
    )

    check(
        "novelty strata",
        novelty_counts == {
            "species_overlap": 56,
            "new_species_same_genus": 25,
            "unseen_genus_same_family": 7,
            "unseen_family": 4,
        },
        novelty_counts,
    )

    # Adaptive policy
    adaptive = pd.read_csv(
        SNAP / "adaptive_policy_summary.csv"
    )

    expected_adaptive = {
        0.80: (233, 359),
        0.90: (181, 321),
    }

    for threshold, (fine_n, adaptive_n) in (
        expected_adaptive.items()
    ):
        row = adaptive[
            np.isclose(
                adaptive["threshold"],
                threshold,
            )
        ].iloc[0]

        check(
            f"adaptive counts at {threshold:.2f}",
            (
                int(row["fine_only_n"]) == fine_n
                and int(row["adaptive_n"]) == adaptive_n
            ),
            (
                f"fine={int(row['fine_only_n'])}, "
                f"adaptive={int(row['adaptive_n'])}"
            ),
        )

    # Prediction-blind temporal extension
    temporal = pd.read_csv(
        SNAP / "temporal_in_scope.csv"
    )

    out_scope = pd.read_csv(
        SNAP / "temporal_out_of_scope.csv"
    )

    check(
        "prediction-blind temporal n=7",
        len(temporal) == 7,
        len(temporal),
    )

    check(
        "raw fine temporal accuracy 4/7",
        temporal["fine_correct"].map(as_bool).sum() == 4,
        f"{temporal['fine_correct'].map(as_bool).sum()}/7",
    )

    for threshold in ("0.80", "0.90"):
        accepted_n = (
            temporal[
                f"adaptive_{threshold}_resolution"
            ].ne("abstain").sum()
        )

        correct_n = (
            temporal[
                f"adaptive_{threshold}_correct"
            ].map(as_bool).sum()
        )

        check(
            f"temporal adaptive {threshold}: 7/7",
            accepted_n == 7 and correct_n == 7,
            f"accepted={accepted_n}, correct={correct_n}",
        )

    check(
        "out-of-label-space n=2",
        len(out_scope) == 2,
        len(out_scope),
    )

    for threshold in ("0.80", "0.90"):
        abstained = (
            out_scope[
                f"adaptive_{threshold}_abstained"
            ].map(as_bool).sum()
        )

        check(
            f"out-of-scope behavior recorded at {threshold}",
            abstained == 0,
            (
                f"{abstained}/2 abstained; "
                "both returned broad Mammal"
            ),
        )

    # ESM reproducibility metadata
    esm_meta = pd.read_csv(
        SNAP / "esm2_metadata.csv"
    ).iloc[0]

    check(
        "ESM-2 model identity",
        (
            esm_meta["model_name"]
            == "facebook/esm2_t12_35M_UR50D"
            and int(esm_meta["embedding_dimension"]) == 480
            and str(esm_meta["model_commit"])
            == "6fbf070e65b0b7291e7bbcd451118c216cff79d8"
        ),
        esm_meta["model_commit"],
    )

    report = pd.DataFrame(checks)

    report.to_csv(
        REPRO / "final_methodology_integrity_audit.csv",
        index=False,
    )

    return report


def write_metadata():
    metadata = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "note": (
            "Raw HPC predictions remain externally archived. "
            "Run selection and SHA-256 hashes are stored here, "
            "along with compact result snapshots sufficient to "
            "verify manuscript statistics."
        ),
    }

    with (
        REPRO / "reproducibility_metadata.json"
    ).open("w") as f:
        json.dump(
            metadata,
            f,
            indent=2,
            sort_keys=True,
        )


def main():
    package_results()
    hpc = package_hpc()
    write_metadata()

    report = audit(hpc)

    passed = int(
        report["status"].eq("PASS").sum()
    )

    total = len(report)

    print("Final methodology integrity audit")
    print(f"Checks passed: {passed}/{total}")

    failures = report[
        report["status"].eq("FAIL")
    ]

    if len(failures):
        print()
        print("FAILED:")

        for row in failures.itertuples(
            index=False
        ):
            print(
                f"  {row.check}: {row.detail}"
            )

        raise SystemExit(1)

    print()
    print(
        f"HPC runs: {len(hpc['runs'])}"
    )
    print(
        f"Retained BPS runs: {len(hpc['retained'])}"
    )
    print(
        f"BPS cutoff: {hpc['cutoff']:.12f}"
    )
    print(
        "Reproducibility package: "
        "data/metadata/reproducibility/"
    )

    print()
    print("METHODOLOGY CLOSEOUT: PASS")


if __name__ == "__main__":
    main()