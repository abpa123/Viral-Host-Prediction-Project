#!/usr/bin/env python3
"""Run the authors' reservoir feature-selection script with path-only fixes."""

import argparse
import csv
import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "external/ViralHostPredictor/reservoir_featureSelection.R"
INPUT = PROJECT / "data/original/BabayanEtAl_VirusData.csv"
OUTPUT_DIR = PROJECT / "results/original_reservoir_feature_selection"
ADAPTED = OUTPUT_DIR / "reservoir_featureSelection_adapted.R"
LOG = OUTPUT_DIR / "run.log"
RESULT = OUTPUT_DIR / "featureImportance_reservoir.csv"
METADATA = (
    PROJECT / "data/metadata/runs/original_reservoir_feature_selection_run.csv"
)
EXPECTED_SOURCE_SHA256 = (
    "2041b72cb5c5358e98eaad671752d937a4e699e2b5e8fed1855f6d7f85207bee"
)
EXPECTED_INPUT_SHA256 = (
    "3085b0663b1d10a716c7ad57179dd662818bd5934d648bd5e14c1507e4d90dca"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def r_string(path: Path) -> str:
    value = str(path).replace("\\", "/").replace('"', '\\"')
    return f'"{value}"'


def replace_once(source: str, old: str, new: str, description: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"Expected one {description}; found {count}")
    return source.replace(old, new, 1)


def runtime_versions() -> tuple[str, str]:
    r_version = subprocess.run(
        ["Rscript", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    version_text = (r_version.stdout or r_version.stderr).strip()
    expression = (
        'packages <- c("h2o","plyr","dplyr","reshape2","matrixStats"); '
        'cat(paste(packages, vapply(packages, function(x) '
        'as.character(packageVersion(x)), character(1)), sep="=", collapse=";"))'
    )
    packages = subprocess.run(
        ["Rscript", "-e", expression],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "LC_ALL": "en_US.UTF-8"},
    )
    return version_text, packages.stdout.strip()


def write_metadata(row: dict[str, object]) -> None:
    METADATA.parent.mkdir(parents=True, exist_ok=True)
    with METADATA.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(row),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one of the original 50 training-set loops to verify compatibility",
    )
    args = parser.parse_args()
    nloops = 1 if args.smoke_test else 50

    source_hash = sha256(SOURCE)
    input_hash = sha256(INPUT)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError("Pinned upstream source hash changed")
    if input_hash != EXPECTED_INPUT_SHA256:
        raise ValueError("Protected original input hash changed")

    source_text = SOURCE.read_text(encoding="utf-8")
    original_header = """\"\"\"
Babayan, Orton & Streicker

Predicting Reservoir Hosts and Arthropod Vectors from Evolutionary Signatures in RNA Virus Genomes

-- Genomic bias feature selection for reservoir host model
\"\"\"
"""
    adapted_text = replace_once(
        source_text,
        original_header,
        (
            "# Babayan, Orton & Streicker\n"
            "# Genomic bias feature selection for reservoir host model\n"
        ),
        "invalid triple-quoted header",
    )
    adapted_text = replace_once(
        adapted_text,
        'setwd("") # Set local working directory where files are located',
        f"setwd({r_string(OUTPUT_DIR)}) # project-local generated output",
        "working-directory placeholder",
    )
    adapted_text = replace_once(
        adapted_text,
        'f1<-read.csv(file="BabayanEtAl_VirusData.csv",header=T)',
        f"f1<-read.csv(file={r_string(INPUT)},header=T)",
        "input-path placeholder",
    )
    if args.smoke_test:
        adapted_text = replace_once(
            adapted_text,
            "nloops<-50",
            "nloops<-1 # explicit compatibility smoke test",
            "loop count",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ADAPTED.write_text(adapted_text, encoding="utf-8")
    r_version, package_versions = runtime_versions()
    source_revision = subprocess.run(
        ["git", "-C", str(SOURCE.parent), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    started = datetime.now(timezone.utc)
    print(
        f"Running {nloops} of the pinned feature-selection loops; log: {LOG}",
        flush=True,
    )
    with LOG.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            ["Rscript", str(ADAPTED)],
            cwd=PROJECT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LC_ALL": "en_US.UTF-8"},
        )
    finished = datetime.now(timezone.utc)

    result_rows = 0
    result_columns = 0
    result_hash = ""
    if RESULT.exists():
        with RESULT.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            result_columns = len(next(reader))
            result_rows = sum(1 for _ in reader)
        result_hash = sha256(RESULT)

    metadata = {
        "status": "completed" if completed.returncode == 0 else "failed",
        "exit_code": completed.returncode,
        "source_revision": source_revision,
        "source_sha256": source_hash,
        "input_sha256": input_hash,
        "adaptations": (
            "invalid header converted to R comments; output directory set; "
            "protected input path set"
            + ("; loop count set to 1 for smoke test" if args.smoke_test else "")
        ),
        "run_mode": "smoke_test" if args.smoke_test else "full_original",
        "nloops": nloops,
        "r_version": r_version,
        "package_versions": package_versions,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "result_rows": result_rows,
        "result_columns": result_columns,
        "result_sha256": result_hash,
    }
    write_metadata(metadata)
    if completed.returncode != 0:
        raise RuntimeError(f"Feature selection failed; inspect {LOG}")
    expected_columns = nloops + 6
    if result_rows != 4227 or result_columns != expected_columns:
        raise ValueError(
            f"Unexpected feature-importance dimensions: {result_rows} x "
            f"{result_columns}"
        )
    print(
        f"Created {RESULT}: {result_rows} features across "
        f"{nloops} training-set run{'s' if nloops != 1 else ''}"
    )


if __name__ == "__main__":
    main()
