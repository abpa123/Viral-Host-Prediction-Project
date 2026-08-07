#!/usr/bin/env python3
"""Run bounded original-data and modern-data reservoir predictions."""

import argparse
import csv
import hashlib
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "external/ViralHostPredictor/reservoirPredict_selGen.R"
INPUT = PROJECT / "data/original/BabayanEtAl_VirusData.csv"
FEATURE_IMPORTANCE = (
    PROJECT
    / "results/original_reservoir_feature_selection/featureImportance_reservoir.csv"
)
MODERN_INPUT = PROJECT / "data/processed/modern_vertebrate_features.csv"
OUTPUT_DIR = PROJECT / "results/original_reservoir_prediction_smoke"
METADATA = PROJECT / "data/metadata/runs/original_reservoir_prediction_smoke_run.csv"
MODERN_OUTPUT_DIR = PROJECT / "results/modern_reservoir_prediction_smoke"
MODERN_METADATA = PROJECT / "data/metadata/runs/modern_reservoir_prediction_smoke_run.csv"
EXPECTED_SOURCE_SHA256 = (
    "e177863fc99023413bbd7c968baa34a05c5f35a9a5016c6042e64d7c912e8c65"
)
EXPECTED_INPUT_SHA256 = (
    "3085b0663b1d10a716c7ad57179dd662818bd5934d648bd5e14c1507e4d90dca"
)
EXPECTED_FEATURE_IMPORTANCE_SHA256 = (
    "faae3ee93bd425b09d4f8b41aa22711e1a333f79d41c3685268799947f7156f5"
)
EXPECTED_OUTPUTS = {
    "confusion_matrix": "Reservoir_selGen_CM 1 .csv",
    "orphan_predictions": "Orphans_1_.csv",
    "rare_host_predictions": "ST5_RareVirus_1_.csv",
    "test_predictions": "TestPred_1_.csv",
    "feature_importance": "Reservoir_SelGen50_FI.csv",
    "run_summary": "Reservoir_SelGen50_out.csv",
}
MODERN_PREDICTION = "Modern_ReservoirPred_1.csv"
MODERN_ID_COLUMNS = [
    "ictv_id",
    "ictv_species",
    "family",
    "genus",
    "virus_name",
    "host_source",
    "selected_accessions",
    "retrieval_date",
]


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


def csv_dimensions(path: Path) -> tuple[int, int]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        return sum(1 for _ in reader), len(header)


def runtime_versions() -> tuple[str, str]:
    r_version = subprocess.run(
        ["Rscript", "--version"], check=True, capture_output=True, text=True
    )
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
    return (
        (r_version.stdout or r_version.stderr).strip(),
        packages.stdout.strip(),
    )


def write_metadata(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def validate_modern_input() -> int:
    with INPUT.open(newline="", encoding="utf-8") as handle:
        original_header = next(csv.reader(handle))
    with MODERN_INPUT.open(newline="", encoding="utf-8") as handle:
        modern_reader = csv.reader(handle)
        modern_header = next(modern_reader)
        modern_rows = sum(1 for _ in modern_reader)
    if original_header[6:] != modern_header[18:]:
        raise ValueError("Modern and original 4,229-feature schemas differ")

    with FEATURE_IMPORTANCE.open(newline="", encoding="utf-8") as handle:
        importance_rows = list(csv.reader(handle))[1:]
    selected_features = [row[0] for row in importance_rows[-50:]]
    missing = [name for name in selected_features if name not in modern_header]
    if missing:
        raise ValueError(f"Modern input is missing selected features: {missing}")
    if modern_rows == 0:
        raise ValueError("Modern feature input contains no records")
    return modern_rows


def validate_modern_predictions(path: Path, expected_rows: int) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Modern prediction output has no header")
        required = MODERN_ID_COLUMNS + ["predicted_reservoir"]
        if reader.fieldnames[: len(required)] != required:
            raise ValueError("Modern prediction identity or prediction columns changed")
        probability_columns = reader.fieldnames[len(required):]
        if not probability_columns:
            raise ValueError("Modern prediction output has no class probabilities")
        rows = 0
        for row in reader:
            rows += 1
            if not row["ictv_id"] or not row["predicted_reservoir"]:
                raise ValueError("Modern prediction output has a missing identity or class")
            probabilities = [float(row[column]) for column in probability_columns]
            if any(value < 0 or value > 1 for value in probabilities):
                raise ValueError("Modern prediction probability is outside [0, 1]")
            if abs(sum(probabilities) - 1) > 1e-5:
                raise ValueError("Modern prediction probabilities do not sum to one")
    if rows != expected_rows:
        raise ValueError(f"Expected {expected_rows} modern predictions; found {rows}")


def validate_outputs(
    output_dir: Path,
    expected_outputs: dict[str, str],
    modern_rows: int,
) -> tuple[dict[str, str], str]:
    dimensions: dict[str, str] = {}
    for label, filename in expected_outputs.items():
        path = output_dir / filename
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty {label} output: {path}")
        rows, columns = csv_dimensions(path)
        if rows == 0 or columns == 0:
            raise ValueError(f"Empty {label} table: {path}")
        dimensions[label] = f"{rows}x{columns}"

    if dimensions["feature_importance"] != "50x2":
        raise ValueError(
            "Unexpected feature-importance dimensions: "
            f"{dimensions['feature_importance']}"
        )
    if dimensions["run_summary"].split("x", maxsplit=1)[0] != "1":
        raise ValueError(f"Unexpected run-summary dimensions: {dimensions['run_summary']}")

    with (output_dir / expected_outputs["run_summary"]).open(
        newline="", encoding="utf-8"
    ) as handle:
        row = next(csv.DictReader(handle))
    accuracy = row.get("accuracy.st3", "")
    if not accuracy:
        raise ValueError("The run summary does not contain accuracy.st3")
    if modern_rows:
        validate_modern_predictions(
            output_dir / expected_outputs["modern_predictions"], modern_rows
        )
    return dimensions, accuracy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modern",
        action="store_true",
        help="Also predict every record in the modern 4,229-feature table",
    )
    parser.add_argument(
        "--keep-intermediate",
        action="store_true",
        help="Retain the authors' per-run intermediate CSV outputs",
    )
    args = parser.parse_args()
    output_dir = MODERN_OUTPUT_DIR if args.modern else OUTPUT_DIR
    metadata_path = MODERN_METADATA if args.modern else METADATA
    adapted = output_dir / "reservoirPredict_selGen_adapted.R"
    log = output_dir / "run.log"
    expected_outputs = dict(EXPECTED_OUTPUTS)
    modern_rows = validate_modern_input() if args.modern else 0
    modern_hash = sha256(MODERN_INPUT) if args.modern else ""
    if args.modern:
        expected_outputs["modern_predictions"] = MODERN_PREDICTION

    source_hash = sha256(SOURCE)
    input_hash = sha256(INPUT)
    feature_hash = sha256(FEATURE_IMPORTANCE)
    if source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError("Pinned upstream prediction source hash changed")
    if input_hash != EXPECTED_INPUT_SHA256:
        raise ValueError("Protected original input hash changed")
    if feature_hash != EXPECTED_FEATURE_IMPORTANCE_SHA256:
        raise ValueError("Validated feature-importance input hash changed")

    adapted_text = SOURCE.read_text(encoding="utf-8")
    adapted_text = replace_once(
        adapted_text,
        'setwd("") # Set local working directory where files are located',
        f"setwd({r_string(output_dir)}) # project-local generated output",
        "working-directory placeholder",
    )
    adapted_text = replace_once(
        adapted_text,
        'f1<-read.csv(file="BabayanEtAl_VirusData.csv",header=T)',
        f"f1<-read.csv(file={r_string(INPUT)},header=T)",
        "original-data path placeholder",
    )
    adapted_text = replace_once(
        adapted_text,
        'fis<-read.csv(file="featureImportance_reservoir.csv",header=T)',
        f"fis<-read.csv(file={r_string(FEATURE_IMPORTANCE)},header=T)",
        "feature-importance path placeholder",
    )
    adapted_text = replace_once(
        adapted_text,
        "nloops<-550",
        "nloops<-1 # explicit compatibility smoke test",
        "outer-loop count",
    )
    adapted_text = replace_once(
        adapted_text,
        "max_models = 500,",
        "max_models = 3, # explicit compatibility smoke test",
        "grid-model count",
    )
    if args.modern:
        adapted_text = replace_once(
            adapted_text,
            f"fis<-read.csv(file={r_string(FEATURE_IMPORTANCE)},header=T)",
            (
                f"fis<-read.csv(file={r_string(FEATURE_IMPORTANCE)},header=T)\n"
                f"modern<-read.csv(file={r_string(MODERN_INPUT)},header=T)"
            ),
            "adapted feature-importance input line",
        )
        adapted_text = replace_once(
            adapted_text,
            "gen.feats<-as.character(fis$X[f])",
            (
                "gen.feats<-as.character(fis$X[f])\n"
                "missing.modern<-setdiff(gen.feats,names(modern))\n"
                "if (length(missing.modern)>0) "
                "stop(paste(\"Missing modern features:\", "
                "paste(missing.modern,collapse=\",\")))\n"
                "modern.ids<-modern[,c(\"ictv_id\",\"ictv_species\",\"family\","
                "\"genus\",\"virus_name\",\"host_source\","
                "\"selected_accessions\",\"retrieval_date\")]\n"
                "modern.features<-modern[,gen.feats]\n"
                "rm(modern)"
            ),
            "selected-feature definition",
        )
        adapted_text = replace_once(
            adapted_text,
            "    rar<-as.h2o(f1_rare)",
            "    rar<-as.h2o(f1_rare)\n    modern.h2o<-as.h2o(modern.features)",
            "rare-host H2O conversion",
        )
        modern_block = (
            '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))\n\n'
            "    # Predictions for current ICTV species; labels remain model outputs\n"
            "    modern.pred<-as.data.frame(h2o.predict(best_gbm,modern.h2o))\n"
            '    names(modern.pred)[1]<-"predicted_reservoir"\n'
            "    modern.output<-cbind(modern.ids,modern.pred)\n"
            f"    write.csv(modern.output,file={r_string(output_dir / MODERN_PREDICTION)},"
            "row.names=F)"
        )
        adapted_text = replace_once(
            adapted_text,
            '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))',
            modern_block,
            "test-prediction output line",
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = [output_dir / name for name in expected_outputs.values()]
    existing = [path for path in existing if path.exists()]
    if existing:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(f"Refusing to overwrite existing outputs: {names}")
    adapted.write_text(adapted_text, encoding="utf-8")

    r_version, package_versions = runtime_versions()
    source_revision = subprocess.run(
        ["git", "-C", str(SOURCE.parent), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    started = datetime.now(timezone.utc)
    target = f" and {modern_rows} modern records" if args.modern else ""
    print(
        f"Running one prediction loop with three grid models{target}; log: {log}",
        flush=True,
    )
    with log.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            ["Rscript", str(adapted)],
            cwd=PROJECT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LC_ALL": "en_US.UTF-8"},
        )
    finished = datetime.now(timezone.utc)

    status = "failed"
    dimensions: dict[str, str] = {}
    accuracy = ""
    validation_error = ""
    if completed.returncode == 0:
        try:
            dimensions, accuracy = validate_outputs(
                output_dir, expected_outputs, modern_rows
            )
            if (
                sha256(SOURCE) != source_hash
                or sha256(INPUT) != input_hash
                or (args.modern and sha256(MODERN_INPUT) != modern_hash)
            ):
                raise ValueError("A protected source or input changed during the run")
            status = "completed_and_validated"
        except ValueError as error:
            status = "failed_validation"
            validation_error = str(error)

    output_hashes = ";".join(
        f"{label}={sha256(output_dir / filename)}"
        for label, filename in expected_outputs.items()
        if (output_dir / filename).is_file()
    )
    null_model_status = (
        "upstream_response_column_warning"
        if log.exists()
        and "Unknown or uninitialised column: `response`." in log.read_text(
            encoding="utf-8"
        )
        else "no_warning_detected"
    )
    metadata = {
        "status": status,
        "exit_code": completed.returncode,
        "source_revision": source_revision,
        "source_sha256": source_hash,
        "input_sha256": input_hash,
        "feature_importance_input_sha256": feature_hash,
        "modern_input_sha256": modern_hash,
        "adaptations": (
            "output directory and absolute input paths set; outer loops reduced "
            "from 550 to 1; random grid reduced from 500 to 3 models"
            + (
                "; modern feature input and prediction output added"
                if args.modern
                else ""
            )
        ),
        "run_mode": (
            "modern_prediction_smoke_test"
            if args.modern
            else "compatibility_smoke_test"
        ),
        "outer_loops": 1,
        "max_grid_models": 3,
        "modern_input_rows": modern_rows,
        "r_version": r_version,
        "package_versions": package_versions,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "accuracy_st3": accuracy,
        "output_dimensions": ";".join(
            f"{label}={value}" for label, value in dimensions.items()
        ),
        "output_sha256": output_hashes,
        "null_model_status": null_model_status,
        "validation_error": validation_error,
    }
    write_metadata(metadata_path, metadata)

    if completed.returncode != 0:
        raise RuntimeError(f"Prediction smoke test failed; inspect {log}")
    if status != "completed_and_validated":
        raise RuntimeError(f"Prediction output validation failed: {validation_error}")
    if not args.keep_intermediate:
        keep = {"modern_predictions"} if args.modern else set()
        for label, filename in expected_outputs.items():
            if label not in keep:
                (output_dir / filename).unlink()
    print(
        "Validated prediction output: "
        f"accuracy={accuracy}; "
        + "; ".join(f"{label}={value}" for label, value in dimensions.items())
    )


if __name__ == "__main__":
    main()
