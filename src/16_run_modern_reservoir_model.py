"""Run and validate repeated reservoir predictions for the modern feature set."""

import argparse
import csv
import hashlib
import os
import shutil
import socket
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "external/ViralHostPredictor/reservoirPredict_selGen.R"
ORIGINAL_INPUT = PROJECT / "data/original/BabayanEtAl_VirusData.csv"
MODERN_INPUT = PROJECT / "data/processed/modern_vertebrate_features.csv"
DEFAULT_FEATURE_IMPORTANCE = (
    PROJECT
    / "results/original_reservoir_feature_selection/featureImportance_reservoir.csv"
)
FEATURE_SELECTION_METADATA = (
    PROJECT / "data/metadata/runs/original_reservoir_feature_selection_run.csv"
)
OUTPUT_DIR = PROJECT / "results/modern_reservoir_model"
METADATA = PROJECT / "data/metadata/runs/modern_reservoir_model_run.csv"
OUTPUTS = {
    "consensus": OUTPUT_DIR / "modern_reservoir_predictions_consensus.csv",
    "accuracy": OUTPUT_DIR / "original_test_accuracy_by_run.csv",
    "summary": OUTPUT_DIR / "modern_predicted_reservoir_summary.csv",
    "features": OUTPUT_DIR / "model_feature_importance_by_run.csv",
}
ADAPTED_R = OUTPUT_DIR / "reservoirPredict_selGen_modern_adapted.R"
LOG = OUTPUT_DIR / "run.log"
EXPECTED_ORIGINAL_SHA256 = (
    "3085b0663b1d10a716c7ad57179dd662818bd5934d648bd5e14c1507e4d90dca"
)
ID_COLUMNS = "ictv_id ictv_species family genus virus_name host_source selected_accessions retrieval_date".split()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def command(args, **kwargs):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kwargs)


def r_path(path):
    return f'"{str(path).replace(chr(92), "/").replace(chr(34), chr(92) + chr(34))}"'


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def replace_once(source, old, new, label):
    if source.count(old) != 1:
        raise ValueError(f"Expected one {label}; found {source.count(old)}")
    return source.replace(old, new, 1)


def runtime_versions():
    r = command(["Rscript", "--version"])
    expression = (
        'packages <- c("h2o","plyr","dplyr","reshape2","matrixStats"); '
        "cat(paste(packages, vapply(packages, function(x) "
        'as.character(packageVersion(x)), character(1)), sep="=", collapse=";"))'
    )
    packages = command(
        ["Rscript", "-e", expression], env={**os.environ, "LC_ALL": "en_US.UTF-8"}
    )
    return (r.stdout or r.stderr).strip(), packages.stdout.strip()


def feature_selection_provenance(path):
    current_hash = sha256(path)
    if not FEATURE_SELECTION_METADATA.is_file():
        return {
            "feature_selection_run_mode": "unknown",
            "feature_selection_nloops": "",
            "feature_selection_result_sha256": current_hash,
            "feature_selection_metadata_hash_matches": "false",
        }
    rows = read_csv(FEATURE_SELECTION_METADATA)
    if len(rows) != 1:
        raise ValueError("Feature-selection metadata should contain exactly one row")
    row = rows[0]
    return {
        "feature_selection_run_mode": row.get("run_mode", "unknown"),
        "feature_selection_nloops": row.get("nloops", ""),
        "feature_selection_result_sha256": current_hash,
        "feature_selection_metadata_hash_matches": str(
            bool(row.get("result_sha256")) and row["result_sha256"] == current_hash
        ).lower(),
    }


def validate_inputs(feature_importance):
    if sha256(ORIGINAL_INPUT) != EXPECTED_ORIGINAL_SHA256:
        raise ValueError("Protected original Babayan input hash changed")
    for path in (SOURCE, feature_importance, MODERN_INPUT):
        if not path.is_file():
            raise FileNotFoundError(path)
    with ORIGINAL_INPUT.open(newline="", encoding="utf-8") as handle:
        original_header = next(csv.reader(handle))
    with MODERN_INPUT.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        modern_header, modern_rows = next(reader), sum(1 for _ in reader)
    if not modern_rows:
        raise ValueError("Modern feature dataset is empty")
    if original_header[6:] != modern_header[18:]:
        raise ValueError("Modern and original 4,229-feature schemas differ")
    with feature_importance.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) != 4228:
        raise ValueError(
            f"Expected 4,227 feature-importance rows; found {len(rows) - 1}"
        )
    selected = [row[0] for row in rows[-50:]]
    missing = [name for name in selected if name not in modern_header]
    if missing:
        raise ValueError(f"Modern dataset is missing selected features: {missing[:10]}")
    return modern_rows, len(selected)


def prepare_output(force):
    if OUTPUT_DIR.exists():
        meaningful = [path for path in OUTPUT_DIR.iterdir() if path.name != ".DS_Store"]
        if meaningful and not force:
            raise FileExistsError(
                f"{OUTPUT_DIR} already contains results. Use --force only if you intentionally want to replace them."
            )
        if force:
            shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def build_adapted_r(feature_importance, outer_loops, max_grid_models, h2o_port):
    source = SOURCE.read_text(encoding="utf-8")
    header = (
        '"""\nBabayan, Orton & Streicker\n\nPredicting Reservoir Hosts and Arthropod Vectors from '
        'Evolutionary Signatures in RNA Virus Genomes\n\n-- Reservoir host prediction from selected genomic features\n"""\n'
    )
    if header in source:
        source = source.replace(
            header,
            "# Babayan, Orton & Streicker\n# Reservoir host prediction from selected genomic features\n",
            1,
        )
    replacements = [
        (
            "localh20<-h2o.init(nthreads = -1)  # Start a local H2O cluster using nthreads = num available cores",
            f'localh20<-h2o.init(ip="127.0.0.1", port={h2o_port}, nthreads=-1, startH2O=TRUE, ignore_config=TRUE) # isolated project-local H2O cluster',
            "H2O initialization",
        ),
        (
            'setwd("") # Set local working directory where files are located',
            f"setwd({r_path(OUTPUT_DIR)}) # project-local output",
            "working-directory placeholder",
        ),
        (
            'f1<-read.csv(file="BabayanEtAl_VirusData.csv",header=T)',
            f"f1<-read.csv(file={r_path(ORIGINAL_INPUT)},header=T)",
            "original input path",
        ),
        (
            'fis<-read.csv(file="featureImportance_reservoir.csv",header=T)',
            f"fis<-read.csv(file={r_path(feature_importance)},header=T)\nmodern<-read.csv(file={r_path(MODERN_INPUT)},header=T)",
            "feature-importance input path",
        ),
        (
            "nloops<-550",
            f"nloops<-{outer_loops} # bounded repeated modern run",
            "outer-loop count",
        ),
        (
            "max_models = 500,",
            f"max_models = {max_grid_models}, # bounded random grid",
            "random-grid model limit",
        ),
        (
            "gen.feats<-as.character(fis$X[f])",
            "gen.feats<-as.character(fis$X[f])\nmissing.modern<-setdiff(gen.feats,names(modern))\n"
            'if (length(missing.modern)>0) stop(paste("Missing modern features:",paste(missing.modern,collapse=",")))\n'
            'modern.ids<-modern[,c("ictv_id","ictv_species","family","genus","virus_name","host_source","selected_accessions","retrieval_date")]\n'
            "modern.features<-modern[,gen.feats]\nrm(modern)",
            "selected-feature definition",
        ),
        (
            "    rar<-as.h2o(f1_rare)",
            "    rar<-as.h2o(f1_rare)\n    modern.h2o<-as.h2o(modern.features)",
            "H2O modern conversion location",
        ),
        (
            '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))',
            '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))\n\n'
            "    # Predict all current ICTV species with this loop's best model\n"
            '    modern.pred<-as.data.frame(h2o.predict(best_gbm,modern.h2o))\n    names(modern.pred)[1]<-"predicted_reservoir"\n'
            '    modern.output<-cbind(modern.ids,modern.pred)\n    write.csv(modern.output,file=sprintf("Modern_ReservoirPred_%d.csv",i),row.names=F)',
            "test-prediction output line",
        ),
    ]
    for old, new, label in replacements:
        source = replace_once(source, old, new, label)
    return (
        source
        + "\n# Shut down the isolated H2O cluster after successful completion\ntry(h2o.shutdown(prompt=FALSE), silent=TRUE)\n"
    )


def parse_accuracy():
    rows = read_csv(OUTPUT_DIR / "Reservoir_SelGen50_out.csv")
    if not rows:
        raise ValueError("Reservoir model summary is empty")
    output = []
    for run, row in enumerate(rows, 1):
        if not row.get("accuracy.st3"):
            raise ValueError("Reservoir summary is missing accuracy.st3")
        output.append({"run": run, "accuracy": float(row["accuracy.st3"])})
    return output


def aggregate_predictions(expected_runs, expected_rows):
    paths = [
        OUTPUT_DIR / f"Modern_ReservoirPred_{run}.csv"
        for run in range(1, expected_runs + 1)
    ]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing modern prediction files: {missing[:10]}")
    identities, predictions = {}, defaultdict(list)
    probability_sums = defaultdict(lambda: defaultdict(float))
    probability_columns = None

    for run, path in enumerate(paths, 1):
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"{path.name} has no header")
            required = ID_COLUMNS + ["predicted_reservoir"]
            if reader.fieldnames[: len(required)] != required:
                raise ValueError(f"{path.name} identity/prediction columns changed")
            columns = reader.fieldnames[len(required) :]
            if not columns:
                raise ValueError(f"{path.name} has no probability columns")
            if probability_columns is None:
                probability_columns = columns
            elif columns != probability_columns:
                raise ValueError(f"Probability schema changed in {path.name}")
            seen = set()
            for row in reader:
                ictv_id = row["ictv_id"]
                if not ictv_id or ictv_id in seen:
                    raise ValueError(
                        f"Missing/duplicate ictv_id in {path.name}: {ictv_id!r}"
                    )
                seen.add(ictv_id)
                identity = {column: row[column] for column in ID_COLUMNS}
                if ictv_id in identities and identities[ictv_id] != identity:
                    raise ValueError(
                        f"Modern identity changed across runs for {ictv_id}"
                    )
                identities.setdefault(ictv_id, identity)
                predicted = row["predicted_reservoir"]
                if not predicted:
                    raise ValueError(
                        f"Missing predicted reservoir for {ictv_id} in run {run}"
                    )
                predictions[ictv_id].append(predicted)
                probabilities = [float(row[column]) for column in columns]
                if any(not 0 <= value <= 1 for value in probabilities):
                    raise ValueError(f"Probability outside [0,1] for {ictv_id}")
                if abs(sum(probabilities) - 1) > 1e-5:
                    raise ValueError(f"Probabilities do not sum to one for {ictv_id}")
                for column, value in zip(columns, probabilities):
                    probability_sums[ictv_id][column] += value
        if len(seen) != expected_rows:
            raise ValueError(
                f"{path.name}: expected {expected_rows} rows; found {len(seen)}"
            )
    if len(identities) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} unique modern species; found {len(identities)}"
        )

    consensus_rows, class_counts = [], Counter()
    for ictv_id, identity in identities.items():
        counts = Counter(predictions[ictv_id])
        top_count = max(counts.values())
        top = sorted(label for label, count in counts.items() if count == top_count)
        means = {
            column: probability_sums[ictv_id][column] / expected_runs
            for column in probability_columns
        }
        consensus = (
            top[0]
            if len(top) == 1
            else max(top, key=lambda label: means.get(label, -1))
        )
        sorted_probabilities = sorted(means.values(), reverse=True)
        class_counts[consensus] += 1
        consensus_rows.append(
            {
                **identity,
                "consensus_reservoir": consensus,
                "consensus_runs": counts[consensus],
                "total_runs": expected_runs,
                "run_agreement": counts[consensus] / expected_runs,
                "mean_consensus_probability": means.get(consensus, 0),
                "mean_probability_margin": (
                    sorted_probabilities[0] - sorted_probabilities[1]
                    if len(sorted_probabilities) > 1
                    else sorted_probabilities[0]
                ),
                "distinct_predicted_classes": len(counts),
                **{
                    f"mean_probability_{column}": means[column]
                    for column in probability_columns
                },
            }
        )
    consensus_rows.sort(
        key=lambda row: (row["family"], row["ictv_species"], row["ictv_id"])
    )
    class_rows = [
        {
            "consensus_reservoir": label,
            "species_count": count,
            "species_fraction": count / expected_rows,
        }
        for label, count in sorted(
            class_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    return consensus_rows, class_rows


def validate_feature_importance(expected_runs):
    path = OUTPUT_DIR / "Reservoir_SelGen50_FI.csv"
    if not path.is_file():
        raise ValueError("Missing model feature-importance output")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header, rows = next(reader), list(reader)
    if len(rows) != 50:
        raise ValueError(f"Expected 50 selected-feature rows; found {len(rows)}")
    if len(header) != expected_runs + 1:
        raise ValueError(
            f"Feature-importance output has {len(header) - 1} runs; expected {expected_runs}"
        )
    return [
        {"feature": row[0], **{f"run_{i}": value for i, value in enumerate(row[1:], 1)}}
        for row in rows
    ]


def cleanup(keep_per_run):
    if keep_per_run:
        return
    for pattern in (
        "Reservoir_selGen_CM*.csv",
        "Orphans_*.csv",
        "ST5_RareVirus_*.csv",
        "TestPred_*.csv",
        "Modern_ReservoirPred_*.csv",
        "Reservoir_SelGen50_FI.csv",
        "Reservoir_SelGen50_out.csv",
    ):
        for path in OUTPUT_DIR.glob(pattern):
            path.unlink()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--outer-loops",
        type=int,
        default=25,
        help="Repeated train/optimization/test splits (default: 25)",
    )
    parser.add_argument(
        "--max-grid-models",
        type=int,
        default=25,
        help="Maximum random GBMs per outer loop (default: 25)",
    )
    parser.add_argument(
        "--feature-importance",
        type=Path,
        default=DEFAULT_FEATURE_IMPORTANCE,
        help="Feature-importance CSV used to select the top 50 genomic features",
    )
    parser.add_argument(
        "--keep-per-run",
        action="store_true",
        help="Retain every per-run prediction/confusion-matrix CSV",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing results/modern_reservoir_model directory",
    )
    args = parser.parse_args()
    if not 2 <= args.outer_loops <= 550:
        raise ValueError("--outer-loops must be between 2 and 550")
    if not 3 <= args.max_grid_models <= 500:
        raise ValueError("--max-grid-models must be between 3 and 500")
    return args


def output_metadata(
    args,
    completed,
    times,
    counts,
    hashes,
    versions,
    provenance,
    source_revision,
    status,
    error,
    accuracy,
    consensus,
):
    started, finished = times
    modern_rows, selected_count, port = counts
    accuracies = [float(row["accuracy"]) for row in accuracy]
    agreements = [float(row["run_agreement"]) for row in consensus]
    statistic = lambda values, function: function(values) if values else ""
    return {
        "status": status,
        "exit_code": completed.returncode,
        "run_mode": "bounded_repeated_modern_prediction",
        "outer_loops": args.outer_loops,
        "max_grid_models": args.max_grid_models,
        "h2o_port": port,
        "modern_species": modern_rows,
        "selected_feature_count": selected_count,
        "feature_importance_path": str(
            args.feature_importance.resolve().relative_to(PROJECT)
        ),
        **provenance,
        "source_revision": source_revision,
        "source_sha256": hashes[0],
        "original_input_sha256": hashes[1],
        "modern_input_sha256": hashes[2],
        "feature_importance_sha256": hashes[3],
        "r_version": versions[0],
        "package_versions": versions[1],
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": round((finished - started).total_seconds(), 3),
        "mean_original_test_accuracy": statistic(accuracies, lambda x: sum(x) / len(x)),
        "min_original_test_accuracy": statistic(accuracies, min),
        "max_original_test_accuracy": statistic(accuracies, max),
        "mean_modern_run_agreement": statistic(agreements, lambda x: sum(x) / len(x)),
        "modern_species_unanimous": (
            sum(value == 1 for value in agreements) if agreements else ""
        ),
        "modern_species_agreement_ge_0_8": (
            sum(value >= 0.8 for value in agreements) if agreements else ""
        ),
        "validation_error": error,
    }


def main():
    args = parse_args()
    feature_importance = args.feature_importance.resolve()
    modern_rows, selected_count = validate_inputs(feature_importance)
    provenance = feature_selection_provenance(feature_importance)
    prepare_output(args.force)
    port = free_port()
    ADAPTED_R.write_text(
        build_adapted_r(
            feature_importance, args.outer_loops, args.max_grid_models, port
        ),
        encoding="utf-8",
    )
    versions = runtime_versions()
    source_revision = command(
        ["git", "-C", str(SOURCE.parent), "rev-parse", "HEAD"]
    ).stdout.strip()
    paths = (SOURCE, ORIGINAL_INPUT, MODERN_INPUT, feature_importance)
    hashes = tuple(map(sha256, paths))

    print(
        f"Running {args.outer_loops} reservoir-model loops with up to {args.max_grid_models} GBMs per loop on {modern_rows} modern species"
    )
    print(
        f"Feature-selection provenance: {provenance.get('feature_selection_run_mode', 'unknown')} ({provenance.get('feature_selection_nloops', '?')} loop(s))"
    )
    print(f"Fresh H2O port: {port}\nLog: {LOG}")
    started = datetime.now(timezone.utc)
    with LOG.open("w", encoding="utf-8") as log:
        completed = subprocess.run(
            ["Rscript", str(ADAPTED_R)],
            cwd=PROJECT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LC_ALL": "en_US.UTF-8"},
        )
    finished = datetime.now(timezone.utc)

    status, error, accuracy, consensus, class_rows, feature_rows = (
        "failed",
        "",
        [],
        [],
        [],
        [],
    )
    if completed.returncode == 0:
        try:
            labels = (
                "Pinned upstream R source",
                "Original labeled input",
                "Modern feature input",
                "Feature-importance input",
            )
            for path, expected, label in zip(paths, hashes, labels):
                if sha256(path) != expected:
                    raise ValueError(f"{label} changed during the run")
            accuracy = parse_accuracy()
            if len(accuracy) != args.outer_loops:
                raise ValueError(
                    f"Expected {args.outer_loops} accuracy rows; found {len(accuracy)}"
                )
            consensus, class_rows = aggregate_predictions(args.outer_loops, modern_rows)
            feature_rows = validate_feature_importance(args.outer_loops)
            for path, fields, rows in (
                (OUTPUTS["accuracy"], ["run", "accuracy"], accuracy),
                (OUTPUTS["consensus"], list(consensus[0]), consensus),
                (
                    OUTPUTS["summary"],
                    ["consensus_reservoir", "species_count", "species_fraction"],
                    class_rows,
                ),
                (OUTPUTS["features"], list(feature_rows[0]), feature_rows),
            ):
                write_csv(path, fields, rows)
            status = "completed_and_validated"
        except Exception as exception:
            status, error = "failed_validation", str(exception)

    metadata = output_metadata(
        args,
        completed,
        (started, finished),
        (modern_rows, selected_count, port),
        hashes,
        versions,
        provenance,
        source_revision,
        status,
        error,
        accuracy,
        consensus,
    )
    write_csv(METADATA, list(metadata), [metadata])
    if completed.returncode:
        raise RuntimeError(f"R model run failed; inspect {LOG}")
    if status != "completed_and_validated":
        raise RuntimeError(f"Model outputs failed validation: {error}")
    cleanup(args.keep_per_run)

    accuracies = [row["accuracy"] for row in accuracy]
    agreements = [row["run_agreement"] for row in consensus]
    elapsed = metadata["elapsed_seconds"]
    print(f"Completed and validated in {elapsed / 60:.1f} min")
    print(
        f"Original held-out accuracy: mean={sum(accuracies)/len(accuracies):.3f}, min={min(accuracies):.3f}, max={max(accuracies):.3f}"
    )
    print(
        f"Modern prediction stability: mean agreement={sum(agreements)/len(agreements):.3f}; unanimous={sum(x == 1 for x in agreements)}/{modern_rows}; >=80% agreement={sum(x >= .8 for x in agreements)}/{modern_rows}"
    )
    for path in (
        OUTPUTS["consensus"],
        OUTPUTS["accuracy"],
        OUTPUTS["summary"],
        METADATA,
    ):
        print(f"Created {path}")


if __name__ == "__main__":
    main()
