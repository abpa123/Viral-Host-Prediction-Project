#!/usr/bin/env python3
"""Run the Babayan reservoir model at HPC scale with safe checkpointing.

This wrapper preserves the authors' reservoir train/optimization/test procedure and
hyperparameter space while adding execution safeguards for long HPC jobs:

- scheduler-aware H2O CPU limits
- optional H2O memory limit
- checkpointing after every completed outer loop
- resume support after interruption or wall-time expiry
- separate output directory from the validated bounded baseline
- input/provenance validation and final output validation
- compact ZIP result bundle for transfer back from the HPC


RUN THIS: python src/20_run_hpc_reservoir_model.py --full
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
import socket
import subprocess
import sys
import zipfile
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
BASELINE_MODEL_METADATA = (
    PROJECT / "data/metadata/runs/modern_reservoir_model_run.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT / "results/hpc_reservoir_model"
DEFAULT_SMOKE_OUTPUT_DIR = PROJECT / "results/hpc_reservoir_model_smoke"
EXPECTED_ORIGINAL_SHA256 = (
    "3085b0663b1d10a716c7ad57179dd662818bd5934d648bd5e14c1507e4d90dca"
)
ID_COLUMNS = (
    "ictv_id ictv_species family genus virus_name host_source "
    "selected_accessions retrieval_date"
).split()
REQUIRED_R_PACKAGES = ("h2o", "plyr", "dplyr", "reshape2", "matrixStats")
# Rscript -e 'packages <- c("h2o","plyr","dplyr","reshape2","matrixStats"); print(sapply(packages, packageVersion))'


class RunInterrupted(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def command(args: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, capture_output=True, text=True, **kwargs)


def r_path(path: Path) -> str:
    escaped = str(path).replace("\\", "/").replace('"', '\\"')
    return f'"{escaped}"'


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise ValueError(f"Expected one {label}; found {count}")
    return source.replace(old, new, 1)


def runtime_versions() -> tuple[str, str]:
    r = command(["Rscript", "--version"])
    packages = ",".join(f'"{name}"' for name in REQUIRED_R_PACKAGES)
    expression = (
        f"packages <- c({packages}); "
        "cat(paste(packages, vapply(packages, function(x) "
        'as.character(packageVersion(x)), character(1)), sep="=", collapse=";"))'
    )
    result = command(
        ["Rscript", "-e", expression],
        env={**os.environ, "LC_ALL": os.environ.get("LC_ALL", "en_US.UTF-8")},
    )
    return (r.stdout or r.stderr).strip(), result.stdout.strip()


def git_commit() -> str:
    return command(["git", "-C", str(PROJECT), "rev-parse", "HEAD"]).stdout.strip()


def git_dirty() -> bool:
    result = command(
        ["git", "-C", str(PROJECT), "status", "--porcelain", "--untracked-files=no"]
    )
    return bool(result.stdout.strip())


def upstream_revision() -> str:
    # ViralHostPredictor may be stored as a normal vendored directory rather
    # than as its original Git submodule. The source SHA-256 is validated
    # separately against the previously validated baseline.
    if not (SOURCE.parent / ".git").exists():
        return "vendored"
    return command(["git", "-C", str(SOURCE.parent), "rev-parse", "HEAD"]).stdout.strip()


def scheduler_metadata() -> dict[str, str]:
    keys = (
        "SLURM_JOB_ID",
        "SLURM_JOB_NAME",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_NODE",
        "SLURM_NODELIST",
        "PBS_JOBID",
        "PBS_NP",
        "NSLOTS",
        "LSB_JOBID",
        "LSB_DJOB_NUMPROC",
    )
    return {key.lower(): os.environ.get(key, "") for key in keys}


def resolve_threads(explicit: int | None) -> tuple[int, str]:
    if explicit is not None:
        if explicit < 1:
            raise ValueError("--threads must be at least 1")
        return explicit, "command_line"

    candidates = (
        "SLURM_CPUS_PER_TASK",
        "PBS_NP",
        "NSLOTS",
        "LSB_DJOB_NUMPROC",
        "OMP_NUM_THREADS",
    )
    for key in candidates:
        value = os.environ.get(key, "").strip()
        if value.isdigit() and int(value) > 0:
            return int(value), key

    return 1, "safe_fallback"


def validate_memory(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().upper()
    if not re.fullmatch(r"[1-9][0-9]*[MG]", normalized):
        raise ValueError("--h2o-max-mem must look like 16000M or 64G")
    return normalized


def feature_selection_provenance(path: Path) -> dict[str, str]:
    current_hash = sha256(path)
    if not FEATURE_SELECTION_METADATA.is_file():
        raise FileNotFoundError(FEATURE_SELECTION_METADATA)
    rows = read_csv(FEATURE_SELECTION_METADATA)
    if len(rows) != 1:
        raise ValueError("Feature-selection metadata should contain exactly one row")
    row = rows[0]
    if row.get("status") != "completed_and_validated":
        raise ValueError("Feature selection is not marked completed_and_validated")
    if row.get("run_mode") != "full_original" or row.get("nloops") != "50":
        raise ValueError("HPC model requires the completed full 50-loop feature ranking")
    if row.get("result_sha256") != current_hash:
        raise ValueError("Feature-selection CSV hash does not match its run metadata")
    return {
        "feature_selection_status": row.get("status", ""),
        "feature_selection_run_mode": row.get("run_mode", ""),
        "feature_selection_nloops": row.get("nloops", ""),
        "feature_selection_result_sha256": current_hash,
    }


def validate_against_baseline(
    hashes: dict[str, str],
    versions: tuple[str, str],
    source_revision: str,
    allow_version_mismatch: bool,
) -> dict[str, str]:
    if not BASELINE_MODEL_METADATA.is_file():
        raise FileNotFoundError(BASELINE_MODEL_METADATA)
    rows = read_csv(BASELINE_MODEL_METADATA)
    if len(rows) != 1:
        raise ValueError("Validated baseline model metadata should contain exactly one row")
    baseline = rows[0]
    if baseline.get("status") != "completed_and_validated":
        raise ValueError("Baseline model metadata is not marked completed_and_validated")

    expected_hashes = {
        "source": baseline.get("source_sha256", ""),
        "original": baseline.get("original_input_sha256", ""),
        "modern": baseline.get("modern_input_sha256", ""),
        "feature_importance": baseline.get("feature_importance_sha256", ""),
    }
    mismatched_hashes = [
        name for name, expected in expected_hashes.items()
        if expected and hashes.get(name) != expected
    ]
    if mismatched_hashes:
        raise ValueError(
            "HPC inputs differ from the validated 50-loop/25x25 baseline for: "
            + ", ".join(mismatched_hashes)
        )
    expected_revision = baseline.get("source_revision", "")
    if (
        expected_revision
        and source_revision != "vendored"
        and source_revision != expected_revision
    ):
        raise ValueError("Upstream Babayan source revision differs from the validated baseline")

    version_match = (
        versions[0] == baseline.get("r_version", "")
        and versions[1] == baseline.get("package_versions", "")
    )
    if not version_match and not allow_version_mismatch:
        raise ValueError(
            "R/H2O package versions differ from the validated baseline. "
            "Use the same environment for the full HPC experiment. "
            "Only use --allow-version-mismatch for an explicit diagnostic run."
        )
    return {
        "baseline_metadata_path": str(BASELINE_MODEL_METADATA.relative_to(PROJECT)),
        "baseline_environment_match": str(version_match).lower(),
        "baseline_r_version": baseline.get("r_version", ""),
        "baseline_package_versions": baseline.get("package_versions", ""),
    }


def validate_inputs(feature_importance: Path) -> tuple[int, list[str]]:
    if sha256(ORIGINAL_INPUT) != EXPECTED_ORIGINAL_SHA256:
        raise ValueError("Protected original Babayan input hash changed")
    for path in (SOURCE, ORIGINAL_INPUT, MODERN_INPUT, feature_importance):
        if not path.is_file():
            raise FileNotFoundError(path)

    with ORIGINAL_INPUT.open(newline="", encoding="utf-8") as handle:
        original_header = next(csv.reader(handle))
    with MODERN_INPUT.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        modern_header = next(reader)
        modern_rows = sum(1 for _ in reader)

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
    if len(set(selected)) != 50:
        raise ValueError("Top-50 feature list contains duplicate feature names")
    missing = [name for name in selected if name not in modern_header]
    if missing:
        raise ValueError(f"Modern dataset is missing selected features: {missing[:10]}")
    return modern_rows, selected


def prepare_output(output_dir: Path, resume: bool, force: bool) -> None:
    if resume and force:
        raise ValueError("--resume and --force cannot be used together")
    if resume:
        if not output_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot resume because output directory does not exist: {output_dir}"
            )
        return

    if output_dir.exists():
        meaningful = [p for p in output_dir.iterdir() if p.name != ".DS_Store"]
        if meaningful and not force:
            raise FileExistsError(
                f"{output_dir} already contains files. Use --resume to continue or --force to replace it."
            )
        if force:
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def config_fields(
    args: argparse.Namespace,
    threads: int,
    thread_source: str,
    feature_importance: Path,
    hashes: dict[str, str],
    provenance: dict[str, str],
    versions: tuple[str, str],
    repository_commit: str,
    repository_dirty: bool,
    source_revision: str,
    baseline_info: dict[str, str],
) -> dict[str, str | int]:
    return {
        "outer_loops": args.outer_loops,
        "max_grid_models": args.max_grid_models,
        "threads": threads,
        "threads_source": thread_source,
        "h2o_max_mem": args.h2o_max_mem or "",
        "feature_importance_path": str(feature_importance.relative_to(PROJECT)),
        **provenance,
        "repository_commit": repository_commit,
        "repository_dirty": str(repository_dirty).lower(),
        "upstream_source_revision": source_revision,
        "upstream_source_sha256": hashes["source"],
        "original_input_sha256": hashes["original"],
        "modern_input_sha256": hashes["modern"],
        "feature_importance_sha256": hashes["feature_importance"],
        "r_version": versions[0],
        "package_versions": versions[1],
        "python_version": sys.version.split()[0],
        **baseline_info,
        **scheduler_metadata(),
    }


def write_or_validate_config(
    config_path: Path,
    config: dict[str, str | int],
    resume: bool,
) -> None:
    if resume:
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Cannot resume without previous run config: {config_path}"
            )
        rows = read_csv(config_path)
        if len(rows) != 1:
            raise ValueError("Existing HPC run config should contain exactly one row")
        previous = rows[0]
        protected = (
            "outer_loops",
            "max_grid_models",
            "threads",
            "h2o_max_mem",
            "feature_selection_result_sha256",
            "repository_commit",
            "upstream_source_revision",
            "upstream_source_sha256",
            "original_input_sha256",
            "modern_input_sha256",
            "feature_importance_sha256",
            "r_version",
            "package_versions",
        )
        mismatches = [
            key
            for key in protected
            if str(previous.get(key, "")) != str(config.get(key, ""))
        ]
        if mismatches:
            raise ValueError(
                "Resume configuration differs from the original run for: "
                + ", ".join(mismatches)
            )
        return
    write_csv(config_path, list(config), [config])


def selected_feature_rows(selected: list[str]) -> list[dict[str, object]]:
    # The source feature-importance CSV is ordered low -> high importance.
    # Reverse the selected tail so rank 1 is the highest-ranked feature.
    return [
        {"rank": rank, "feature": feature}
        for rank, feature in enumerate(reversed(selected), start=1)
    ]


def build_adapted_r(
    feature_importance: Path,
    output_dir: Path,
    outer_loops: int,
    max_grid_models: int,
    h2o_port: int,
    threads: int,
    h2o_max_mem: str | None,
) -> str:
    source = SOURCE.read_text(encoding="utf-8")

    # Some copies of the upstream file contain a Python-style text header that R
    # cannot parse. Preserve its content as comments if present.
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

    memory_argument = (
        f", max_mem_size={repr(h2o_max_mem)}".replace("'", '"')
        if h2o_max_mem
        else ""
    )
    h2o_init = (
        f'localh20<-h2o.init(ip="127.0.0.1", port={h2o_port}, '
        f"nthreads={threads}, startH2O=TRUE, ignore_config=TRUE{memory_argument}) "
        "# isolated HPC-local H2O cluster"
    )

    source = replace_once(
        source,
        'setwd("") # Set local working directory where files are located',
        f"setwd({r_path(output_dir)}) # HPC output directory",
        "working-directory placeholder",
    )
    source = replace_once(
        source,
        "localh20<-h2o.init(nthreads = -1)  # Start a local H2O cluster using nthreads = num available cores",
        h2o_init,
        "H2O initialization",
    )
    source = replace_once(
        source,
        'f1<-read.csv(file="BabayanEtAl_VirusData.csv",header=T)',
        f"f1<-read.csv(file={r_path(ORIGINAL_INPUT)},header=T)",
        "original input path",
    )
    source = replace_once(
        source,
        'fis<-read.csv(file="featureImportance_reservoir.csv",header=T)',
        f"fis<-read.csv(file={r_path(feature_importance)},header=T)\n"
        f"modern<-read.csv(file={r_path(MODERN_INPUT)},header=T)",
        "feature-importance input path",
    )
    source = replace_once(
        source,
        "gen.feats<-as.character(fis$X[f])",
        "gen.feats<-as.character(fis$X[f])\n"
        "missing.modern<-setdiff(gen.feats,names(modern))\n"
        'if (length(missing.modern)>0) stop(paste("Missing modern features:",paste(missing.modern,collapse=",")))\n'
        'modern.ids<-modern[,c("ictv_id","ictv_species","family","genus","virus_name","host_source","selected_accessions","retrieval_date")]\n'
        "modern.features<-modern[,gen.feats]\n"
        "rm(modern)",
        "selected-feature definition",
    )

    original_initialization = """# Train many models
set.seed(78910)
nloops<-550
lr<-c()
md<-c()
sr<-c()
csr<-c()
nt<-c()
mr<-c()
accuracy.st3<-c()

pc.accuracy<-matrix(nrow=nloops,ncol=ntax)
test.record<-matrix(nrow=ntest,ncol=nloops)
nfeatures<-length(gen.feats)
vimps<-matrix(nrow=nfeatures,ncol=nloops)

for (i in 1:nloops){"""

    checkpoint_dir = output_dir / "checkpoints"
    progress_path = output_dir / "progress.csv"
    completed_path = output_dir / "checkpoint_accuracy_by_run.csv"

    hpc_initialization = f"""# Train many models
nloops<-{outer_loops}
grid.max.models<-{max_grid_models}
checkpoint.dir<-{r_path(checkpoint_dir)}
progress.path<-{r_path(progress_path)}
checkpoint.accuracy.path<-{r_path(completed_path)}
dir.create(checkpoint.dir, recursive=TRUE, showWarnings=FALSE)

lr<-rep(NA_real_, nloops)
md<-rep(NA_real_, nloops)
sr<-rep(NA_real_, nloops)
csr<-rep(NA_real_, nloops)
nt<-rep(NA_real_, nloops)
mr<-rep(NA_real_, nloops)
accuracy.st3<-rep(NA_real_, nloops)
pc.accuracy<-matrix(NA_real_,nrow=nloops,ncol=ntax)
test.record<-matrix(NA_character_,nrow=ntest,ncol=nloops)
nfeatures<-length(gen.feats)
vimps<-matrix(NA_real_,nrow=nfeatures,ncol=nloops)
feature.names<-NULL
class.names<-NULL

checkpoint.files<-sort(list.files(checkpoint.dir, pattern="^state_loop_[0-9]{{4}}\\\\.rds$", full.names=TRUE))
if (length(checkpoint.files)>0){{
    state<-readRDS(tail(checkpoint.files,1))
    if (state$nloops != nloops) stop("Checkpoint nloops does not match requested nloops")
    if (state$max_grid_models != grid.max.models) stop("Checkpoint grid size does not match requested grid size")
    lr<-state$lr
    md<-state$md
    sr<-state$sr
    csr<-state$csr
    nt<-state$nt
    mr<-state$mr
    accuracy.st3<-state$accuracy.st3
    pc.accuracy<-state$pc.accuracy
    test.record<-state$test.record
    vimps<-state$vimps
    feature.names<-state$feature.names
    class.names<-state$class.names
    assign(".Random.seed", state$random_seed, envir=.GlobalEnv)
    start.loop<-state$completed_loop+1
    cat(sprintf("RESUME completed=%d target=%d\\n", state$completed_loop, nloops))
}} else {{
    set.seed(78910)
    start.loop<-1
}}

loop.indices<-if (start.loop<=nloops) seq.int(start.loop,nloops) else integer(0)
for (i in loop.indices){{"""

    source = replace_once(
        source,
        original_initialization,
        hpc_initialization,
        "training-loop initialization",
    )
    source = replace_once(
        source,
        "    max_models = 500,",
        "    max_models = grid.max.models,",
        "random-grid model limit",
    )
    source = replace_once(
        source,
        "    rar<-as.h2o(f1_rare)",
        "    rar<-as.h2o(f1_rare)\n    modern.h2o<-as.h2o(modern.features)",
        "modern H2O conversion location",
    )
    source = replace_once(
        source,
        '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))',
        '    write.csv(df2,file=paste("TestPred",i,".csv",sep="_"))\n\n'
        "    # Predict all current ICTV species with this loop's best model\n"
        "    modern.pred<-as.data.frame(h2o.predict(best_gbm,modern.h2o))\n"
        '    names(modern.pred)[1]<-"predicted_reservoir"\n'
        "    modern.output<-cbind(modern.ids,modern.pred)\n"
        '    write.csv(modern.output,file=sprintf("Modern_ReservoirPred_%d.csv",i),row.names=F)',
        "modern prediction output",
    )

    original_cleanup = """    # Clean up
    h2o.rm("gbm_grid")
    rm(gbm_grid,best_gbm,train,test,opt,df2,optims)
}"""

    hpc_cleanup = """    # Clean up exactly as the upstream loop does before checkpointing.
    h2o.rm("gbm_grid")
    rm(gbm_grid,best_gbm,train,test,opt,df2,optims)

    # Preserve the R RNG state and accumulated results only after the loop has
    # completed and all per-loop outputs have been written. An interrupted loop
    # is therefore safely rerun from the previous completed checkpoint.
    feature.names<-as.character(data2$variable)
    class.names<-row.names(cm)
    state<-list(
        completed_loop=i,
        nloops=nloops,
        max_grid_models=grid.max.models,
        random_seed=.Random.seed,
        lr=lr, md=md, sr=sr, csr=csr, nt=nt, mr=mr,
        accuracy.st3=accuracy.st3,
        pc.accuracy=pc.accuracy,
        test.record=test.record,
        vimps=vimps,
        feature.names=feature.names,
        class.names=class.names
    )
    checkpoint.file<-file.path(checkpoint.dir,sprintf("state_loop_%04d.rds",i))
    checkpoint.tmp<-paste0(checkpoint.file,".tmp")
    saveRDS(state,checkpoint.tmp,compress=TRUE)
    if (!file.rename(checkpoint.tmp,checkpoint.file)) stop("Could not promote R checkpoint")

    # Keep only the two newest complete checkpoints.
    checkpoint.files<-sort(list.files(checkpoint.dir,pattern="^state_loop_[0-9]{4}\\\\.rds$",full.names=TRUE))
    if (length(checkpoint.files)>2) unlink(head(checkpoint.files,length(checkpoint.files)-2))

    progress.tmp<-paste0(progress.path,".tmp")
    write.csv(data.frame(
        completed_loop=i,
        total_loops=nloops,
        max_grid_models=grid.max.models,
        updated_utc=format(Sys.time(),tz="UTC",usetz=TRUE)
    ),progress.tmp,row.names=FALSE)
    if (file.exists(progress.path)) unlink(progress.path)
    if (!file.rename(progress.tmp,progress.path)) stop("Could not promote progress checkpoint")

    checkpoint.acc<-data.frame(
        run=seq_len(i),
        accuracy=accuracy.st3[seq_len(i)],
        learn_rate=lr[seq_len(i)],
        sample_rate=sr[seq_len(i)],
        max_depth=md[seq_len(i)],
        col_sample_rate=csr[seq_len(i)]
    )
    checkpoint.acc.tmp<-paste0(checkpoint.accuracy.path,".tmp")
    write.csv(checkpoint.acc,checkpoint.acc.tmp,row.names=FALSE)
    if (file.exists(checkpoint.accuracy.path)) unlink(checkpoint.accuracy.path)
    if (!file.rename(checkpoint.acc.tmp,checkpoint.accuracy.path)) stop("Could not promote checkpoint accuracy CSV")

    cat(sprintf("CHECKPOINT loop %d/%d accuracy=%.6f\\n",i,nloops,accuracy.st3[i]))
    flush.console()
}"""

    source = replace_once(
        source,
        original_cleanup,
        hpc_cleanup,
        "loop cleanup/checkpoint block",
    )

    original_final = """accs<-data.frame(accuracy.st3,pc.accuracy,lr,sr,md,csr)
colnames(accs)[2:(ntax+1)]<-row.names(cm)
row.names(vimps)<-data2$variable

# Write results summaries
write.csv(vimps,file="Reservoir_SelGen50_FI.csv",row.names = T)
write.csv(accs,file="Reservoir_SelGen50_out.csv",row.names=F)"""

    hpc_final = """if (any(is.na(accuracy.st3))) stop("Not all requested outer loops completed")
if (is.null(class.names) || is.null(feature.names)) stop("Checkpoint is missing final names")
accs<-data.frame(accuracy.st3,pc.accuracy,lr,sr,md,csr)
colnames(accs)[2:(ntax+1)]<-class.names
row.names(vimps)<-feature.names

# Write results summaries
write.csv(vimps,file="Reservoir_SelGen50_FI.csv",row.names = T)
write.csv(accs,file="Reservoir_SelGen50_out.csv",row.names=F)"""

    source = replace_once(
        source,
        original_final,
        hpc_final,
        "final summary block",
    )

    source += (
        "\n# Shut down only the isolated H2O cluster created by this run.\n"
        "try(h2o.shutdown(prompt=FALSE), silent=TRUE)\n"
    )
    return source


def parse_accuracy(output_dir: Path, expected_runs: int) -> list[dict[str, object]]:
    rows = read_csv(output_dir / "Reservoir_SelGen50_out.csv")
    if len(rows) != expected_runs:
        raise ValueError(
            f"Expected {expected_runs} accuracy rows; found {len(rows)}"
        )
    output = []
    for run, row in enumerate(rows, start=1):
        if not row.get("accuracy.st3"):
            raise ValueError(f"Run {run} is missing accuracy.st3")
        output.append({"run": run, "accuracy": float(row["accuracy.st3"])})
    return output


def aggregate_predictions(
    output_dir: Path,
    expected_runs: int,
    expected_rows: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    paths = [
        output_dir / f"Modern_ReservoirPred_{run}.csv"
        for run in range(1, expected_runs + 1)
    ]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing modern prediction files: {missing[:10]}")

    identities: dict[str, dict[str, str]] = {}
    predictions: defaultdict[str, list[str]] = defaultdict(list)
    probability_sums: defaultdict[str, defaultdict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    probability_columns: list[str] | None = None

    for run, path in enumerate(paths, start=1):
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
    assert probability_columns is not None

    consensus_rows: list[dict[str, object]] = []
    class_counts: Counter[str] = Counter()
    for ictv_id, identity in identities.items():
        counts = Counter(predictions[ictv_id])
        top_count = max(counts.values())
        tied = sorted(label for label, count in counts.items() if count == top_count)
        means = {
            column: probability_sums[ictv_id][column] / expected_runs
            for column in probability_columns
        }
        consensus = (
            tied[0]
            if len(tied) == 1
            else max(tied, key=lambda label: means.get(label, -1))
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


def validate_feature_importance(
    output_dir: Path, expected_runs: int
) -> list[dict[str, object]]:
    path = output_dir / "Reservoir_SelGen50_FI.csv"
    if not path.is_file():
        raise ValueError("Missing model feature-importance output")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    if len(rows) != 50:
        raise ValueError(f"Expected 50 selected-feature rows; found {len(rows)}")
    if len(header) != expected_runs + 1:
        raise ValueError(
            f"Feature-importance output has {len(header) - 1} runs; expected {expected_runs}"
        )
    return [
        {
            "feature": row[0],
            **{f"run_{i}": value for i, value in enumerate(row[1:], start=1)},
        }
        for row in rows
    ]


def progress_completed(output_dir: Path) -> int:
    path = output_dir / "progress.csv"
    if not path.is_file():
        return 0
    rows = read_csv(path)
    if len(rows) != 1:
        return 0
    try:
        return int(rows[0].get("completed_loop", 0))
    except ValueError:
        return 0


def cleanup_raw_outputs(output_dir: Path, keep_per_run: bool) -> None:
    if keep_per_run:
        return
    patterns = (
        "Reservoir_selGen_CM*.csv",
        "Orphans_*.csv",
        "ST5_RareVirus_*.csv",
        "TestPred_*.csv",
        "Modern_ReservoirPred_*.csv",
        "Reservoir_SelGen50_FI.csv",
        "Reservoir_SelGen50_out.csv",
    )
    for pattern in patterns:
        for path in output_dir.glob(pattern):
            path.unlink()


def result_hash_rows(paths: list[Path], output_dir: Path) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        if path.is_file():
            rows.append(
                {
                    "path": str(path.relative_to(output_dir)),
                    "sha256": sha256(path),
                }
            )
    return rows


def build_bundle(output_dir: Path, files: list[Path]) -> Path:
    bundle = output_dir / "reservoir_hpc_results.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            if path.is_file() and path != bundle:
                archive.write(path, arcname=path.name)
    return bundle



def validate_existing_completed_run(
    output_dir: Path, expected_runs: int, expected_rows: int
) -> dict[str, str]:
    """Validate a previously finalized run without requiring raw per-loop files.

    Successful runs intentionally delete the bulky per-loop prediction files after
    building the aggregate outputs. A later ``--resume`` on an already-finished run
    must therefore validate and reuse those aggregate outputs instead of trying to
    reconstruct them from deleted temporary files.
    """
    if progress_completed(output_dir) != expected_runs:
        raise ValueError("Existing run has not reached the requested final loop")

    metadata_path = output_dir / "run_metadata.csv"
    accuracy_path = output_dir / "original_test_accuracy_by_run.csv"
    consensus_path = output_dir / "modern_reservoir_predictions_consensus.csv"
    summary_path = output_dir / "modern_predicted_reservoir_summary.csv"
    features_path = output_dir / "model_feature_importance_by_run.csv"
    selected_path = output_dir / "selected_features.csv"
    hashes_path = output_dir / "result_file_hashes.csv"
    bundle_path = output_dir / "reservoir_hpc_results.zip"

    required = (
        metadata_path,
        accuracy_path,
        consensus_path,
        summary_path,
        features_path,
        selected_path,
        hashes_path,
        bundle_path,
    )
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise ValueError(
            "Completed run is missing finalized outputs: " + ", ".join(missing)
        )

    metadata_rows = read_csv(metadata_path)
    if len(metadata_rows) != 1:
        raise ValueError("Existing run metadata should contain exactly one row")
    metadata = metadata_rows[0]
    if metadata.get("status") != "completed_and_validated":
        raise ValueError("Existing run is not marked completed_and_validated")
    if int(metadata.get("outer_loops", 0)) != expected_runs:
        raise ValueError("Existing run metadata has the wrong outer-loop count")
    if int(metadata.get("completed_loops", 0)) != expected_runs:
        raise ValueError("Existing run metadata is not fully complete")

    accuracy = read_csv(accuracy_path)
    if len(accuracy) != expected_runs:
        raise ValueError(
            f"Existing accuracy output has {len(accuracy)} runs; expected {expected_runs}"
        )
    for expected_run, row in enumerate(accuracy, start=1):
        if int(row.get("run", 0)) != expected_run:
            raise ValueError("Existing accuracy output has a changed run sequence")
        float(row["accuracy"])

    consensus = read_csv(consensus_path)
    if len(consensus) != expected_rows:
        raise ValueError(
            f"Existing consensus output has {len(consensus)} species; expected {expected_rows}"
        )
    for row in consensus:
        if int(row.get("total_runs", 0)) != expected_runs:
            raise ValueError("Existing consensus output has the wrong total_runs value")
        agreement = float(row["run_agreement"])
        if not 0 <= agreement <= 1:
            raise ValueError("Existing consensus output has invalid run agreement")

    selected = read_csv(selected_path)
    if len(selected) != 50:
        raise ValueError("Existing selected-features output does not contain 50 features")

    with features_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        feature_header = next(reader)
        feature_rows = list(reader)
    if len(feature_rows) != 50:
        raise ValueError("Existing model feature-importance output does not contain 50 features")
    if len(feature_header) != expected_runs + 1:
        raise ValueError(
            "Existing model feature-importance output has the wrong run count"
        )

    hash_rows = read_csv(hashes_path)
    if not hash_rows:
        raise ValueError("Existing result hash manifest is empty")
    for row in hash_rows:
        relative = row.get("path", "")
        expected_hash = row.get("sha256", "")
        if not relative or not expected_hash:
            raise ValueError("Existing result hash manifest contains an incomplete row")
        path = output_dir / relative
        if not path.is_file():
            raise ValueError(f"Hashed result file is missing: {relative}")
        if sha256(path) != expected_hash:
            raise ValueError(f"Hashed result file changed after finalization: {relative}")

    required_bundle_names = {
        "run_config.csv",
        "run_metadata.csv",
        "selected_features.csv",
        "original_test_accuracy_by_run.csv",
        "modern_reservoir_predictions_consensus.csv",
        "modern_predicted_reservoir_summary.csv",
        "model_feature_importance_by_run.csv",
        "progress.csv",
        "reservoirPredict_selGen_hpc_adapted.R",
        "run.log",
        "result_file_hashes.csv",
    }
    with zipfile.ZipFile(bundle_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Existing result bundle is corrupt at: {bad_member}")
        missing_members = sorted(required_bundle_names - set(archive.namelist()))
        if missing_members:
            raise ValueError(
                "Existing result bundle is missing files: " + ", ".join(missing_members)
            )

    return metadata

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HPC-safe full Babayan reservoir-model runner"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 2 outer loops with at most 3 GBMs per loop in a separate smoke-test directory",
    )
    mode.add_argument(
        "--full",
        action="store_true",
        help="Run the authors' full 550 outer loops with up to 500 GBMs per loop",
    )
    parser.add_argument(
        "--outer-loops",
        type=int,
        help="Override outer-loop count (full default: 550)",
    )
    parser.add_argument(
        "--max-grid-models",
        type=int,
        help="Override maximum candidate GBMs per outer loop (full default: 500)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        help="H2O CPU threads. Defaults to scheduler allocation when detectable; otherwise 1",
    )
    parser.add_argument(
        "--h2o-max-mem",
        help="H2O Java heap limit, e.g. 64G or 16000M",
    )
    parser.add_argument(
        "--feature-importance",
        type=Path,
        default=DEFAULT_FEATURE_IMPORTANCE,
        help="Completed 50-loop feature-importance CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Full default: results/hpc_reservoir_model",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the newest completed outer-loop checkpoint",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete and replace an existing output directory",
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Allow R/H2O versions to differ from the validated baseline (diagnostic use only)",
    )
    parser.add_argument(
        "--keep-per-run",
        action="store_true",
        help="Keep raw per-run prediction/confusion-matrix files after final validation",
    )
    args = parser.parse_args()

    if args.smoke_test:
        if args.outer_loops is not None or args.max_grid_models is not None:
            raise ValueError(
                "Do not combine --smoke-test with --outer-loops or --max-grid-models"
            )
        args.outer_loops = 2
        args.max_grid_models = 3
        if args.output_dir is None:
            args.output_dir = DEFAULT_SMOKE_OUTPUT_DIR
    elif args.full:
        if args.outer_loops is not None or args.max_grid_models is not None:
            raise ValueError(
                "Do not combine --full with --outer-loops or --max-grid-models"
            )
        args.outer_loops = 550
        args.max_grid_models = 500
        if args.output_dir is None:
            args.output_dir = DEFAULT_OUTPUT_DIR
    else:
        if args.outer_loops is None or args.max_grid_models is None:
            raise ValueError(
                "Choose --smoke-test, choose --full, or provide both --outer-loops and --max-grid-models"
            )
        if args.output_dir is None:
            args.output_dir = DEFAULT_OUTPUT_DIR

    if not 2 <= args.outer_loops <= 550:
        raise ValueError("--outer-loops must be between 2 and 550")
    if not 3 <= args.max_grid_models <= 500:
        raise ValueError("--max-grid-models must be between 3 and 500")
    args.h2o_max_mem = validate_memory(args.h2o_max_mem)
    args.output_dir = args.output_dir.resolve()
    return args


def main() -> None:
    args = parse_args()
    feature_importance = args.feature_importance.resolve()
    output_dir = args.output_dir

    modern_rows, selected = validate_inputs(feature_importance)
    provenance = feature_selection_provenance(feature_importance)
    threads, thread_source = resolve_threads(args.threads)
    prepare_output(output_dir, args.resume, args.force)

    versions = runtime_versions()
    repository_commit = git_commit()
    repository_dirty = git_dirty()
    source_revision = upstream_revision()
    paths = {
        "source": SOURCE,
        "original": ORIGINAL_INPUT,
        "modern": MODERN_INPUT,
        "feature_importance": feature_importance,
    }
    hashes = {name: sha256(path) for name, path in paths.items()}
    baseline_info = validate_against_baseline(
        hashes, versions, source_revision, args.allow_version_mismatch
    )

    config = config_fields(
        args,
        threads,
        thread_source,
        feature_importance,
        hashes,
        provenance,
        versions,
        repository_commit,
        repository_dirty,
        source_revision,
        baseline_info,
    )
    config_path = output_dir / "run_config.csv"
    write_or_validate_config(config_path, config, args.resume)

    selected_path = output_dir / "selected_features.csv"
    if not args.resume:
        rows = selected_feature_rows(selected)
        write_csv(selected_path, ["rank", "feature"], rows)

    completed_before = progress_completed(output_dir)
    mode = "resume" if args.resume else "new"

    # A successful run deliberately removes raw per-loop prediction files after
    # producing validated aggregate outputs. If --resume is requested after the
    # target loop is already complete, validate those final outputs and exit
    # without starting R/H2O or requiring the deleted temporary files.
    if args.resume and completed_before == args.outer_loops:
        metadata = validate_existing_completed_run(
            output_dir, args.outer_loops, modern_rows
        )
        bundle = output_dir / "reservoir_hpc_results.zip"
        print(
            f"HPC reservoir run ({mode}): {args.outer_loops} loops, up to "
            f"{args.max_grid_models} GBMs/loop, {threads} H2O thread(s)"
        )
        print(
            f"Feature selection: {provenance['feature_selection_nloops']}-loop full ranking; "
            f"modern species: {modern_rows}"
        )
        print(f"Resuming after completed loop {completed_before}/{args.outer_loops}")
        print("Run is already completed and validated; no models were retrained.")
        mean_accuracy = metadata.get("mean_original_test_accuracy", "")
        mean_agreement = metadata.get("mean_modern_run_agreement", "")
        unanimous = metadata.get("modern_species_unanimous", "")
        agreement_ge = metadata.get("modern_species_agreement_ge_0_8", "")
        if mean_accuracy:
            print(f"Original held-out accuracy: mean={float(mean_accuracy):.3f}")
        if mean_agreement:
            print(
                f"Modern stability: mean agreement={float(mean_agreement):.3f}; "
                f"unanimous={unanimous}/{modern_rows}; >=80%={agreement_ge}/{modern_rows}"
            )
        print(f"Return bundle: {bundle}")
        return

    port = free_port()
    adapted_r = output_dir / "reservoirPredict_selGen_hpc_adapted.R"
    log_path = output_dir / "run.log"
    adapted_r.write_text(
        build_adapted_r(
            feature_importance,
            output_dir,
            args.outer_loops,
            args.max_grid_models,
            port,
            threads,
            args.h2o_max_mem,
        ),
        encoding="utf-8",
    )

    print(
        f"HPC reservoir run ({mode}): {args.outer_loops} loops, up to "
        f"{args.max_grid_models} GBMs/loop, {threads} H2O thread(s)"
    )
    if args.h2o_max_mem:
        print(f"H2O max memory: {args.h2o_max_mem}")
    print(
        f"Feature selection: {provenance['feature_selection_nloops']}-loop full ranking; "
        f"modern species: {modern_rows}"
    )
    if completed_before:
        print(f"Resuming after completed loop {completed_before}/{args.outer_loops}")
    print(f"Log: {log_path}")

    started = datetime.now(timezone.utc)
    log_mode = "a" if args.resume else "w"
    with log_path.open(log_mode, encoding="utf-8") as log:
        if args.resume:
            log.write(f"\n--- RESUME {started.isoformat()} ---\n")
            log.flush()
        completed = subprocess.run(
            ["Rscript", str(adapted_r)],
            cwd=PROJECT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "LC_ALL": os.environ.get("LC_ALL", "en_US.UTF-8")},
        )
    finished = datetime.now(timezone.utc)
    completed_loops = progress_completed(output_dir)

    status = "failed"
    validation_error = ""
    accuracy: list[dict[str, object]] = []
    consensus: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []

    if completed.returncode == 0:
        try:
            for name, path in paths.items():
                if sha256(path) != hashes[name]:
                    raise ValueError(f"Protected input changed during run: {path}")
            if completed_loops != args.outer_loops:
                raise ValueError(
                    f"R exited successfully but progress is {completed_loops}/{args.outer_loops}"
                )
            accuracy = parse_accuracy(output_dir, args.outer_loops)
            consensus, class_rows = aggregate_predictions(
                output_dir, args.outer_loops, modern_rows
            )
            feature_rows = validate_feature_importance(output_dir, args.outer_loops)
            status = "completed_and_validated"
        except Exception as exception:
            status = "failed_validation"
            validation_error = str(exception)
    else:
        validation_error = (
            f"Rscript exit code {completed.returncode}; completed checkpoint loops "
            f"{completed_loops}/{args.outer_loops}"
        )

    metadata_path = output_dir / "run_metadata.csv"
    accuracy_path = output_dir / "original_test_accuracy_by_run.csv"
    consensus_path = output_dir / "modern_reservoir_predictions_consensus.csv"
    summary_path = output_dir / "modern_predicted_reservoir_summary.csv"
    features_path = output_dir / "model_feature_importance_by_run.csv"

    if status == "completed_and_validated":
        write_csv(accuracy_path, ["run", "accuracy"], accuracy)
        write_csv(consensus_path, list(consensus[0]), consensus)
        write_csv(
            summary_path,
            ["consensus_reservoir", "species_count", "species_fraction"],
            class_rows,
        )
        write_csv(features_path, list(feature_rows[0]), feature_rows)

    accuracies = [float(row["accuracy"]) for row in accuracy]
    agreements = [float(row["run_agreement"]) for row in consensus]
    metadata = {
        "status": status,
        "exit_code": completed.returncode,
        "outer_loops": args.outer_loops,
        "completed_loops": completed_loops,
        "max_grid_models": args.max_grid_models,
        "threads": threads,
        "h2o_max_mem": args.h2o_max_mem or "",
        "h2o_port_last_process": port,
        "modern_species": modern_rows,
        "selected_feature_count": len(selected),
        **provenance,
        "repository_commit": repository_commit,
        "repository_dirty": str(repository_dirty).lower(),
        "upstream_source_revision": source_revision,
        "upstream_source_sha256": hashes["source"],
        "original_input_sha256": hashes["original"],
        "modern_input_sha256": hashes["modern"],
        "feature_importance_sha256": hashes["feature_importance"],
        "r_version": versions[0],
        "package_versions": versions[1],
        "python_version": sys.version.split()[0],
        **baseline_info,
        "started_utc_this_process": started.isoformat(),
        "finished_utc_this_process": finished.isoformat(),
        "elapsed_seconds_this_process": round((finished - started).total_seconds(), 3),
        "mean_original_test_accuracy": (
            sum(accuracies) / len(accuracies) if accuracies else ""
        ),
        "min_original_test_accuracy": min(accuracies) if accuracies else "",
        "max_original_test_accuracy": max(accuracies) if accuracies else "",
        "mean_modern_run_agreement": (
            sum(agreements) / len(agreements) if agreements else ""
        ),
        "modern_species_unanimous": (
            sum(value == 1 for value in agreements) if agreements else ""
        ),
        "modern_species_agreement_ge_0_8": (
            sum(value >= 0.8 for value in agreements) if agreements else ""
        ),
        "validation_error": validation_error,
    }
    write_csv(metadata_path, list(metadata), [metadata])

    if completed.returncode != 0:
        raise RunInterrupted(
            f"HPC model process stopped after {completed_loops}/{args.outer_loops} completed loops. "
            f"Inspect {log_path} and rerun the same command with --resume."
        )
    if status != "completed_and_validated":
        raise RuntimeError(f"HPC model outputs failed validation: {validation_error}")

    result_files = [
        config_path,
        metadata_path,
        selected_path,
        accuracy_path,
        consensus_path,
        summary_path,
        features_path,
        output_dir / "progress.csv",
        adapted_r,
        log_path,
    ]
    hashes_path = output_dir / "result_file_hashes.csv"
    hash_rows = result_hash_rows(result_files, output_dir)
    write_csv(hashes_path, ["path", "sha256"], hash_rows)
    result_files.append(hashes_path)
    bundle = build_bundle(output_dir, result_files)

    cleanup_raw_outputs(output_dir, args.keep_per_run)

    print(
        f"Completed and validated: mean original held-out accuracy "
        f"{sum(accuracies)/len(accuracies):.3f}"
    )
    print(
        f"Modern stability: mean agreement {sum(agreements)/len(agreements):.3f}; "
        f"unanimous {sum(x == 1 for x in agreements)}/{modern_rows}; "
        f">=80% {sum(x >= 0.8 for x in agreements)}/{modern_rows}"
    )
    print(f"Return bundle: {bundle}")


if __name__ == "__main__":
    try:
        main()
    except RunInterrupted as exc:
        print(f"INTERRUPTED: {exc}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
