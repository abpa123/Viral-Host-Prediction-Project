#!/usr/bin/env python3
"""Train the frozen 4-mer baseline historically and predict accepted modern viruses."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT = Path(__file__).resolve().parents[1]
SEED = 20260828
KMERS = ["".join(x) for x in product("ACGT", repeat=4)]
KMER_INDEX = {k: i for i, k in enumerate(KMERS)}
GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.1, 1.0, 10.0]},
    {"svm__kernel": ["rbf"], "svm__C": [0.1, 1.0, 10.0], "svm__gamma": ["scale", 0.01]},
]


def safe_ba(y, p):
    labels = np.unique(y)
    return recall_score(y, p, labels=labels, average="macro", zero_division=0)


def fourmer(sequence):
    s = str(sequence).upper().replace("U", "T")
    counts = np.zeros(256, float)
    valid = 0
    for i in range(len(s) - 3):
        j = KMER_INDEX.get(s[i:i + 4])
        if j is not None:
            counts[j] += 1
            valid += 1
    if not valid:
        raise ValueError("Sequence contains no valid 4-mers")
    return counts / valid


def record_index(path):
    out = {}
    for record in SeqIO.parse(path, "genbank"):
        keys = {record.id, record.name, record.id.split(".")[0], record.name.split(".")[0]}
        keys.update(record.annotations.get("accessions", []))
        for key in keys:
            out.setdefault(str(key), record)
    return out


def main():
    folds = pd.read_csv(PROJECT / "data/metadata/modeling/reservoir_benchmark_folds.csv")
    hist = pd.read_csv(PROJECT / "data/processed/modeling/babayan_4mer_features.csv")
    validation = pd.read_csv(PROJECT / "data/metadata/validation/modern_reservoir_validation_set.csv")
    records = record_index(PROJECT / "data/raw/modern_vertebrate_genbank_records.gb")

    modern = validation.loc[validation.validation_status.eq("accepted")].copy().reset_index(drop=True)
    if len(modern) != 92:
        raise ValueError(f"Expected 92 accepted modern viruses; found {len(modern)}")

    modern_features = []
    for row in modern.itertuples(index=False):
        accessions = [x.strip() for x in str(row.selected_accessions).split(";") if x.strip()]
        parts = []
        for accession in accessions:
            record = records.get(accession) or records.get(accession.split(".")[0])
            if record is None:
                raise ValueError(f"Missing GenBank record: {accession}")
            parts.append(str(record.seq))
        modern_features.append(fourmer("".join(parts)))
    X_modern = np.vstack(modern_features)

    feature_cols = [f"kmer_{k}" for k in KMERS]
    train = folds[["genbank_accession", "reservoir"]].merge(
        hist[["genbank_accession"] + feature_cols], on="genbank_accession", validate="one_to_one"
    )
    X = train[feature_cols].to_numpy(float)
    y = train.reservoir.astype(str).to_numpy()

    model = Pipeline([("scale", StandardScaler()), ("svm", SVC(class_weight="balanced"))])
    search = GridSearchCV(
        model, GRID, scoring=make_scorer(safe_ba),
        cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=-1, refit=True,
    )
    search.fit(X, y)
    prediction = search.predict(X_modern)

    out = PROJECT / "results/modern_4mer_external"
    out.mkdir(parents=True, exist_ok=True)
    pred = modern[[
        "ictv_id", "ictv_species", "family", "genus", "virus_name",
        "mapped_babayan_class", "eligible_exact_species_holdout",
    ]].rename(columns={"mapped_babayan_class": "true_reservoir"})
    pred["predicted_reservoir"] = prediction
    pred["correct"] = pred.true_reservoir.eq(pred.predicted_reservoir)
    pred.to_csv(out / "modern_predictions.csv", index=False)
    pd.DataFrame([{
        "n": len(pred), "historical_cv_balanced_accuracy": search.best_score_,
        "modern_accuracy": pred.correct.mean(), **search.best_params_,
    }]).to_csv(out / "run_summary.csv", index=False)

    print(f"Historical CV BA: {search.best_score_:.3f}")
    print(f"Modern accuracy: {pred.correct.mean():.3f}")
    print(f"Saved: {out.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
