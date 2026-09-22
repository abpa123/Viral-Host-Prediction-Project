#!/usr/bin/env python3
"""Frozen ESM-2 external prediction for the accepted modern reservoir cohort."""
import argparse, os
from pathlib import Path
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch
from Bio import SeqIO
from Bio.Seq import Seq
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import make_scorer
from transformers import AutoModel, AutoTokenizer

SEED = 20260828
MAX_RESIDUES = 1022
ALLOWED = set("ACDEFGHIKLMNPQRSTVWYBXZUO")
MODELS = {
    "35m": ("facebook/esm2_t12_35M_UR50D", 480, "babayan_esm2_t12_35m_virus_embeddings.csv"),
    "650m": ("facebook/esm2_t33_650M_UR50D", 1280, "babayan_esm2_t33_650m_virus_embeddings.csv"),
}
GRID = [
    {"svm__kernel": ["linear"], "svm__C": [0.1, 1.0, 10.0]},
    {"svm__kernel": ["rbf"], "svm__C": [0.1, 1.0, 10.0], "svm__gamma": ["scale", 0.01]},
]

def safe_ba(y, p):
    labels = np.unique(y)
    return recall_score(y, p, labels=labels, average="macro", zero_division=0)

def choose_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

def rec_index(path):
    out = {}
    for r in SeqIO.parse(path, "genbank"):
        keys = {str(r.id), str(r.name), str(r.id).split(".")[0], str(r.name).split(".")[0]}
        for a in r.annotations.get("accessions", []): keys |= {str(a), str(a).split(".")[0]}
        for k in keys: out.setdefault(k, r)
    return out

def q1(feature, name, default=""):
    vals = feature.qualifiers.get(name, [])
    return str(vals[0]).strip() if vals else default

def protein_from_cds(feature, record):
    if "pseudo" in feature.qualifiers or "pseudogene" in feature.qualifiers: return None
    s = q1(feature, "translation", "").replace(" ", "").replace("\n", "").upper()
    if not s:
        nt = str(feature.extract(record.seq)).upper().replace("U", "T")
        nt = nt[int(q1(feature, "codon_start", "1")) - 1:]
        nt = nt[:len(nt) - len(nt) % 3]
        if not nt: return None
        s = str(Seq(nt).translate(table=int(q1(feature, "transl_table", "1")), to_stop=False)).upper()
    if s.endswith("*"): s = s[:-1]
    if not s or "*" in s or (set(s) - ALLOWED): return None
    return s

def embed_batch(model, tok, seqs, device):
    e = tok(seqs, add_special_tokens=True, padding=True, return_attention_mask=True,
            return_special_tokens_mask=True, return_tensors="pt")
    special = e.pop("special_tokens_mask").to(device)
    e = {k: v.to(device) for k, v in e.items()}
    with torch.inference_mode(): h = model(**e).last_hidden_state
    valid = e["attention_mask"].bool() & ~special.bool()
    vf = valid.unsqueeze(-1).to(h.dtype)
    return ((h * vf).sum(1) / vf.sum(1)).float().cpu().numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--model", choices=MODELS, default="35m")
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()
    root = Path(a.project_root).expanduser().resolve()
    model_name, dim, hist_name = MODELS[a.model]
    val_path = root / "data/metadata/validation/modern_reservoir_validation_set.csv"
    gb_path = root / "data/raw/modern_vertebrate_genbank_records.gb"
    folds_path = root / "data/metadata/modeling/reservoir_benchmark_folds.csv"
    hist_path = root / "data/processed/modeling" / hist_name
    for p in (val_path, gb_path, folds_path, hist_path):
        if not p.exists(): raise FileNotFoundError(p)

    val = pd.read_csv(val_path)
    modern = val[val.validation_status.eq("accepted")].copy().reset_index(drop=True)
    if len(modern) != 92: raise ValueError(f"Expected 92 accepted viruses, found {len(modern)}")
    idx = rec_index(gb_path)

    proteins, owners = [], []
    for i, r in modern.iterrows():
        accs = [x.strip() for x in str(r.selected_accessions).split(";") if x.strip()]
        for acc in accs:
            rec = idx.get(acc) or idx.get(acc.split(".")[0])
            if rec is None: raise ValueError(f"Missing GenBank record {acc}")
            for f in rec.features:
                if f.type != "CDS": continue
                s = protein_from_cds(f, rec)
                if s:
                    proteins.append(s); owners.append(i)
    if not proteins: raise ValueError("No usable modern proteins")

    chunk_seq, chunk_owner, chunk_len = [], [], []
    for j, s in enumerate(proteins):
        for start in range(0, len(s), MAX_RESIDUES):
            q = s[start:start + MAX_RESIDUES]
            chunk_seq.append(q); chunk_owner.append(j); chunk_len.append(len(q))

    device = choose_device()
    print(f"Loading {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    if int(model.config.hidden_size) != dim: raise ValueError(model.config.hidden_size)
    model.eval().to(device)
    print(f"Device: {device}")
    print(f"Modern viruses: {len(modern)}")
    print(f"Proteins: {len(proteins)}")
    print(f"Chunks: {len(chunk_seq)}")

    ce = np.empty((len(chunk_seq), dim), np.float32)
    bs = a.batch_size
    for start in range(0, len(chunk_seq), bs):
        stop = min(start + bs, len(chunk_seq))
        ce[start:stop] = embed_batch(model, tok, chunk_seq[start:stop], device)
        if stop % 100 < bs or stop == len(chunk_seq): print(f"Embedded chunks: {stop}/{len(chunk_seq)}")

    pe = np.empty((len(proteins), dim), np.float32)
    chunk_owner = np.asarray(chunk_owner); chunk_len = np.asarray(chunk_len, float)
    for j in range(len(proteins)):
        m = chunk_owner == j
        pe[j] = np.average(ce[m], axis=0, weights=chunk_len[m])

    ve = np.empty((len(modern), dim), np.float32)
    owners = np.asarray(owners)
    plen = np.asarray([len(x) for x in proteins], float)
    for i in range(len(modern)):
        m = owners == i
        if not m.any(): raise ValueError(f"No usable proteins for {modern.loc[i, 'ictv_id']}")
        ve[i] = np.average(pe[m], axis=0, weights=plen[m])

    hist = pd.read_csv(hist_path)
    folds = pd.read_csv(folds_path)
    feat = [c for c in hist.columns if c.startswith("esm2_")]
    if len(feat) != dim: raise ValueError(f"Historical embedding width {len(feat)} != {dim}")
    train = folds[["genbank_accession", "reservoir"]].merge(hist, on="genbank_accession", validate="one_to_one")
    X, y = train[feat].to_numpy(float), train.reservoir.astype(str).to_numpy()

    pipe = Pipeline([("scale", StandardScaler()), ("svm", SVC(class_weight="balanced"))])
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, GRID, scoring=make_scorer(safe_ba), cv=cv, n_jobs=-1, refit=True)
    search.fit(X, y)
    pred = search.predict(ve)

    out = root / "results" / f"modern_esm2_{a.model}_external"
    out.mkdir(parents=True, exist_ok=True)
    emb = pd.DataFrame(ve, columns=[f"esm2_{i:03d}" for i in range(dim)])
    emb.insert(0, "ictv_id", modern.ictv_id.values)
    emb.to_csv(out / "modern_virus_embeddings.csv", index=False)
    p = modern[["ictv_id","ictv_species","family","genus","virus_name","mapped_babayan_class","eligible_exact_species_holdout"]].copy()
    p = p.rename(columns={"mapped_babayan_class":"true_reservoir"})
    p["predicted_reservoir"] = pred
    p["correct"] = p.true_reservoir.eq(p.predicted_reservoir)
    p.to_csv(out / "modern_predictions.csv", index=False)
    pd.DataFrame([{"model": model_name, "n": len(p), "cv_balanced_accuracy": search.best_score_, **search.best_params_}]).to_csv(out / "run_summary.csv", index=False)
    print(f"Historical CV BA: {search.best_score_:.3f}")
    print(f"Best params: {search.best_params_}")
    print(f"Modern accuracy: {p.correct.mean():.3f}")
    print(f"Saved: {out}")

if __name__ == "__main__": main()
