#!/usr/bin/env python3
"""Final two-axis and directional-error analyses for viral reservoir prediction."""
from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

warnings.filterwarnings("ignore", category=PerfectSeparationWarning)

SEED = 20260921
SCHEMES = ["matched_random", "genus_holdout", "family_holdout"]


def add_matched_folds(bench):
    b = bench.copy()
    b["matched_random_fold"] = np.nan
    eligible = b.taxonomy_holdout_eligible.astype(str).str.lower().eq("true")
    idx = np.flatnonzero(eligible)
    y = b.loc[eligible, "reservoir"].astype(str).to_numpy()
    splitter = StratifiedKFold(5, shuffle=True, random_state=20260828)
    for fold, (_, test) in enumerate(splitter.split(np.zeros((len(y), 1)), y), 1):
        b.loc[b.index[idx[test]], "matched_random_fold"] = fold
    return b


def prepare_historical_hits(blast, bench):
    qlen = blast.loc[blast.query_accession.eq(blast.subject_accession)].groupby("query_accession").alignment_length.max()
    hit = blast.copy()
    hit["query_length"] = hit.query_accession.map(qlen)
    hit["similarity"] = (hit.percent_identity / 100) * np.minimum(1, hit.alignment_length / hit.query_length)
    truth = bench.set_index("genbank_accession").reservoir.astype(str)
    hit["neighbor_reservoir"] = hit.subject_accession.map(truth)
    return hit


def historical_neighborhoods(bench, hit):
    rows = []
    for scheme, fold_col in [("matched_random", "matched_random_fold"), ("genus_holdout", "genus_fold"), ("family_holdout", "family_fold")]:
        for fold in range(1, 6):
            test = bench.loc[bench[fold_col].eq(fold)]
            train = set(bench.loc[bench[fold_col].notna() & bench[fold_col].ne(fold), "genbank_accession"].astype(str))
            for row in test.itertuples(index=False):
                g = hit.loc[hit.query_accession.eq(row.genbank_accession) & hit.subject_accession.isin(train)].sort_values(
                    ["similarity", "bit_score"], ascending=False
                )
                nearest = g.iloc[0] if len(g) else None
                item = {
                    "evaluation": scheme, "outer_fold": fold, "genbank_accession": row.genbank_accession,
                    "reservoir": row.reservoir, "virus_family": row.virus_family, "virus_genus": row.virus_genus,
                    "coverage_adjusted_similarity": float(nearest.similarity) if nearest is not None else 0.0,
                }
                for k in (3, 5, 10):
                    top = g.head(k)
                    same = top.neighbor_reservoir.eq(row.reservoir).astype(float)
                    item[f"w{k}"] = float(np.average(same, weights=top.similarity)) if len(top) and top.similarity.sum() else 0.0
                    item[f"u{k}"] = float(same.mean()) if len(top) else 0.0
                    item[f"n{k}"] = len(top)
                top5 = g.head(5)
                if len(top5):
                    support = top5.groupby("neighbor_reservoir").similarity.sum().sort_values(ascending=False)
                    item["local_dominant_reservoir"] = support.index[0]
                    item["local_dominant_support"] = float(support.iloc[0] / support.sum())
                else:
                    item["local_dominant_reservoir"] = ""
                    item["local_dominant_support"] = 0.0
                rows.append(item)
    return pd.DataFrame(rows)


def prepare_modern_hits(root, bench, validation):
    d = root / "results/modern_continuous_novelty_20260921"
    hit = pd.read_csv(d / "modern_vs_babayan_blast.tsv.gz", sep="\t")
    qmap = pd.read_csv(d / "modern_query_map.csv")
    hit = hit.merge(qmap[["query_id", "ictv_id"]], on="query_id", validate="many_to_one")
    hit["similarity"] = (hit.percent_identity / 100) * np.minimum(1, hit.alignment_length / hit.query_length)
    hist = bench[["genbank_accession", "reservoir"]].rename(columns={"genbank_accession": "subject_accession", "reservoir": "neighbor_reservoir"})
    hit = hit.merge(hist, on="subject_accession", validate="many_to_one")
    # One similarity per historical accession per modern virus, taking the best selected segment.
    hit = hit.sort_values("similarity", ascending=False).groupby(["ictv_id", "subject_accession"], as_index=False).first()
    truth = validation.loc[validation.validation_status.eq("accepted"), ["ictv_id", "mapped_babayan_class"]].rename(columns={"mapped_babayan_class": "true_reservoir"})
    return hit.merge(truth, on="ictv_id", validate="many_to_one")


def modern_neighborhoods(hit):
    rows = []
    for vid, g in hit.groupby("ictv_id"):
        g = g.sort_values("similarity", ascending=False)
        truth = g.true_reservoir.iloc[0]
        item = {"ictv_id": vid, "true_reservoir": truth, "coverage_adjusted_similarity": float(g.similarity.iloc[0]) if len(g) else 0.0}
        for k in (3, 5, 10):
            top = g.head(k)
            same = top.neighbor_reservoir.eq(truth).astype(float)
            item[f"w{k}"] = float(np.average(same, weights=top.similarity)) if len(top) and top.similarity.sum() else 0.0
            item[f"u{k}"] = float(same.mean()) if len(top) else 0.0
            item[f"n{k}"] = len(top)
        top5 = g.head(5)
        support = top5.groupby("neighbor_reservoir").similarity.sum().sort_values(ascending=False)
        item["local_dominant_reservoir"] = support.index[0]
        item["local_dominant_support"] = float(support.iloc[0] / support.sum())
        rows.append(item)
    return pd.DataFrame(rows)


def historical_predictions(root, bench):
    frames = []

    kmer = pd.read_csv(root / "results/reservoir_baseline_nested_tuning/predictions.csv")
    kmer = kmer.loc[kmer.representation.eq("4mer_256")].copy()
    kmer["evaluation"] = kmer.evaluation.str.replace("_370", "", regex=False).str.replace("_437", "", regex=False)
    kmer = kmer.loc[kmer.evaluation.isin(SCHEMES)].rename(columns={"fold": "outer_fold"})
    frames.append(kmer[["evaluation", "outer_fold", "genbank_accession", "reservoir", "representation", "predicted_reservoir", "correct"]])

    esm = pd.read_csv(root / "results/reservoir_esm2_baseline/predictions.csv")
    esm = esm.loc[esm.evaluation.isin(SCHEMES)].copy()
    esm["representation"] = "esm2"
    esm = esm.rename(columns={"true_reservoir": "reservoir"})
    frames.append(esm[["evaluation", "outer_fold", "genbank_accession", "reservoir", "representation", "predicted_reservoir", "correct"]])

    pn = pd.read_csv(root / "results/reservoir_babayan_pn/predictions.csv")
    pn = pn.loc[pn.evaluation.isin(SCHEMES)].copy()
    pn["representation"] = "pn"
    pn = pn.rename(columns={"true_reservoir": "reservoir"})
    frames.append(pn[["evaluation", "outer_fold", "genbank_accession", "reservoir", "representation", "predicted_reservoir", "correct"]])

    e650_path = root / "results/reservoir_esm2_650m_sensitivity/predictions.csv"
    if e650_path.exists():
        e650 = pd.read_csv(e650_path)
        e650 = e650.loc[e650.evaluation.isin(SCHEMES)].copy()
        e650["representation"] = "esm2_650m"
        e650 = e650.rename(columns={"true_reservoir": "reservoir"})
        frames.append(e650[["evaluation", "outer_fold", "genbank_accession", "reservoir", "representation", "predicted_reservoir", "correct"]])

    d = pd.concat(frames, ignore_index=True)
    return d.merge(bench[["genbank_accession", "virus_family", "virus_genus"]], on="genbank_accession", validate="many_to_one")


def modern_predictions(root, validation):
    frames = []
    specs = [("4mer_256", root / "results/modern_4mer_external/modern_predictions.csv"), ("esm2_35m", root / "results/modern_esm2_35m_external/modern_predictions.csv")]
    for rep, path in specs:
        if not path.exists():
            raise FileNotFoundError(path)
        d = pd.read_csv(path)
        d["representation"] = rep
        frames.append(d)
    out = pd.concat(frames, ignore_index=True)
    meta = validation.loc[validation.validation_status.eq("accepted"), ["ictv_id", "family", "genus", "training_species_overlap_any"]]
    return out.merge(meta, on=["ictv_id", "family", "genus"], validate="many_to_one")


def design(df, support_col, historical=True):
    parts = [np.ones(len(df)), df[support_col].to_numpy(float) / 0.2, np.log10(np.clip(df.coverage_adjusted_similarity.to_numpy(float), 1e-12, None))]
    if historical:
        parts.extend([(df.evaluation == x).to_numpy(float) for x in ["genus_holdout", "family_holdout"]])
        cats = sorted(df.reservoir.astype(str).unique())[1:]
        parts.extend([(df.reservoir.astype(str) == x).to_numpy(float) for x in cats])
    else:
        parts.append(df.training_species_overlap_any.astype(int).to_numpy(float))
    return np.column_stack(parts)


def logistic_fit(X, y):
    try:
        fit = sm.GLM(y, X, family=sm.families.Binomial()).fit(maxiter=100, disp=0)
    except Exception:
        return None
    return fit.params if np.all(np.isfinite(fit.params)) else None


def cluster_bootstrap_or(df, support_col, cluster_col, n_boot, historical=True):
    X, y = design(df, support_col, historical), df.correct.astype(int).to_numpy()
    beta = logistic_fit(X, y)
    if beta is None:
        raise RuntimeError("Primary logistic model did not converge")
    clusters = np.array(sorted(df[cluster_col].astype(str).unique()))
    carr = df[cluster_col].astype(str).to_numpy()
    groups = {c: np.flatnonzero(carr == c) for c in clusters}
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        idx = np.concatenate([groups[c] for c in sampled])
        b = logistic_fit(X[idx], y[idx])
        if b is not None and np.isfinite(b[1]) and abs(float(b[1])) < 20:
            vals.append(math.exp(float(b[1])))
    if not vals:
        raise RuntimeError("No valid cluster-bootstrap fits")
    q = np.quantile(vals, [0.025, 0.975])
    return math.exp(beta[1]), q[0], q[1], len(vals), True


def cluster_rate_ci(df, cluster_col, n_boot):
    agg = df.assign(_n=1, _s=df.attracted.astype(int)).groupby(cluster_col)[["_n", "_s"]].sum()
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(agg), np.repeat(1 / len(agg), len(agg)), size=n_boot)
    denom = weights @ agg._n.to_numpy()
    numer = weights @ agg._s.to_numpy()
    return np.quantile(numer / denom, [0.025, 0.975])


def conditional_permutation(df, n_perm):
    rng = np.random.default_rng(SEED)
    observed = df.attracted.mean()
    truth = df.true_reservoir.astype(str).to_numpy()
    local = df.local_dominant_reservoir.astype(str).to_numpy()
    pred = df.predicted_reservoir.astype(str).to_numpy()
    idx_by_truth = {t: np.flatnonzero(truth == t) for t in np.unique(truth)}
    vals = np.empty(n_perm)
    for b in range(n_perm):
        perm = local.copy()
        for idx in idx_by_truth.values():
            perm[idx] = rng.permutation(perm[idx])
        vals[b] = np.mean(pred == perm)
    p = (1 + np.sum(vals >= observed)) / (n_perm + 1)
    return observed, vals.mean(), *np.quantile(vals, [0.025, 0.975]), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--support-bootstrap", type=int, default=2500)
    ap.add_argument("--modern-bootstrap", type=int, default=5000)
    ap.add_argument("--attraction-bootstrap", type=int, default=20000)
    ap.add_argument("--permutations", type=int, default=10000)
    args = ap.parse_args()
    root = args.repo.resolve()
    out = root / "results/evolutionary_predictability_final"
    out.mkdir(parents=True, exist_ok=True)

    bench = add_matched_folds(pd.read_csv(root / "data/metadata/modeling/reservoir_benchmark_folds.csv"))
    validation = pd.read_csv(root / "data/metadata/validation/modern_reservoir_validation_set.csv")
    blast = pd.read_csv(root / "data/processed/modeling/babayan_pairwise_blast.tsv.gz", sep="\t")
    hneigh = historical_neighborhoods(bench, prepare_historical_hits(blast, bench))
    mneigh = modern_neighborhoods(prepare_modern_hits(root, bench, validation))
    hneigh.to_csv(out / "historical_neighbor_support.csv", index=False)
    mneigh.to_csv(out / "modern_neighbor_support.csv", index=False)

    hp = historical_predictions(root, bench).merge(hneigh, on=["evaluation", "outer_fold", "genbank_accession", "reservoir", "virus_family", "virus_genus"], validate="many_to_one")
    mp = modern_predictions(root, validation).merge(mneigh, on=["ictv_id", "true_reservoir"], validate="many_to_one")

    # Primary support models.
    support_rows = []
    for rep, g in hp.groupby("representation"):
        point, lo, hi, valid, ok = cluster_bootstrap_or(g, "w5", "virus_family", args.support_bootstrap, True)
        support_rows.append({"cohort": "historical_pooled", "representation": rep, "n": len(g), "or_per_0p2": point, "ci_low": lo, "ci_high": hi, "valid": valid, "requested": args.support_bootstrap, "converged": ok})
    for rep, allg in mp.groupby("representation"):
        for subset, g in [("all92", allg), ("strict36", allg.loc[allg.eligible_exact_species_holdout.astype(bool)])]:
            point, lo, hi, valid, ok = cluster_bootstrap_or(g, "w5", "genus", args.modern_bootstrap, False)
            support_rows.append({"cohort": f"modern_{subset}", "representation": rep, "n": len(g), "or_per_0p2": point, "ci_low": lo, "ci_high": hi, "valid": valid, "requested": args.modern_bootstrap, "converged": ok})
    pd.DataFrame(support_rows).to_csv(out / "primary_support_cluster_bootstrap.csv", index=False)

    # High-familiarity challenge set and support-stratified accuracy.
    challenge_rows = []
    for cohort, d in [("historical_matched", hp.loc[hp.evaluation.eq("matched_random")]), ("modern_all92", mp)]:
        for rep, g in d.groupby("representation"):
            high = g.coverage_adjusted_similarity.ge(0.5)
            for support_group, mask in [("low", g.w5.le(0.4)), ("high", g.w5.gt(0.8))]:
                x = g.loc[high & mask]
                challenge_rows.append({"cohort": cohort, "representation": rep, "support_group": support_group, "n": len(x), "accuracy": x.correct.mean() if len(x) else np.nan})
    pd.DataFrame(challenge_rows).to_csv(out / "high_familiarity_challenge.csv", index=False)

    # Directional error-attraction mechanism.
    attraction_rows, perm_rows = [], []
    hcases = hp.copy()
    hcases["true_reservoir"] = hcases.reservoir
    mcases = mp.copy()
    attraction_sets = [("historical", hcases, "virus_family")]
    attraction_sets += [("modern_all92", mcases, "genus")]
    attraction_sets += [("modern_strict36", mcases.loc[mcases.eligible_exact_species_holdout.astype(bool)], "genus")]
    for cohort, d, cluster in attraction_sets:
        group_cols = ["representation", "evaluation"] if cohort == "historical" else "representation"
        for keys, g in d.groupby(group_cols):
            if cohort == "historical":
                rep, evaluation = keys
            else:
                rep, evaluation = keys, cohort.replace("modern_", "")
            g = g.copy()
            g["discordant_local"] = g.local_dominant_reservoir.notna() & g.local_dominant_reservoir.ne(g.true_reservoir)
            g["attracted"] = g.predicted_reservoir.eq(g.local_dominant_reservoir)
            errors = g.loc[g.discordant_local & ~g.correct.astype(bool)].copy()
            if not len(errors):
                continue
            lo, hi = cluster_rate_ci(errors, cluster, args.attraction_bootstrap)
            attraction_rows.append({"cohort": cohort, "evaluation": evaluation, "representation": rep, "n_discordant_errors": len(errors), "attraction_rate": errors.attracted.mean(), "ci_low": lo, "ci_high": hi})
            obs, null, qlo, qhi, p = conditional_permutation(errors, args.permutations)
            perm_rows.append({"cohort": cohort, "evaluation": evaluation, "representation": rep, "n_discordant_errors": len(errors), "observed_attraction_rate": obs, "null_mean": null, "null_q025": qlo, "null_q975": qhi, "permutation_p": p})
    pd.DataFrame(attraction_rows).to_csv(out / "error_attraction_cluster_bootstrap.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(out / "error_attraction_permutation_tests.csv", index=False)

    hp.to_csv(out / "historical_prediction_level.csv", index=False)
    mp.to_csv(out / "modern_prediction_level.csv", index=False)
    print(f"Saved final evolutionary-predictability analyses: {out.relative_to(root)}")


if __name__ == "__main__":
    main()
