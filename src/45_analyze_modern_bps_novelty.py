#!/usr/bin/env python3
"""Reproduce Stage 2 BPS-vs-continuous-familiarity analyses.

Repository reproducibility utility for the frozen BPS-versus-familiarity analysis.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

SEED = 20260921


def firth_penloglik(beta, X, y):
    eta = X @ beta
    ll = np.sum(y * (-np.logaddexp(0, -eta)) + (1 - y) * (-np.logaddexp(0, eta)))
    p = expit(eta)
    w = np.clip(p * (1 - p), 1e-12, None)
    info = X.T @ (w[:, None] * X)
    sign, logdet = np.linalg.slogdet(info)
    return ll + 0.5 * logdet if sign > 0 and np.isfinite(logdet) else -np.inf


def firth_fit(X, y, max_iter=120, tol=1e-8, max_step=5.0):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1], float)
    pll = firth_penloglik(beta, X, y)
    for it in range(max_iter):
        eta = X @ beta
        p = expit(eta)
        w = np.clip(p * (1 - p), 1e-10, None)
        info = X.T @ (w[:, None] * X)
        try:
            info_inv = np.linalg.inv(info)
        except np.linalg.LinAlgError:
            info_inv = np.linalg.pinv(info)
        h = w * np.einsum('ij,jk,ik->i', X, info_inv, X)
        u_star = X.T @ (y - p + h * (0.5 - p))
        try:
            step = np.linalg.solve(info, u_star)
        except np.linalg.LinAlgError:
            step = np.linalg.pinv(info) @ u_star
        max_abs = float(np.max(np.abs(step)))
        if max_abs > max_step:
            step *= max_step / max_abs
        factor = 1.0
        candidate = beta.copy()
        candidate_pll = pll
        for _ in range(20):
            trial = beta + factor * step
            trial_pll = firth_penloglik(trial, X, y)
            if np.isfinite(trial_pll) and trial_pll >= pll - 1e-12:
                candidate = trial
                candidate_pll = trial_pll
                break
            factor *= 0.5
        delta = candidate - beta
        beta = candidate
        pll = candidate_pll
        if float(np.max(np.abs(delta))) < tol:
            return beta, True, it + 1, pll
    return beta, False, max_iter, pll


def design(df, predictors):
    return np.column_stack([np.ones(len(df))] + [df[p].to_numpy(float) for p in predictors])


def cluster_bootstrap_coefs(df, predictors, n_boot, seed=SEED):
    X = design(df, predictors)
    y = df['y'].to_numpy(int)
    carr = df['genus'].astype(str).to_numpy()
    clusters = np.array(sorted(np.unique(carr)))
    groups = {c: np.flatnonzero(carr == c) for c in clusters}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        idx = np.concatenate([groups[c] for c in sampled])
        beta, ok, _, _ = firth_fit(X[idx], y[idx])
        if ok and np.all(np.isfinite(beta)):
            out.append(beta)
    return np.asarray(out)


def auc_pairwise(y, p):
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    comp = pos[:, None] - neg[None, :]
    return float((np.sum(comp > 0) + 0.5 * np.sum(comp == 0)) / (len(pos) * len(neg)))


def metrics(y, p):
    p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, int)
    return {
        'auc': auc_pairwise(y, p),
        'brier': float(np.mean((p - y) ** 2)),
        'log_loss': float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def logo_predictions(df, predictors):
    df = df.reset_index(drop=True)
    carr = df['genus'].astype(str).to_numpy()
    pred = np.full(len(df), np.nan)
    for c in sorted(np.unique(carr)):
        te = np.flatnonzero(carr == c)
        tr = np.flatnonzero(carr != c)
        beta, ok, _, _ = firth_fit(design(df.iloc[tr], predictors), df.iloc[tr]['y'].to_numpy(int), max_iter=200)
        if not ok:
            raise RuntimeError(f'Firth failed for leave-one-genus-out fold {c}')
        pred[te] = expit(design(df.iloc[te], predictors) @ beta)
    return pred


def bootstrap_metric_contrast(df, pa, pb, n_boot, seed=SEED):
    y = df['y'].to_numpy(int)
    carr = df['genus'].astype(str).to_numpy()
    clusters = np.array(sorted(np.unique(carr)))
    groups = {c: np.flatnonzero(carr == c) for c in clusters}
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in ('auc', 'brier', 'log_loss')}
    for _ in range(n_boot):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        idx = np.concatenate([groups[c] for c in sampled])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        ma = metrics(yy, pa[idx])
        mb = metrics(yy, pb[idx])
        for k in vals:
            vals[k].append(ma[k] - mb[k])
    point_a = metrics(y, pa)
    point_b = metrics(y, pb)
    rows = []
    for k, values in vals.items():
        arr = np.asarray(values, float)
        q = np.quantile(arr, [0.025, 0.5, 0.975])
        rows.append({
            'metric': k,
            'difference_point': point_a[k] - point_b[k],
            'ci95_low': q[0],
            'bootstrap_median': q[1],
            'ci95_high': q[2],
            'valid_bootstrap': len(arr),
            'requested_bootstrap': n_boot,
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--novelty-csv')
    ap.add_argument('--bps-csv')
    ap.add_argument('--outdir')
    ap.add_argument('--bootstrap', type=int, default=5000)
    ap.add_argument('--metric-bootstrap', type=int, default=5000)
    args = ap.parse_args()

    root = args.repo.resolve()
    novelty_csv = Path(args.novelty_csv) if args.novelty_csv else root / 'results/modern_continuous_novelty_20260921/modern_sequence_novelty.csv'
    bps_csv = Path(args.bps_csv) if args.bps_csv else root / 'results/modern_bps_reliability/modern_bps_per_virus.csv'
    out = Path(args.outdir) if args.outdir else root / 'results/modern_bps_continuous_novelty'
    out.mkdir(parents=True, exist_ok=True)
    nov = pd.read_csv(novelty_csv)
    bps = pd.read_csv(bps_csv)
    keys = ['ictv_id', 'ictv_species', 'family', 'genus', 'virus_name']
    df = bps.merge(nov, on=keys, validate='one_to_one', suffixes=('_bps', '_nov'))
    if len(df) != 92:
        raise ValueError(f'Expected 92 merged viruses; found {len(df)}')

    def stratum(row):
        if bool(row['training_species_overlap_any']):
            return 'species_overlap'
        if bool(row['training_genus_overlap']):
            return 'new_species_same_genus'
        if bool(row['training_family_overlap']):
            return 'unseen_genus_same_family'
        return 'unseen_family'

    df['novelty_stratum'] = df.apply(stratum, axis=1)
    df['y'] = df['correct'].astype(int)
    df['bps10'] = df['bps'] / 0.1
    df['logsim'] = np.log10(df['coverage_adjusted_similarity'])
    df['logbitsim'] = np.log10(df['self_normalized_bit_score'])
    df['species_overlap_binary'] = df['training_species_overlap_any'].astype(int)
    df.to_csv(out / 'modern_bps_continuous_novelty_merged.csv', index=False)

    dist_rows = []
    groups = [('overall', df)] + list(df.groupby('novelty_stratum', sort=False))
    for name, g in groups:
        dist_rows.append({
            'subset': name,
            'n': len(g),
            'correct': int(g['y'].sum()),
            'errors': int((1 - g['y']).sum()),
            'n_genera': g['genus'].nunique(),
            'similarity_median': g['coverage_adjusted_similarity'].median(),
            'similarity_q25': g['coverage_adjusted_similarity'].quantile(0.25),
            'similarity_q75': g['coverage_adjusted_similarity'].quantile(0.75),
            'bps_median': g['bps'].median(),
            'spearman_bps_similarity': spearmanr(g['bps'], g['coverage_adjusted_similarity']).statistic if len(g) > 2 else np.nan,
        })
    pd.DataFrame(dist_rows).to_csv(out / 'modern_novelty_distribution.csv', index=False)

    subsets = {
        'overall': df.copy(),
        'strict_exact_species_holdout': df[df['eligible_exact_species_holdout_bps'].astype(bool)].copy(),
        'new_species_same_genus': df[df['novelty_stratum'] == 'new_species_same_genus'].copy(),
        'species_overlap': df[df['novelty_stratum'] == 'species_overlap'].copy(),
    }

    point_rows = []
    point_specs = {
        'bps_only': ['bps10'],
        'similarity_only': ['logsim'],
        'bps_plus_similarity': ['bps10', 'logsim'],
        'bps_plus_bit_similarity': ['bps10', 'logbitsim'],
    }
    for sname, g in subsets.items():
        for model, predictors in point_specs.items():
            beta, ok, iterations, pll = firth_fit(design(g, predictors), g['y'].to_numpy(int), max_iter=200)
            for j, predictor in enumerate(predictors, 1):
                point_rows.append({
                    'subset': sname, 'model': model, 'predictor': predictor,
                    'n': len(g), 'n_errors': int((1-g['y']).sum()), 'n_genera': g['genus'].nunique(),
                    'coefficient': beta[j], 'odds_ratio': math.exp(beta[j]), 'converged': ok,
                    'iterations': iterations, 'penalized_log_likelihood': pll,
                })
    pd.DataFrame(point_rows).to_csv(out / 'firth_point_estimates.csv', index=False)

    # Main and sensitivity cluster-robust coefficients for prespecified key subsets.
    for filename, model, predictors, metric_name in [
        ('firth_genus_cluster_bootstrap_primary.csv', 'bps_plus_similarity', ['bps10', 'logsim'], 'coverage_adjusted'),
        ('firth_genus_cluster_bootstrap_sensitivity.csv', 'bps_plus_bit_similarity', ['bps10', 'logbitsim'], 'self_normalized_bit_score'),
    ]:
        rows = []
        for sname in ['overall', 'strict_exact_species_holdout', 'new_species_same_genus']:
            g = subsets[sname]
            beta, _, _, _ = firth_fit(design(g, predictors), g['y'].to_numpy(int), max_iter=200)
            boots = cluster_bootstrap_coefs(g, predictors, args.bootstrap)
            for j, predictor in enumerate(predictors, 1):
                q = np.quantile(np.exp(boots[:, j]), [0.025, 0.5, 0.975])
                rows.append({
                    'subset': sname, 'predictor': predictor, 'n': len(g), 'n_genera': g['genus'].nunique(),
                    'valid': len(boots), 'point_or': math.exp(beta[j]), 'ci_low': q[0],
                    'boot_median': q[1], 'ci_high': q[2], 'model': model,
                    'similarity_metric': metric_name,
                })
        pd.DataFrame(rows).to_csv(out / filename, index=False)

    # Overall sensitivity additionally controlling exact-species overlap.
    rows = []
    for simvar in ['logsim', 'logbitsim']:
        predictors = ['bps10', simvar, 'species_overlap_binary']
        beta, _, _, _ = firth_fit(design(df, predictors), df['y'].to_numpy(int), max_iter=200)
        boots = cluster_bootstrap_coefs(df, predictors, args.bootstrap)
        for j, predictor in enumerate(predictors, 1):
            q = np.quantile(np.exp(boots[:, j]), [0.025, 0.5, 0.975])
            rows.append({
                'similarity_metric': simvar, 'predictor': predictor,
                'point_or': math.exp(beta[j]), 'ci95_low': q[0], 'boot_median': q[1],
                'ci95_high': q[2], 'valid': len(boots), 'n': len(df), 'n_genera': df['genus'].nunique(),
            })
    pd.DataFrame(rows).to_csv(out / 'firth_species_overlap_adjusted_sensitivity.csv', index=False)

    # Leave-one-genus-out predictive comparisons.
    model_specs = {
        'bps_only': ['bps10'],
        'similarity_only': ['logsim'],
        'bps_plus_similarity': ['bps10', 'logsim'],
    }
    metric_rows, pred_frames, contrast_frames = [], [], []
    for sname in ['overall', 'strict_exact_species_holdout', 'new_species_same_genus']:
        g = subsets[sname].reset_index(drop=True)
        pred_map = {}
        for model, predictors in model_specs.items():
            p = logo_predictions(g, predictors)
            pred_map[model] = p
            metric_rows.append({'subset': sname, 'model': model, 'n': len(g), 'n_genera': g['genus'].nunique(), **metrics(g['y'].to_numpy(int), p)})
        tmp = g[['ictv_id', 'ictv_species', 'family', 'genus', 'novelty_stratum', 'y', 'bps', 'coverage_adjusted_similarity']].copy()
        for model, p in pred_map.items():
            tmp['pred_' + model] = p
        tmp['subset'] = sname
        pred_frames.append(tmp)
        for a, b in [('bps_plus_similarity','similarity_only'), ('bps_plus_similarity','bps_only'), ('bps_only','similarity_only')]:
            con = bootstrap_metric_contrast(g, pred_map[a], pred_map[b], args.metric_bootstrap)
            con.insert(0, 'model_b', b)
            con.insert(0, 'model_a', a)
            con.insert(0, 'subset', sname)
            contrast_frames.append(con)
    pd.DataFrame(metric_rows).to_csv(out / 'logo_metrics.csv', index=False)
    pd.concat(pred_frames, ignore_index=True).to_csv(out / 'logo_predictions.csv', index=False)
    pd.concat(contrast_frames, ignore_index=True).to_csv(out / 'logo_metric_contrasts.csv', index=False)

    metadata = {
        'analysis': 'BPS reliability versus continuous historical sequence familiarity',
        'n_modern_viruses': 92,
        'primary_similarity': 'log10(max coverage-adjusted nucleotide similarity to 437 historical Babayan viruses)',
        'sensitivity_similarity': 'log10(max self-normalized BLAST bit-score similarity)',
        'bps_scale': 'OR per +0.10 BPS',
        'similarity_scale': 'OR per 10-fold increase in similarity',
        'firth_bootstrap_replicates': args.bootstrap,
        'metric_bootstrap_replicates': args.metric_bootstrap,
        'cluster_unit': 'virus genus',
        'seed': SEED,
    }
    (out / 'stage2_metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'Stage 2 complete: {out}')


if __name__ == '__main__':
    main()
