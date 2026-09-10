import argparse
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


SCHEMES = ['matched_random', 'genus_holdout', 'family_holdout']
SEED = 20260910


def summarize(d, mask, prediction='esm'):
    accepted = d.loc[mask]
    correct = accepted[prediction].eq(accepted.reservoir)
    rows = []
    for label, group in d.groupby('reservoir'):
        a = accepted[accepted.reservoir.eq(label)]
        rows.append((len(a) / len(group), a[prediction].eq(label).sum() / len(group)))
    return dict(n_total=len(d), n_accepted=len(accepted), n_correct=int(correct.sum()),
                coverage=len(accepted) / len(d), accuracy=correct.mean(),
                classes_accepted=accepted.reservoir.nunique(),
                families_accepted=accepted.virus_family.nunique(),
                genera_accepted=accepted.virus_genus.nunique(),
                macro_coverage=np.mean([r[0] for r in rows]),
                macro_correct_yield=np.mean([r[1] for r in rows]),
                accepted_class_balanced_accuracy=accepted.assign(ok=correct).groupby('reservoir').ok.mean().mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bootstrap', type=int, default=20000)
    args = parser.parse_args()
    root = args.repo
    out = args.output or root / 'results/reliability_audit'
    out.mkdir(parents=True, exist_ok=True)
    paths = ['data/metadata/modeling/reservoir_benchmark_folds.csv',
             'results/reservoir_baseline_nested_tuning/predictions.csv',
             'results/reservoir_esm2_baseline/predictions.csv',
             'results/reservoir_babayan_pn/predictions.csv']
    b, k, e, p = [pd.read_csv(root / path) for path in paths]
    b = b[b.taxonomy_holdout_eligible].copy().reset_index(drop=True)
    assert len(b) == 370 and b.genbank_accession.is_unique
    for fold, (_, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=20260828).split(b, b.reservoir), 1):
        b.loc[test, 'matched_random_fold'] = fold
    k.evaluation = k.evaluation.str.replace('_370', '', regex=False).str.replace('_437', '', regex=False)
    k = k.rename(columns={'fold': 'outer_fold'})
    keys = ['evaluation', 'outer_fold', 'genbank_accession']
    d = p[p.evaluation.isin(SCHEMES)].rename(columns={'predicted_reservoir': 'pn'}).copy()
    d = d.merge(e[keys + ['predicted_reservoir', 'true_reservoir']].rename(columns={'predicted_reservoir': 'esm', 'true_reservoir': 'esm_truth'}), on=keys, validate='one_to_one')
    for rep, name in [('4mer_256', 'kmer'), ('babayan_genomic_all4229', 'genomic')]:
        selected = k[k.representation.eq(rep)][keys + ['predicted_reservoir', 'reservoir']]
        d = d.merge(selected.rename(columns={'predicted_reservoir': name, 'reservoir': name + '_truth'}), on=keys, validate='one_to_one')
    d = d.merge(b, on='genbank_accession', suffixes=('', '_benchmark'), validate='many_to_one')
    for truth in ['true_reservoir', 'esm_truth', 'kmer_truth', 'genomic_truth']:
        assert d[truth].eq(d.reservoir).all()
    assert d.pn.eq(d.reservoir).eq(d.correct).all()
    audits = []
    for scheme, col, group in [('matched_random', 'matched_random_fold', None), ('genus_holdout', 'genus_fold', 'virus_genus'), ('family_holdout', 'family_fold', 'virus_family')]:
        ds = d[d.evaluation.eq(scheme)]
        assert len(ds) == 370 and ds.genbank_accession.is_unique
        assert ds.outer_fold.eq(ds[col]).all()
        for fold in range(1, 6):
            train, test = b[b[col].ne(fold)], b[b[col].eq(fold)]
            overlap = len(set(train[group]) & set(test[group])) if group else 0
            missing = set(test.reservoir) - set(train.reservoir)
            assert not overlap and not missing
            audits.append(dict(evaluation=scheme, fold=fold, n_train=len(train), n_test=len(test), group_overlap=overlap, absent_training_classes=len(missing)))
    d['unanimous'] = d.pn.eq(d.esm) & d.kmer.eq(d.esm)
    d['genomic_unanimous'] = d.pn.eq(d.esm) & d.genomic.eq(d.esm)
    d['esm_votes'] = 1 + d.pn.eq(d.esm).astype(int) + d.kmer.eq(d.esm).astype(int)
    d['esm_correct'] = d.esm.eq(d.reservoir)
    d['has_neighbor'] = d.n_neighbors.gt(0)
    mammals = ['Artiodactyl', 'Carnivore', 'Primate', 'Pterobat', 'Rodent', 'Vespbat']
    d['mammalian_reservoir'] = d.reservoir.isin(mammals)
    d.to_csv(out / 'prediction_level_audit.csv', index=False)
    pd.DataFrame(audits).to_csv(out / 'split_integrity.csv', index=False)
    summary, classes, neighbors, curves, biological = [], [], [], [], []
    for scheme in SCHEMES:
        ds = d[d.evaluation.eq(scheme)]
        for rule, mask in [('all', ds.unanimous | ~ds.unanimous), ('unanimous', ds.unanimous), ('not_unanimous', ~ds.unanimous), ('genomic_unanimous', ds.genomic_unanimous), ('esm_kmer_agree', ds.esm.eq(ds.kmer)), ('esm_pn_agree', ds.esm.eq(ds.pn))]:
            summary.append(dict(evaluation=scheme, rule=rule, **summarize(ds, mask)))
        for votes in [1, 2, 3]:
            curves.append(dict(evaluation=scheme, minimum_esm_votes=votes, **summarize(ds, ds.esm_votes.ge(votes))))
        for label, group in ds.groupby('reservoir'):
            classes.append(dict(evaluation=scheme, reservoir=label, **summarize(group, group.unanimous)))
        for mammal, group in ds.groupby('mammalian_reservoir'):
            biological.append(dict(evaluation=scheme, mammalian_reservoir=mammal, **summarize(group, group.unanimous)))
        for has, group in ds.groupby('has_neighbor'):
            for model in ['pn', 'esm', 'kmer', 'genomic']:
                neighbors.append(dict(evaluation=scheme, has_neighbor=has, model=model, **summarize(group, np.ones(len(group), dtype=bool), model)))
    summary = pd.DataFrame(summary)
    summary.to_csv(out / 'selection_summary.csv', index=False)
    pd.DataFrame(classes).to_csv(out / 'selection_by_reservoir.csv', index=False)
    pd.DataFrame(biological).to_csv(out / 'selection_by_biological_group.csv', index=False)
    pd.DataFrame(neighbors).to_csv(out / 'neighbor_strata.csv', index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(out / 'accuracy_coverage.csv', index=False)
    interval_rows, contrasts, loo = [], [], []
    common_flags = d.pivot(index='genbank_accession', columns='evaluation', values='unanimous')
    common_ids = set(common_flags.index[common_flags.matched_random & common_flags.genus_holdout])
    for cluster in ['virus_family', 'virus_genus']:
        names = sorted(b[cluster].unique())
        rng = np.random.default_rng(SEED)
        weights = rng.multinomial(len(names), np.ones(len(names)) / len(names), size=args.bootstrap)
        draws = {}
        for rule in ['unanimous', 'genomic_unanimous']:
            for scheme in SCHEMES:
                ds = d[d.evaluation.eq(scheme)].copy()
                ds['accepted'] = ds[rule].astype(int)
                ds['success'] = (ds[rule] & ds.esm_correct).astype(int)
                grouped = ds.groupby(cluster)[['accepted', 'success']].sum().reindex(names, fill_value=0)
                denom = weights @ grouped.accepted.to_numpy()
                numer = weights @ grouped.success.to_numpy()
                accuracy = np.divide(numer, denom, out=np.full(len(denom), np.nan), where=denom > 0)
                total = weights @ ds.groupby(cluster).size().reindex(names, fill_value=0).to_numpy()
                coverage = denom / total
                draws[rule, scheme] = accuracy
                for metric, values in [('accuracy', accuracy), ('coverage', coverage)]:
                    finite = values[np.isfinite(values)]
                    sufficient = ds.loc[ds[rule], cluster].nunique() >= 5
                    interval_rows.append(dict(cluster=cluster, rule=rule, evaluation=scheme, metric=metric, low=np.quantile(finite, .025) if sufficient else np.nan, high=np.quantile(finite, .975) if sufficient else np.nan, valid_draws=len(finite), requested_draws=args.bootstrap, interval_reportable=sufficient))
            for scheme in SCHEMES[1:]:
                delta = draws[rule, 'matched_random'] - draws[rule, scheme]
                finite = delta[np.isfinite(delta)]
                sufficient = d.loc[d.evaluation.eq(scheme) & d[rule], cluster].nunique() >= 5
                contrasts.append(dict(cluster=cluster, rule=rule, contrast='matched_random_minus_' + scheme, low=np.quantile(finite, .025) if sufficient else np.nan, high=np.quantile(finite, .975) if sufficient else np.nan, valid_draws=len(finite), interval_reportable=sufficient))
        for name in names:
            vals = {}
            for scheme in SCHEMES[:2]:
                ds = d[d.evaluation.eq(scheme) & d[cluster].ne(name)]
                vals[scheme] = ds.loc[ds.unanimous, 'esm_correct'].mean()
            loo.append(dict(cluster=cluster, omitted=name, accuracy_loss=vals['matched_random'] - vals['genus_holdout']))
        for subset in ['mammalian_reservoir', 'common_unanimous']:
            estimates = []
            for scheme in SCHEMES[:2]:
                ds = d[d.evaluation.eq(scheme)].copy()
                eligible = ds.mammalian_reservoir if subset == 'mammalian_reservoir' else ds.genbank_accession.isin(common_ids)
                ds['accepted'] = (eligible & ds.unanimous).astype(int)
                ds['success'] = (eligible & ds.unanimous & ds.esm_correct).astype(int)
                agg = ds.groupby(cluster)[['accepted', 'success']].sum().reindex(names, fill_value=0)
                den = weights @ agg.accepted.to_numpy()
                num = weights @ agg.success.to_numpy()
                estimates.append(np.divide(num, den, out=np.full(len(den), np.nan), where=den > 0))
            delta = estimates[0] - estimates[1]
            finite = delta[np.isfinite(delta)]
            contrasts.append(dict(cluster=cluster, rule=subset, contrast='matched_random_minus_genus_holdout', low=np.quantile(finite, .025), high=np.quantile(finite, .975), valid_draws=len(finite), interval_reportable=True))
    pd.DataFrame(interval_rows).to_csv(out / 'cluster_bootstrap_intervals.csv', index=False)
    pd.DataFrame(contrasts).to_csv(out / 'cluster_bootstrap_contrasts.csv', index=False)
    pd.DataFrame(loo).to_csv(out / 'leave_one_cluster_out.csv', index=False)
    common = d.pivot(index='genbank_accession', columns='evaluation', values='unanimous')
    ids = common.index[common.matched_random & common.genus_holdout]
    d[d.genbank_accession.isin(ids)].to_csv(out / 'common_unanimous_viruses.csv', index=False)
    spec = importlib.util.spec_from_file_location('pn_audit', root / 'src/29_evaluate_babayan_phylogenetic_neighborhood.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original = module.add_matched_random_folds(pd.read_csv(root / paths[0]))
    blast_path = root / 'data/processed/modeling/babayan_pairwise_blast.tsv.gz'
    lookup = module.build_hit_lookup(pd.read_csv(blast_path, sep='\t'))
    checks = []
    for scheme, col in zip(SCHEMES, ['matched_random_fold', 'genus_fold', 'family_fold']):
        for fold in range(1, 6):
            test = np.flatnonzero(original[col].eq(fold))
            train = np.flatnonzero(original[col].notna() & original[col].ne(fold))
            x, meta = module.build_pn_features(test, train, original, lookup, sorted(original.reservoir.unique()), False)
            saved = d[d.evaluation.eq(scheme) & d.outer_fold.eq(fold)].set_index('genbank_accession').loc[original.iloc[test].genbank_accession]
            assert np.array_equal(meta.n_neighbors.to_numpy(), saved.n_neighbors.to_numpy())
            assert np.allclose(meta.max_percent_identity, saved.max_percent_identity, equal_nan=True)
            assert np.allclose(x[meta.n_neighbors.eq(0)], 1 / 11)
            checks.append(dict(evaluation=scheme, fold=fold, n_test=len(test), neighbor_metadata_matches=True, no_hit_features_uniform=True))
    pd.DataFrame(checks).to_csv(out / 'pn_reconstruction_checks.csv', index=False)
    paths += ['src/24_tune_reservoir_baselines.py', 'src/27_evaluate_esm2_reservoir_baseline.py', 'src/29_evaluate_babayan_phylogenetic_neighborhood.py', 'data/processed/modeling/babayan_pairwise_blast.tsv.gz']
    import sklearn
    provenance = dict(seed=SEED, bootstrap_replicates=args.bootstrap,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        design='Post hoc diagnostic of fixed out-of-fold predictions; no model fitting or threshold optimization.',
        inputs={path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in paths},
        historical_cohort_sha256=hashlib.sha256((root / 'data/metadata/validation/historical_reservoir_validation_cohort.csv').read_bytes()).hexdigest(),
        common_unanimous_n=len(ids),
        sparse_interval_policy='Intervals suppressed when accepted cases span fewer than five resampling clusters; diagnostic guard only, not a reliability guarantee.',
        bootstrap_scope='Paired resampling of taxonomic clusters with fixed fitted predictions; conditional on existing folds and training fits, not training uncertainty.',
        selection='Unanimity of ESM-2, 4-mer, PN; genomic sensitivity substitutes all4229 for 4-mer. ESM agreement curves retain all score ties.')
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(summary[summary.rule.eq('unanimous')][['evaluation','n_accepted','n_correct','accuracy','coverage','classes_accepted','families_accepted']].to_string(index=False))
    print(pd.DataFrame(contrasts).to_string(index=False))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Tables complete; install matplotlib to also generate the figure.')
        return
    plt.rcParams.update({'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout='constrained')
    colors = ['#236B8E', '#C16B21', '#98394C']
    labels = ['Matched random', 'Unseen genus', 'Unseen family']
    ci = pd.DataFrame(interval_rows)
    for i, (scheme, label, color) in enumerate(zip(SCHEMES, labels, colors)):
        row = summary[(summary.evaluation.eq(scheme)) & summary.rule.eq('unanimous')].iloc[0]
        axes[0].bar(i, row.accuracy * 100, color=color, width=.6)
        label_height = max(row.accuracy * 100 + 3, 7)
        if row.n_accepted >= 10:
            interval = ci[(ci.cluster.eq('virus_family')) & ci.rule.eq('unanimous') & ci.evaluation.eq(scheme) & ci.metric.eq('accuracy')].iloc[0]
            axes[0].plot([i, i], [interval.low * 100, interval.high * 100], color='black')
            label_height = interval.high * 100 + 2
        axes[0].text(i, label_height, f'{int(row.n_correct)}/{int(row.n_accepted)}', ha='center', fontsize=10)
        c = curves[curves.evaluation.eq(scheme)]
        axes[1].plot(c.coverage * 100, c.accuracy * 100, 'o-', color=color, label=label)
        ds = d[d.evaluation.eq(scheme)]
        axes[2].bar(i, (~ds.has_neighbor).mean() * 100, color=color, width=.6)
        axes[2].text(i, (~ds.has_neighbor).mean() * 100 + 3, f'{int((~ds.has_neighbor).sum())}/370', ha='center')
    axes[0].set(title='A  Accuracy when all three agree', ylabel='Correct accepted predictions (%)', ylim=(0, 105), xticks=range(3), xticklabels=['Random', 'Genus', 'Family'])
    axes[0].text(2, 22, 'Only 2 accepted;\nreliability unestimable', ha='center', fontsize=8)
    axes[1].set(title='B  Agreement-based abstention', xlabel='Coverage (%)', ylabel='ESM-2 accuracy among accepted (%)', xlim=(0, 103), ylim=(0, 100))
    axes[1].legend(frameon=False, fontsize=8, loc='lower right')
    axes[2].set(title='C  Loss of PN sequence support', ylabel='Viruses without qualifying neighbor (%)', ylim=(0, 105), xticks=range(3), xticklabels=['Random', 'Genus', 'Family'])
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(out / 'reliability_figure.png', dpi=200)
    fig.savefig(out / 'reliability_figure.svg')
    svg = out / 'reliability_figure.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


if __name__ == '__main__':
    main()
