# Final reservoir-predictability analyses

This document records the frozen analysis path for the paper. It is intended for the repository. Internal planning notes such as `INTERNAL_PROGRESS.md` are intentionally excluded and must not be committed.

## Frozen scientific question

The final analysis separates two properties of a test virus:

1. **sequence familiarity** to the historical training set; and
2. **local reservoir conservation**, defined primarily as the similarity-weighted fraction of the five closest training viruses carrying the test virus's true reservoir.

The second quantity is an explanatory evaluation variable because it uses the known true reservoir. A separate directional-error analysis uses the **locally dominant reservoir**, which is computable from query sequence plus labeled training data without knowing the query's true reservoir, and tests whether model errors are biased toward that local reservoir.

## Primary definitions

- Historical benchmark: 370 taxonomy-holdout-eligible viruses for matched-random, unseen-genus, and unseen-family comparisons.
- Continuous familiarity: maximum fold-valid BLAST coverage-adjusted similarity, `(percent identity / 100) * min(1, alignment length / query length)`.
- Primary local reservoir support: similarity-weighted support among the top 5 fold-valid historical sequence neighbors.
- Neighborhood sensitivities: weighted and unweighted top 3, 5, and 10 neighbors.
- High-familiarity challenge set: coverage-adjusted similarity >= 0.5; low support <= 0.4; high support > 0.8.
- Cluster uncertainty: historical analyses resample viral families; modern analyses resample genera.
- Random seed: 20260921 unless an older frozen benchmark script specifies its original seed.

## Reproduction order

The existing benchmark-building, 4-mer, protein-inventory, BLAST, and phylogenetic-neighborhood scripts remain the frozen upstream pipeline.

Run ESM-2 with the now-parameterized scripts:

```bash
python src/26_generate_esm2_protein_embeddings.py --model 35m
python src/27_evaluate_esm2_reservoir_baseline.py --model 35m

python src/26_generate_esm2_protein_embeddings.py --model 650m
python src/27_evaluate_esm2_reservoir_baseline.py --model 650m
```

The default remains `35m`, preserving the historical baseline behavior. The 650M run is a prespecified sensitivity analysis, not a replacement primary model.

Build the modern external analyses:

```bash
python src/41_evaluate_modern_4mer_external.py
python src/42_evaluate_modern_esm_external.py --model 35m
python src/43_build_modern_sequence_novelty.py
```

Optional model-scaling external sensitivity:

```bash
python src/42_evaluate_modern_esm_external.py --model 650m
```

Analyze BPS after continuous novelty adjustment:

```bash
python src/45_analyze_modern_bps_novelty.py
```

Run the final two-axis and directional-error analysis after the historical benchmark predictions, pairwise BLAST output, modern external predictions, and modern novelty files exist:

```bash
python src/44_analyze_evolutionary_predictability.py
```

The full default bootstrap/permutation run is intentionally slower. For a smoke test, pass smaller replicate counts explicitly.

## Frozen result summaries

Compact paper-facing tables are stored in `results/final_evolutionary_predictability/`. The most important results are:

- continuous similarity predicts correctness beyond coarse taxonomic split labels;
- a taxonomy-only predictor nearly approaches matched-random sequence-model performance but collapses more strongly under unseen taxa;
- local reservoir support predicts correctness after continuous sequence familiarity and evaluation regime are accounted for;
- high sequence familiarity is not sufficient: familiar viruses with low reservoir support are much harder than familiar viruses with high support;
- the support relationship survives ESM-2 scaling from 35M to 650M and reproduces in the later-characterized modern cohort;
- when the locally dominant reservoir is wrong, 4-mer and ESM-2 errors are systematically biased toward that specific reservoir, supporting a directional phylogenetic-reservoir shortcut interpretation;
- the directional effect weakens at unseen-family novelty as coherent informative local neighborhoods disappear.

Do not use causal language such as "the model memorizes phylogeny" or treat true-reservoir support as a prospective confidence score.

## Repository hygiene

Do not commit:

- `INTERNAL_PROGRESS.md` or other internal planning notes;
- temporary duplicated 650M sensitivity scripts;
- downloaded Hugging Face model caches;
- local ZIP archives;
- heavyweight transient modern ESM embedding matrices unless deliberately released through an appropriate large-file/release mechanism.

The compact frozen result CSVs and the parameterized source scripts are the intended reproducibility artifacts.
