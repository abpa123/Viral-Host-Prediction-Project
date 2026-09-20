# Frozen Analysis Plan

## Scientific question

When can sequence-based RNA-virus natural-reservoir predictions be trusted under evolutionary novelty, and how much useful prediction can be recovered by reducing taxonomic resolution rather than forcing a specific answer?

## Benchmark cohort

The primary evolutionary-generalization benchmark uses the same 370 taxonomy-eligible viruses across matched-random, unseen-genus, and unseen-family evaluation.

The full 437-virus primary-training cohort may be reported only as a secondary reference analysis.

## Representation robustness

The evolutionary-generalization result will be evaluated using:

- dinucleotide frequencies: 16 features
- nucleotide 4-mer frequencies: 256 features
- ESM-2 protein embeddings
- Babayan-style phylogenetic-neighborhood features

The purpose of these representations is robustness testing, not model selection. No additional k-mer lengths will be screened after this freeze.

## Evaluation

Primary metrics:

- accuracy
- balanced accuracy
- macro-F1

All headline metrics are calculated from pooled out-of-fold predictions rather than the unweighted mean of fold-level metrics.

Nested tuning is performed only within the corresponding outer training data.

## BPS reliability

Babayan Prediction Strength is reconstructed from the original aggregation procedure:

1. rank completed model runs by validation accuracy;
2. retain all runs at or above the 75th percentile, including ties;
3. average class probabilities across retained runs;
4. select the class with maximum mean probability;
5. define the maximum mean probability as BPS.

BPS will be evaluated both continuously and at fixed operating points.

Fixed BPS thresholds:

- 0.80
- 0.90

These thresholds will not be changed in response to temporal-validation results.

Reliability analyses include:

- prediction-correctness AUROC
- accuracy/risk versus accepted coverage
- fixed-threshold accuracy and coverage
- evolutionary-novelty strata
- cluster-aware uncertainty where appropriate

## Evolutionary novelty

Modern and temporal viruses will be categorized relative to the 2018 training set as:

1. species overlap
2. new species, same genus
3. unseen genus, same family
4. unseen family

Small strata will be treated descriptively rather than used for strong inferential claims.

## Adaptive prediction policy

The frozen adaptive policy is:

fine reservoir -> broad reservoir -> abstain

Broad reservoir groups:

- Mammal: Artiodactyl, Carnivore, Primate, Pterobat, Rodent, Vespbat
- Bird: Galloanserae, Neoaves
- Fish
- Insect
- Plant

At each fixed BPS threshold:

1. report the fine reservoir if fine BPS meets the threshold;
2. otherwise report the broad reservoir if summed broad probability meets the threshold;
3. otherwise abstain.

Comparators include:

- fine-only selective prediction
- broad-only prediction
- adaptive fine-to-broad prediction

The fraction of accepted adaptive predictions that remain fine-resolution will be reported.

## Temporal and orphan validation

Temporal-validation labels must be determined before examining model predictions.

For every candidate, record:

- virus identity
- GenBank accession where available
- modern species, genus, and family
- evidence publication date
- primary citation
- host taxon
- mapped Babayan reservoir class
- evidence tier
- species/genus/family overlap with training
- evidence available before the 2018 cutoff
- evidence appearing after the 2018 cutoff

A virus is not considered historically unresolved merely because the original Babayan dataset labeled it Orphan. Pre-2018 literature must be checked.

Primary temporal validation should prioritize strong reservoir-maintenance evidence.

Prediction outcomes must not be used to change labels, inclusion criteria, evidence tiers, thresholds, or model rules.

## Out-of-scope hosts

Viruses whose supported reservoirs fall outside the original 11 Babayan classes will be retained as an abstention / out-of-label-space stress test where appropriate, rather than forced into an incorrect in-scope class.

## Post-freeze rule

After temporal labels are frozen and predictions are revealed, no method or threshold will be changed to improve those results.

Any newly developed method must use separate developmental data and require a new untouched validation cohort.
