# Agreement is not a transferable reliability guarantee for RNA-virus reservoir prediction

Research milestone, 10 September 2026. This is a post hoc analysis of fixed, previously evaluated out-of-fold predictions, not a newly held-out confirmatory experiment. No model, hyperparameter, split, or prediction was changed. No threshold was optimized against the genus/family outcomes.

## Result and scientific contribution

Unanimity among the existing 4-mer, ESM-2, and phylogenetic-neighborhood (PN) classifiers identifies a reasonably accurate subset in matched-random evaluation, but neither that accuracy nor its coverage transfers to evolutionary holdouts.

| Evaluation, same 370 viruses | Correct / unanimously accepted | Accuracy | Coverage |
|---|---:|---:|---:|
| Matched random | 170/200 | 85.0% | 54.1% |
| Unseen genus | 21/44 | 47.7% | 11.9% |
| Unseen family | 0/2 | Too sparse to estimate reliability | 0.5% |

The random-to-genus loss in selective accuracy is **37.3 percentage points**, with a paired family-cluster bootstrap 95% interval of **18.1–62.5 points**. The genus-cluster sensitivity interval is 15.1–57.1 points. These are conditional uncertainty estimates for the saved predictions, not intervals incorporating model refitting or alternative split realizations.

This supports a useful paper-level component: **cross-representation agreement is informative within evaluation regimes, but its absolute reliability and useful coverage depend strongly on evolutionary context.** It does not establish a calibrated confidence method, improved classifier, or completed publishable paper. It motivates explicitly validating abstention under evolutionary shift instead of transferring a random-split confidence rule into surveillance.

The distinction matters biologically because the original task concerns reservoirs rather than merely detecting a virus in an animal. The original method combines genomic and phylogenetic information; our three classifiers are representation baselines, not the original full combined GBM. See [Babayan et al., 2018](https://eprints.gla.ac.uk/168726/1/168726.pdf). Risk–coverage evaluation is an established selective-classification framework, rather than a novelty claim here; see [Geifman and El-Yaniv, 2017](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).

## What abstention achieves

Using ESM-2 as the fixed predictor, we retain viruses supported by at least one, two, or three of the three models, counting ESM-2 itself. Every tied score is retained together. These are three attainable operating points, not a continuously tunable confidence score. Lines in the figure join these points for readability.

| Evaluation | All predictions | At least two supporting models | All three supporting models |
|---|---|---|---|
| Matched random | 232/370, 62.7% | 217/307, 70.7% | 170/200, 85.0% |
| Unseen genus | 87/370, 23.5% | 40/158, 25.3% | 21/44, 47.7% |
| Unseen family | 64/370, 17.3% | 15/62, 24.2% | 0/2, uninformative |

Agreement thus still enriches correct genus-holdout predictions, while leaving most accepted predictions incorrect. It supplies no demonstrated high-reliability operating point for unseen families. This is cross-model agreement, **not** repeated-run agreement or predicted probability. It neither reproduces nor disproves the separate 11/12 modern-holdout result at 80% run agreement.

## Biological heterogeneity

The original 11-class benchmark includes plant, insect, fish, bird, and mammalian reservoirs. Among unseen-genus unanimous predictions, 18/22 nonmammalian cases are correct, versus **3/22 mammalian cases (13.6%)**. Mammalian cases have 112/136 correct under matched-random unanimity (82.4%). Their accuracy loss is 68.7 percentage points; the family-cluster interval is 28.3–86.1 points.

This biological partition was inspected after the main result and is exploratory. It is based on the true reservoir label, which would be unknown during deployment, so it is not an operational selection rule. The nonmammalian result is not evidence for reliable novel mammal-reservoir prediction. Within unseen-genus unanimity, all seven artiodactyl and all four rodent cases are wrong; these small class counts are descriptive, not separate confirmatory tests.

Unanimity retains 10 of 11 reservoir classes in matched-random testing, 9 in genus holdout, and only 1 in family holdout. Supplementary tables report class-specific denominators, macro coverage, and macro correct yield. The latter counts correct accepted predictions over all original examples within each class, then averages over all 11 classes: 0.449, 0.082, and 0.000 respectively. Accuracy over only accepted classes must not be presented as balanced performance across the full task.

## A verified PN failure mode

Viruses without a qualifying training neighbor increase from **10/370 (2.7%)**, to **131/370 (35.4%)**, to **338/370 (91.4%)** across random, genus, and family evaluation. All 338 no-neighbor family-holdout cases receive the PN prediction “Insect”; only 10 are correct.

Reconstructing PN features from the original pairwise BLAST table with the exact fold-specific training references reproduces saved neighbor counts and maximum identities in every one of the 15 outer folds. Zero-neighbor cases receive the same uniform 11-component feature vector. Their identical prediction is consequently a model response to absent PN information, not differentiated evidence of insect reservoirs. This supports reporting “PN evidence unavailable” when no qualifying neighbor exists; it does not by itself validate abstention by the full combined model.

The hit definition remains the existing BLASTN setup and E-value <0.001, with up to five training neighbors. No hit means no qualifying hit under this search, not biological absence of homology. The cached search used a maximum of 500 targets for 437 viruses, so the simple target-count ceiling is not truncating the entire reference set. Alignment length, coverage, search sensitivity, and a broader reference database remain relevant limitations. PN reconstruction verifies the saved metadata, not every aspect of the original published method.

## Robustness and limits

- **Representation sensitivity:** substituting the all-4,229-feature genomic model for 4-mer yields 148/175 correct (84.6%) under random testing and 17/39 (43.6%) under genus holdout. The loss is 41.0 points; the family-cluster interval is 9.9–75.8 points. The historically selected 50-feature representation is excluded from this sensitivity because global historical feature selection could compromise leakage safety.
- **Taxonomic influence:** omitting each family in turn leaves the main random-to-genus loss between 29.2 and 49.9 points. Omitting each genus leaves it between 32.5 and 40.9 points. No single omitted family reverses the direction.
- **Selection composition:** the 23 viruses unanimously selected in both random and genus settings have 21/23 and 17/23 correct, respectively. The paired family-cluster interval for this 17.4-point loss is 0–62.5 points. Thus the strong primary contrast concerns performance of a selection policy with different accepted sets. It does not isolate a within-virus causal effect, and the common-set sensitivity does not exclude zero.
- **Dependence:** there are 22 families and 96 genera in the cohort. The 44 accepted genus-holdout viruses occupy only 8 families. Family bootstrap intervals are broad and conditional on the existing fitted models; overlapping training sets and alternative splits add uncertainty not represented here.
- **Sparse family results:** two accepted cases share one family. Bootstrap accuracy can degenerate for such a sample, so intervals are suppressed when fewer than five accepted clusters are present. The cutoff is a reporting guard, not a claim that five clusters suffice for reliable inference.
- **No absent-label explanation:** every outer test reservoir class is present in its corresponding training fold, and genus/family groups are disjoint in the relevant splits. This rules out complete class absence as the explanation, but not class imbalance or biological confounding.
- **Previously inspected tests:** all analyses here are exploratory diagnostics on existing outcomes. Future reliability estimators, calibration, or revised classifiers require training-only development and a genuinely untouched evaluation. We did not open the locked open-set study outcomes or alter its manifest.

## Methods and reproducibility

Join the saved PN, ESM-2, and genomic-baseline predictions by accession, evaluation scheme, and outer fold; assert one-to-one matching and matching truth labels. Restrict to the same 370 taxonomy-eligible viruses. Reconstruct the matched-random split using StratifiedKFold with five folds, shuffle=True, seed 20260828; verify every saved outer-fold assignment. Audit genus/family disjointness and reservoir-class presence.

Use 20,000 paired cluster bootstrap draws, seed 20260910. Sample the same 22 family identities with replacement for both evaluation schemes, retaining every member and allowing multiplicity. Recompute each accepted-set accuracy as total accepted correct divided by total accepted, then subtract genus from matched random. Use percentile 2.5% and 97.5% endpoints. Repeat with the 96 genera as sensitivity. Discard undefined ratio draws and report their counts. No rebalancing or model fitting occurs. Leave-one-cluster-out analysis recomputes the same contrast after omitting each cluster.

Run from the repository root:

```sh
.venv/bin/python src/reliability_audit.py
```

The analysis uses NumPy, pandas, and scikit-learn. Matplotlib additionally produces PNG and editable SVG figures. Exact analysis runtime versions and SHA-256 hashes of input tables, relevant source scripts, and cached BLAST data are saved in `results/reliability_audit/provenance.json`. Existing local benchmark inputs are required; the repository ignores some upstream result/data files. The committed prediction-level audit preserves the observations used for the statistical result, but source hashes are not a substitute for depositing the full upstream reproducibility bundle before publication.

Outputs map directly to a paper:

- Main figure: `reliability_figure.png` and `.svg`; panel A shows unanimity accuracy with family-cluster intervals, B shows agreement/coverage operating points, C shows absence of qualifying PN neighbors.
- Main result tables: `selection_summary.csv`, `accuracy_coverage.csv`, `cluster_bootstrap_intervals.csv`, and `cluster_bootstrap_contrasts.csv`.
- Supplementary sensitivity and biological tables: `selection_by_reservoir.csv`, `selection_by_biological_group.csv`, `neighbor_strata.csv`, `leave_one_cluster_out.csv`, and `common_unanimous_viruses.csv`.
- Reproducibility: `prediction_level_audit.csv`, `split_integrity.csv`, `pn_reconstruction_checks.csv`, `provenance.json`, and the single `src/reliability_audit.py` script.

## Next research decision

This sprint establishes a defensible reliability failure result; it does not yet justify a new predictor. The next meaningful experiment is a leakage-safe full genomic+PN Babayan baseline, with feature selection and PN construction inside the training partitions and calibration developed using training-only predictions. Preserve the current results as descriptive evidence rather than a target for tuning. Evaluate both accuracy and useful class coverage on an untouched external cohort.

Historical validation remains separate and incomplete. The 67-virus cohort was not reviewed, relabeled, or altered in this sprint; its SHA-256 still equals `5cd39d73c31a3418bdd7cef7f93821c0bb12c222e5beb8b005f201f662c71753`. No claim about how many cases became resolved after 2018 is supported by this analysis. A blinded pre/post-2-Nov-2018 evidence audit, excluding detection-only evidence from reservoir resolution, remains necessary before using it as prospective validation.
