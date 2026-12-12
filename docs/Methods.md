# Methods

This project updates and evaluates the viral reservoir prediction approach from Babayan et al. (2018).

## Original Data

The original dataset contains 536 viruses and 4,229 genomic features. The authors' original data and source code are preserved unchanged.

For reservoir prediction, 437 viruses meet the authors' original training criteria.

## Modern Dataset

Current virus taxonomy was obtained from ICTV MSL41.

We selected:
- ICTV exemplar viruses associated with vertebrates
- complete or coding-complete genomes
- ssRNA genome types compatible with the original model

This produced 1,148 eligible species.

After sequence and CDS quality control, 1,011 species remained in the final modern dataset.

## Genomic Features

GenBank CDS annotations are used to calculate the same 4,229 genomic features used in the original study:

- dinucleotide biases
- codon-pair scores
- amino-acid biases
- codon biases

For segmented viruses, CDSs from all listed genome segments are combined before calculating one species-level feature vector.

The reconstructed features were also compared against the original Babayan feature values to check compatibility.

## Feature Selection

The authors' original reservoir feature-selection procedure is used.

It repeatedly trains models on different subsets of the original training data and averages feature importance across 50 runs.

The 50 highest-ranked genomic features are then used for reservoir prediction.

## Reservoir Prediction

The original Babayan H2O GBM approach is trained using the original labeled viruses.

Repeated model runs are used to:
- measure held-out accuracy on the original dataset
- predict reservoirs for the 1,011 modern species
- measure prediction agreement across runs

## External Validation

Validation labels came from a later curated reservoir database. Inclusion required a citation other than Babayan et al. (2018) and a unique mapped class. Primary-source verification of natural reservoir maintenance is incomplete.

Viruses overlapping the original training species are excluded from the main external test.

Genus and family holdouts measure performance at greater taxonomic distance. The family holdout contains four records from two families, all labeled Mammal at broad resolution. It therefore cannot test discrimination between broad host classes.
