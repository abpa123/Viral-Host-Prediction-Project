# Taxonomy reconciliation state

## Purpose

This workflow connects the 536 viruses used by Babayan et al. (2018) to
current NCBI and ICTV taxonomy without changing the original reservoir
labels, sequences, or 4,229 model features.

This is data preparation and provenance work. It does not train, modify,
or evaluate a host-prediction model.

## Protected baseline

The original inputs remain unchanged:

- `data/original/BabayanEtAl_VirusData.csv`
- `sequences/original/BabayanEtAl_sequences.fasta`

Every original GenBank accession has a corresponding FASTA record.

## Workflow

1. `01_build_original_inventory.R` inventories the 536 original records
   and assigns their original modeling roles.
2. `02_build_original_ncbi_metadata.R` attaches current NCBI names,
   taxids, and host metadata.
3. `03_build_ictv_crosswalk.R` tests current ICTV VMR accessions and
   exact normalized names. It matches 451 records and leaves 85
   unresolved.
4. `04_audit_unresolved_ictv_matches.R` describes the unresolved cohort.
5. `05_audit_ncbi_taxonomy_aliases.R` tests all NCBI-provided aliases
   against current ICTV naming fields. None of the 16 aliases produces
   an exact match.
6. `06_reconcile_historical_ictv_matches.R` applies two additional exact
   evidence rules:
   - an NCBI RefSeq record explicitly identifies its underlying GenBank
     accession, and that accession identifies one current ICTV species;
   - an exact historical ICTV species name follows one stable ICTV taxon
     identity to one current species in the same family.
7. `07_classify_remaining_reconciliation_queue.R` turns the 80 remaining
   records into a role-prioritized evidence queue, with the 67 original
   training records first.
8. `08_audit_historical_vmr_archives.R` checks every official historical
   VMR workbook from MSL31 through MSL40 for exact accessions, names, and
   NCBI aliases, then traces historical species identities forward.

The historical stage preserves the 451-match output and creates a
separate reconciled crosswalk with 456 matches and 80 unresolved records.

## Newly reconciled records

| Original virus | Exact evidence | Current ICTV species |
| --- | --- | --- |
| University of Helsinki virus | Historical ICTV taxon identity | *Reptarenavirus californiae* |
| Tick-borne encephalitis virus | `NC_001672` derives from ICTV-listed `U27495` | *Orthoflavivirus neudoerflense* |
| Rodent hepacivirus | `NC_021153` derives from ICTV-listed `KC815310` | *Orthohepacivirus peromysci* |
| Hepatitis E virus, GT3 | Historical ICTV taxon identity | *Paslahepevirus balayani* |
| Chicken astrovirus | `NC_003790` derives from ICTV-listed `AB033998` | *Avastrovirus galli* |

## Evidence not accepted

- Feline picornavirus has an exact historical name collision leading to
  a current calicivirus species, which conflicts with the NCBI family.
- Spondweni virus has an exact historical ICTV name but no current
  descendant in the official linkage data.
- Other historical names are abolished, split, ambiguous, or have no
  exact current accession link.
- The complete VMR archive scan adds no current match. It confirms that
  Thrush coronavirus HKU12 has no unique current descendant and that the
  abbreviation `SGEV` is a cross-family collision with an entomopoxvirus.

These cases remain unresolved rather than being guessed.

## Principal raw sources

- Current ICTV Virus Metadata Resource:
  <https://ictv.global/vmr>
- Official ICTV historical taxonomy database:
  <https://github.com/ICTV-Virus-Knowledgebase/ICTVdatabase>
- NCBI nucleotide records obtained through EFetch:
  <https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi>

Raw downloads and the local ICTV database checkout live under
`data/raw/` and remain ignored by Git. The historical audit records the
exact ICTV database commit used.

## Current boundary

No modern viruses have been added, no feature has been recalculated, and
no model has been run. Automated exact accession, name, alias, historical
lineage, RefSeq derivation, and archived VMR routes are now exhausted for
the remaining 80 records. Further reconciliation requires targeted review
of family-specific ICTV proposals or an explicit decision to retain these
records as unmatched before reproducing the original model.
