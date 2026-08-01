crosswalk<-read.csv(
  paste0(
    "data/metadata/",
    "original_to_current_ictv_crosswalk_reconciled.csv"
  ),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

queue<-read.csv(
  paste0(
    "data/metadata/",
    "remaining_ictv_reconciliation_queue.csv"
  ),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

historical.audit<-read.csv(
  paste0(
    "data/metadata/",
    "historical_ictv_reconciliation_audit.csv"
  ),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

original<-read.csv(
  "data/original/BabayanEtAl_VirusData.csv",
  stringsAsFactors=FALSE,
  check.names=FALSE
)

same.character.values<-function(x, y) {
  x[is.na(x)]<-""
  y[is.na(y)]<-""
  identical(as.character(x), as.character(y))
}

queue.match<-match(
  crosswalk$original_row,
  queue$original_row
)

matched<-crosswalk$ictv_match_status=="matched"

decision<-ifelse(
  matched,
  "accepted_current_ictv_match",
  "retain_unmatched_after_exact_audit"
)

decision.basis<-crosswalk$ictv_match_method
decision.basis[!matched]<-
  queue$evidence_class[queue.match[!matched]]

review.priority<-rep(NA_character_, nrow(crosswalk))
review.priority[!matched]<-
  queue$review_priority[queue.match[!matched]]

recommended.action<-rep(NA_character_, nrow(crosswalk))
recommended.action[!matched]<-
  queue$recommended_next_action[queue.match[!matched]]

database.commits<-unique(
  historical.audit$ictv_database_commit[
    !is.na(historical.audit$ictv_database_commit) &
    historical.audit$ictv_database_commit!=""
  ]
)

vmr.releases<-unique(
  historical.audit$current_vmr_release[
    !is.na(historical.audit$current_vmr_release) &
    historical.audit$current_vmr_release!=""
  ]
)

stopifnot(
  length(database.commits)==1,
  length(vmr.releases)==1
)

manifest<-data.frame(
  mapping_policy_version="exact_auditable_v1",
  taxonomy_release_status="frozen",
  original_row=crosswalk$original_row,
  virus_name=crosswalk$virus_name,
  genbank_accession=crosswalk$genbank_accession,
  viral_group=crosswalk$viral_group,
  reservoir=crosswalk$reservoir,
  original_model_role=crosswalk$original_model_role,
  original_model_record="preserve_unchanged",
  reconciliation_decision=decision,
  reconciliation_decision_basis=decision.basis,
  ictv_match_method=crosswalk$ictv_match_method,
  current_species=crosswalk$current_species,
  current_ictv_id=crosswalk$current_ictv_id,
  current_family=crosswalk$current_family,
  unresolved_review_priority=review.priority,
  unresolved_recommended_action=recommended.action,
  current_vmr_release=vmr.releases,
  ictv_database_commit=database.commits,
  stringsAsFactors=FALSE
)

stopifnot(
  nrow(original)==536,
  nrow(crosswalk)==536,
  nrow(manifest)==536,
  anyDuplicated(manifest$original_row)==0,
  same.character.values(
    manifest$virus_name,
    original[["Virus name"]]
  ),
  same.character.values(
    manifest$genbank_accession,
    original[["Genbank accession"]]
  ),
  same.character.values(
    manifest$reservoir,
    original[["Reservoir"]]
  ),
  sum(
    manifest$reconciliation_decision==
      "accepted_current_ictv_match"
  )==456,
  sum(
    manifest$reconciliation_decision==
      "retain_unmatched_after_exact_audit"
  )==80,
  !any(
    manifest$reconciliation_decision==
      "accepted_current_ictv_match" &
    (
      is.na(manifest$current_species) |
      manifest$current_species=="" |
      is.na(manifest$current_ictv_id) |
      manifest$current_ictv_id==""
    )
  ),
  !any(
    manifest$reconciliation_decision==
      "retain_unmatched_after_exact_audit" &
    (
      is.na(manifest$unresolved_review_priority) |
      manifest$unresolved_review_priority=="" |
      is.na(manifest$unresolved_recommended_action) |
      manifest$unresolved_recommended_action==""
    )
  )
)

write.csv(
  manifest,
  paste0(
    "data/metadata/",
    "taxonomy_reconciliation_decisions.csv"
  ),
  row.names=FALSE,
  na=""
)

cat("Created taxonomy_reconciliation_decisions.csv\n\n")
cat("Reconciliation decisions:\n")
print(table(manifest$reconciliation_decision))
cat("\nAll 536 original model records remain preserved.\n")
