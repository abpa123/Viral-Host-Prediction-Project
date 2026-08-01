unresolved<-read.csv(
  paste0(
    "data/metadata/",
    "unresolved_original_to_ictv_reconciled.csv"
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

alias.audit<-read.csv(
  paste0(
    "data/metadata/",
    "unresolved_ncbi_taxonomy_alias_audit.csv"
  ),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

archive.audit<-read.csv(
  paste0(
    "data/metadata/",
    "historical_vmr_archive_audit.csv"
  ),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

join_values<-function(x) {
  x<-unique(x[!is.na(x) & x!=""])

  if (length(x)==0) {
    return(NA_character_)
  }

  paste(x, collapse="; ")
}

historical.audit<-historical.audit[
  historical.audit$reconciliation_status!="accepted",
]

historical.match<-match(
  unresolved$genbank_accession,
  historical.audit$genbank_accession
)

stopifnot(!any(is.na(historical.match)))

aliases.by.taxid<-split(
  alias.audit$ncbi_alias,
  alias.audit$ncbi_species_taxid
)

alias.types.by.taxid<-split(
  alias.audit$ncbi_alias_type,
  alias.audit$ncbi_species_taxid
)

role.priority<-c(
  primary_training=1L,
  rare_host_prediction=2L,
  orphan_prediction=3L,
  missing_label=4L
)

queue.rows<-vector("list", nrow(unresolved))

for (i in seq_len(nrow(unresolved))) {
  historical.row<-historical.audit[
    historical.match[i],
  ]

  taxid<-unresolved$ncbi_species_taxid[i]
  aliases<-aliases.by.taxid[[taxid]]
  alias.types<-alias.types.by.taxid[[taxid]]
  has.aliases<-length(aliases)>0

  has.derived.accession<-
    !is.na(historical.row$refseq_derived_accession) &
    historical.row$refseq_derived_accession!=""

  archive.rows<-archive.audit[
    archive.audit$genbank_accession==
      unresolved$genbank_accession[i],
  ]

  archive.statuses<-unique(
    archive.rows$archive_match_status
  )

  has.archive.family.conflict<-
    "family_conflict" %in% archive.statuses

  has.archive.no.current<-
    "no_current_descendant" %in% archive.statuses

  historical.status<-
    historical.row$historical_match_status

  evidence.class<-if (
    historical.status=="no_current_descendant"
  ) {
    "historical_taxon_no_current_descendant"
  } else if (historical.status=="family_conflict") {
    "historical_name_family_conflict"
  } else if (has.archive.family.conflict) {
    "historical_vmr_family_conflict"
  } else if (has.archive.no.current) {
    "historical_vmr_no_current_descendant"
  } else if (has.derived.accession) {
    "refseq_derivation_no_current_ictv_accession"
  } else if (has.aliases) {
    "ncbi_alias_exact_match_exhausted"
  } else if (unresolved$ncbi_taxonomy_rank[i]=="SPECIES") {
    "ncbi_species_absent_from_ictv_history"
  } else {
    "ncbi_unranked_record_absent_from_ictv_history"
  }

  evidence.order<-match(
    evidence.class,
    c(
      "historical_taxon_no_current_descendant",
      "historical_name_family_conflict",
      "historical_vmr_family_conflict",
      "historical_vmr_no_current_descendant",
      "refseq_derivation_no_current_ictv_accession",
      "ncbi_alias_exact_match_exhausted",
      "ncbi_species_absent_from_ictv_history",
      "ncbi_unranked_record_absent_from_ictv_history"
    )
  )

  next.action<-switch(
    evidence.class,
    historical_taxon_no_current_descendant=
      paste(
        "Review the official abolition record; retain as unmatched",
        "unless it documents a unique reassignment."
      ),
    historical_name_family_conflict=
      paste(
        "Treat as a historical homonym; require accession-level",
        "evidence before any mapping."
      ),
    historical_vmr_family_conflict=
      paste(
        "Treat the archive hit as a cross-family name collision;",
        "do not map it to the historical taxon."
      ),
    historical_vmr_no_current_descendant=
      paste(
        "Record the exact historical VMR assignment and review its",
        "removal; retain as unmatched without a unique descendant."
      ),
    refseq_derivation_no_current_ictv_accession=
      paste(
        "Search official ICTV VMR archives and proposals for the",
        "derived GenBank accession; otherwise retain as unmatched."
      ),
    ncbi_alias_exact_match_exhausted=
      paste(
        "Search family-specific ICTV proposals by taxid and",
        "accession; do not use fuzzy alias matching."
      ),
    ncbi_species_absent_from_ictv_history=
      paste(
        "Verify whether the NCBI species was ever formally accepted",
        "by ICTV; retain as unmatched if it was not."
      ),
    ncbi_unranked_record_absent_from_ictv_history=
      paste(
        "Treat as an isolate or tentative virus; require an exact",
        "accession or documented species assignment."
      )
  )

  flags<-character()

  if (unresolved$ncbi_taxonomy_rank[i]=="SPECIES") {
    flags<-c(flags, "ncbi_species_rank")
  } else {
    flags<-c(flags, "ncbi_unranked")
  }

  if (has.derived.accession) {
    flags<-c(flags, "has_refseq_derived_accession")
  }

  if (has.aliases) {
    flags<-c(flags, "has_ncbi_aliases")
  }

  if (historical.status!="no_exact_historical_species_name") {
    flags<-c(flags, historical.status)
  }

  if (nrow(archive.rows)>0) {
    flags<-c(flags, "has_exact_historical_vmr_evidence")
  }

  queue.rows[[i]]<-data.frame(
    original_row=historical.row$original_row,
    virus_name=unresolved$virus_name[i],
    genbank_accession=unresolved$genbank_accession[i],
    original_model_role=
      unresolved$original_model_role[i],
    review_tier=unname(
      role.priority[unresolved$original_model_role[i]]
    ),
    evidence_order=evidence.order,
    evidence_class=evidence.class,
    evidence_flags=join_values(flags),
    recommended_next_action=next.action,
    viral_group=unresolved$viral_group[i],
    reservoir=unresolved$reservoir[i],
    ncbi_taxid=unresolved$ncbi_taxid[i],
    ncbi_taxonomy_rank=
      unresolved$ncbi_taxonomy_rank[i],
    ncbi_species_taxid=taxid,
    ncbi_species_name=
      unresolved$ncbi_species_name[i],
    ncbi_family_name=
      unresolved$ncbi_family_name[i],
    ncbi_genus_name=
      unresolved$ncbi_genus_name[i],
    refseq_derived_accession=
      historical.row$refseq_derived_accession,
    refseq_match_status=
      historical.row$refseq_match_status,
    ncbi_alias_count=length(aliases),
    ncbi_alias_types=join_values(alias.types),
    ncbi_aliases=join_values(aliases),
    historical_match_status=historical.status,
    historical_exact_species_names=
      historical.row$historical_exact_species_names,
    historical_ictv_ids=
      historical.row$historical_ictv_ids,
    historical_current_candidate_species=
      historical.row$historical_current_candidate_species,
    historical_current_candidate_ictv_ids=
      historical.row$historical_current_candidate_ictv_ids,
    historical_current_candidate_families=
      historical.row$historical_current_candidate_families,
    historical_vmr_evidence_count=nrow(archive.rows),
    historical_vmr_species=
      join_values(archive.rows$historical_species),
    historical_vmr_match_status=
      join_values(archive.statuses),
    stringsAsFactors=FALSE
  )
}

queue<-do.call(rbind, queue.rows)

queue<-queue[
  order(
    queue$review_tier,
    queue$evidence_order,
    queue$ncbi_family_name,
    queue$virus_name
  ),
]

queue$review_priority<-seq_len(nrow(queue))

queue<-queue[, c(
  "review_priority",
  setdiff(names(queue), "review_priority")
)]

stopifnot(
  nrow(queue)==80,
  !any(is.na(queue$review_tier)),
  !any(is.na(queue$evidence_class)),
  !any(is.na(queue$recommended_next_action)),
  anyDuplicated(queue$review_priority)==0,
  sum(queue$original_model_role=="primary_training")==67,
  sum(queue$ncbi_taxonomy_rank=="SPECIES")==73,
  sum(queue$ncbi_taxonomy_rank=="NO_RANK")==7
)

write.csv(
  queue,
  paste0(
    "data/metadata/",
    "remaining_ictv_reconciliation_queue.csv"
  ),
  row.names=FALSE,
  na=""
)

cat("Created remaining_ictv_reconciliation_queue.csv\n\n")
cat("Review tiers:\n")
print(table(queue$review_tier))
cat("\nEvidence classes:\n")
print(sort(table(queue$evidence_class), decreasing=TRUE))
