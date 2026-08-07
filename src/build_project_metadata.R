taxonomy_files<-c(
  "original_to_current_ictv_crosswalk.csv",
  "unresolved_original_to_ictv.csv",
  "unresolved_ncbi_taxonomy_alias_audit.csv",
  "historical_ictv_reconciliation_audit.csv",
  "historical_vmr_archive_audit.csv",
  "original_to_current_ictv_crosswalk_reconciled.csv",
  "unresolved_original_to_ictv_reconciled.csv",
  "remaining_ictv_reconciliation_queue.csv",
  "taxonomy_reconciliation_decisions.csv"
)

metadata_path<-function(name) file.path(
  "data/metadata",
  ifelse(name %in% taxonomy_files, "taxonomy", "original"),
  name
)

read_csv<-function(name, ...) read.csv(
  metadata_path(name),
  stringsAsFactors=FALSE,
  check.names=FALSE,
  ...
)

write_csv<-function(data, name) write.csv(
  data,
  metadata_path(name),
  row.names=FALSE,
  na=""
)

same_values<-function(x, y) {
  x[is.na(x)]<-""
  y[is.na(y)]<-""
  identical(as.character(x), as.character(y))
}

build_inventory<-function() {
  data<-read.csv(
    "data/original/BabayanEtAl_VirusData.csv",
    check.names=FALSE,
    stringsAsFactors=FALSE
  )
  fasta.lines<-readLines("sequences/original/BabayanEtAl_sequences.fasta")
  fasta.headers<-sub("^>", "", fasta.lines[grepl("^>", fasta.lines)])
  reservoir<-trimws(data[["Reservoir"]])
  known<-!is.na(reservoir) & reservoir!="" & reservoir!="Orphan"
  primary<-names(table(reservoir[known]))[
    table(reservoir[known])>=15
  ]
  role<-ifelse(reservoir %in% primary, "primary_training", "rare_host_prediction")
  role[reservoir=="Orphan" & !is.na(reservoir)]<-"orphan_prediction"
  role[is.na(reservoir) | reservoir==""]<-"missing_label"

  output<-data.frame(
    original_row=seq_len(nrow(data)),
    virus_name=data[["Virus name"]],
    genbank_accession=data[["Genbank accession"]],
    accession_without_version=sub("\\..*$", "", data[["Genbank accession"]]),
    viral_group=data[["Viral group"]],
    reservoir=reservoir,
    original_model_role=role,
    fasta_match=data[["Genbank accession"]] %in% fasta.headers,
    stringsAsFactors=FALSE
  )
  stopifnot(nrow(output)==536, all(output$fasta_match))
  write_csv(output, "original_virus_inventory.csv")
  output
}

build_ncbi_metadata<-function(original) {
  datasets<-read.delim(
    "data/raw/original_ncbi_metadata.tsv",
    check.names=FALSE,
    stringsAsFactors=FALSE,
    colClasses="character"
  )
  efetch<-read.csv(
    "data/raw/original_missing_efetch_metadata.csv",
    stringsAsFactors=FALSE,
    colClasses="character"
  )
  ncbi<-rbind(
    data.frame(
      accession=datasets[["Accession"]],
      ncbi_virus_name=datasets[["Virus Name"]],
      ncbi_virus_common_name=datasets[["Virus Common Name"]],
      ncbi_taxid=datasets[["Virus Taxonomic ID"]],
      ncbi_host_name=datasets[["Host Name"]],
      ncbi_host_common_name=datasets[["Host Common Name"]],
      ncbi_host_taxid=datasets[["Host Taxonomic ID"]],
      metadata_source="NCBI Datasets",
      stringsAsFactors=FALSE
    ),
    data.frame(
      accession=efetch$accession,
      ncbi_virus_name=efetch$ncbi_organism,
      ncbi_virus_common_name="",
      ncbi_taxid=efetch$ncbi_taxid,
      ncbi_host_name="",
      ncbi_host_common_name="",
      ncbi_host_taxid="",
      metadata_source="NCBI EFetch",
      stringsAsFactors=FALSE
    )
  )
  stopifnot(nrow(ncbi)==536, !anyDuplicated(ncbi$accession))
  match.rows<-match(original$genbank_accession, ncbi$accession)
  output<-data.frame(
    original,
    ncbi_virus_name=ncbi$ncbi_virus_name[match.rows],
    ncbi_virus_common_name=ncbi$ncbi_virus_common_name[match.rows],
    ncbi_taxid=ncbi$ncbi_taxid[match.rows],
    ncbi_host_name=ncbi$ncbi_host_name[match.rows],
    ncbi_host_common_name=ncbi$ncbi_host_common_name[match.rows],
    ncbi_host_taxid=ncbi$ncbi_host_taxid[match.rows],
    ncbi_metadata_source=ncbi$metadata_source[match.rows],
    stringsAsFactors=FALSE
  )
  stopifnot(nrow(output)==536, !any(is.na(output$ncbi_taxid) | output$ncbi_taxid==""))
  write_csv(output, "original_virus_ncbi_metadata.csv")
}

freeze_taxonomy<-function() {
  expected.rows<-c(
    original_to_current_ictv_crosswalk.csv=536,
    unresolved_original_to_ictv.csv=85,
    unresolved_ncbi_taxonomy_alias_audit.csv=16,
    historical_ictv_reconciliation_audit.csv=85,
    historical_vmr_archive_audit.csv=23,
    original_to_current_ictv_crosswalk_reconciled.csv=536,
    unresolved_original_to_ictv_reconciled.csv=80,
    remaining_ictv_reconciliation_queue.csv=80
  )
  evidence<-lapply(names(expected.rows), read_csv, colClasses="character")
  names(evidence)<-names(expected.rows)
  stopifnot(mapply(nrow, evidence)==expected.rows)

  crosswalk<-evidence[["original_to_current_ictv_crosswalk_reconciled.csv"]]
  queue<-evidence[["remaining_ictv_reconciliation_queue.csv"]]
  historical<-evidence[["historical_ictv_reconciliation_audit.csv"]]
  original<-read.csv(
    "data/original/BabayanEtAl_VirusData.csv",
    stringsAsFactors=FALSE,
    check.names=FALSE
  )
  matched<-crosswalk$ictv_match_status=="matched"
  queue.rows<-match(crosswalk$original_row, queue$original_row)
  commits<-unique(historical$ictv_database_commit[historical$ictv_database_commit!=""])
  releases<-unique(historical$current_vmr_release[historical$current_vmr_release!=""])
  stopifnot(length(commits)==1, length(releases)==1, sum(matched)==456)

  decisions<-data.frame(
    mapping_policy_version="exact_auditable_v1",
    taxonomy_release_status="frozen",
    original_row=crosswalk$original_row,
    virus_name=crosswalk$virus_name,
    genbank_accession=crosswalk$genbank_accession,
    viral_group=crosswalk$viral_group,
    reservoir=crosswalk$reservoir,
    original_model_role=crosswalk$original_model_role,
    original_model_record="preserve_unchanged",
    reconciliation_decision=ifelse(
      matched,
      "accepted_current_ictv_match",
      "retain_unmatched_after_exact_audit"
    ),
    reconciliation_decision_basis=ifelse(
      matched,
      crosswalk$ictv_match_method,
      queue$evidence_class[queue.rows]
    ),
    ictv_match_method=crosswalk$ictv_match_method,
    current_species=crosswalk$current_species,
    current_ictv_id=crosswalk$current_ictv_id,
    current_family=crosswalk$current_family,
    unresolved_review_priority=ifelse(
      matched,
      NA_character_,
      queue$review_priority[queue.rows]
    ),
    unresolved_recommended_action=ifelse(
      matched,
      NA_character_,
      queue$recommended_next_action[queue.rows]
    ),
    current_vmr_release=releases,
    ictv_database_commit=commits,
    stringsAsFactors=FALSE
  )
  stopifnot(
    nrow(decisions)==536,
    !anyDuplicated(decisions$original_row),
    same_values(decisions$virus_name, original[["Virus name"]]),
    same_values(decisions$genbank_accession, original[["Genbank accession"]]),
    same_values(decisions$reservoir, original[["Reservoir"]]),
    sum(!matched)==80,
    all(decisions$current_species[matched]!=""),
    all(decisions$current_ictv_id[matched]!=""),
    all(decisions$unresolved_review_priority[!matched]!=""),
    all(decisions$unresolved_recommended_action[!matched]!="")
  )
  write_csv(decisions, "taxonomy_reconciliation_decisions.csv")
}

audit_model_source<-function() {
  source.revision<-system2(
    "git",
    c("-C", "external/ViralHostPredictor", "rev-parse", "HEAD"),
    stdout=TRUE
  )
  stopifnot(length(source.revision)==1, nchar(source.revision)==40)
  files<-sort(list.files(
    "external/ViralHostPredictor",
    pattern="[.](R|py)$",
    full.names=TRUE
  ))
  classify<-function(name, patterns, labels, fallback) {
    hit<-which(vapply(patterns, grepl, logical(1), x=name, ignore.case=TRUE))[1]
    if (is.na(hit)) fallback else labels[hit]
  }
  rows<-lapply(files, function(path) {
    name<-basename(path)
    source<-paste(readLines(path, warn=FALSE), collapse="\n")
    language<-ifelse(grepl("[.]R$", name), "R", "Python")
    packages<-regmatches(
      source,
      gregexpr("(?:library|require)\\s*\\(\\s*[A-Za-z0-9._]+", source, perl=TRUE)
    )[[1]]
    packages<-if (length(packages) && packages[1]!="") paste(
      sort(unique(sub(".*\\(\\s*", "", packages, perl=TRUE))),
      collapse=";"
    ) else NA_character_
    syntax<-if (language=="Python") "valid_python_ast_checked_2026-08-01" else tryCatch(
      { parse(path); "valid" },
      error=function(error) ifelse(
        grepl("unexpected string constant", conditionMessage(error)),
        "invalid_python_style_header",
        "invalid_other"
      )
    )
    data.frame(
      source_revision=source.revision,
      script=name,
      language=language,
      model_target=classify(
        name,
        c("reservoir", "arthropod", "vector"),
        c("reservoir_host", "arthropod_borne", "vector_taxon"),
        "multiple_targets"
      ),
      workflow_role=classify(
        name,
        c("featureSelection", "Study_wide", "algo_comparison"),
        c("feature_selection", "study_wide_summary", "algorithm_comparison"),
        "prediction"
      ),
      uses_selected_genomic_features=grepl("selGen|featureSelection", name, ignore.case=TRUE),
      uses_phylogenetic_neighborhood=grepl("PN", name),
      uses_h2o=grepl("h2o", source, ignore.case=TRUE),
      uses_blast=grepl("makeblastdb|blastn", source),
      has_working_directory_placeholder=grepl(
        "setwd\\(\"\"\\)|wd1\\s*<-\\s*\"\"",
        source,
        perl=TRUE
      ),
      has_input_filename_placeholder=grepl(
        "filename of the appropriate database|read[.]csv\\(file=\"\"",
        source,
        perl=TRUE
      ),
      syntax_status=syntax,
      r_packages=ifelse(language=="R", packages, NA_character_),
      stringsAsFactors=FALSE
    )
  })
  inventory<-do.call(rbind, rows)
  stopifnot(
    nrow(inventory)==14,
    sum(inventory$language=="R")==13,
    all(inventory$syntax_status %in% c(
      "valid",
      "valid_python_ast_checked_2026-08-01",
      "invalid_python_style_header"
    ))
  )
  write_csv(inventory, "original_model_code_inventory.csv")
}

inventory<-build_inventory()
build_ncbi_metadata(read_csv("original_virus_inventory.csv", colClasses="character"))
freeze_taxonomy()
audit_model_source()
cat("Validated and rebuilt project metadata for 536 original records.\n")
