vmr<-suppressWarnings(
  readxl::read_excel(
    "data/raw/VMR_MSL41.v1.20260729.xlsx",
    sheet="VMR MSL41",
    col_types="text"
  )
)

ictv.database.commit<-system2(
  "git",
  c(
    "-C",
    "data/raw/ICTVdatabase",
    "rev-parse",
    "HEAD"
  ),
  stdout=TRUE
)

stopifnot(
  length(ictv.database.commit)==1,
  grepl("^[0-9a-f]{40}$", ictv.database.commit)
)

crosswalk<-read.csv(
  "data/metadata/original_to_current_ictv_crosswalk.csv",
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

normalize_name<-function(x) {
  x[is.na(x)]<-""
  x<-iconv(x, to="ASCII//TRANSLIT")
  x[is.na(x)]<-""
  x<-tolower(x)
  x<-gsub("\\([^)]*\\)", " ", x)
  x<-gsub("\\[[^]]*\\]", " ", x)
  x<-gsub("&", " and ", x)
  x<-gsub("[^a-z0-9]+", " ", x)
  x<-gsub("\\s+", " ", x)
  trimws(x)
}

extract_accessions<-function(x) {
  if (is.na(x) || x=="") {
    return(character())
  }

  matches<-gregexpr(
    "[A-Z]{1,4}_?[0-9]{5,9}(?:\\.[0-9]+)?",
    x,
    perl=TRUE
  )

  values<-regmatches(x, matches)[[1]]

  if (length(values)==0 || values[1]=="-1") {
    return(character())
  }

  sub("\\.[0-9]+$", "", values)
}

join_values<-function(x) {
  x<-unique(x[!is.na(x) & x!=""])

  if (length(x)==0) {
    return(NA_character_)
  }

  paste(x, collapse="; ")
}

taxonomy.columns<-c(
  "Realm",
  "Subrealm",
  "Kingdom",
  "Subkingdom",
  "Phylum",
  "Subphylum",
  "Class",
  "Subclass",
  "Order",
  "Suborder",
  "Family",
  "Subfamily",
  "Genus",
  "Subgenus",
  "Species",
  "ICTV_ID"
)

species.groups<-split(
  seq_len(nrow(vmr)),
  vmr[["Species Sort"]]
)

for (column in taxonomy.columns) {
  values<-vmr[[column]]
  values[is.na(values)]<-""

  for (rows in species.groups) {
    known<-unique(values[rows][values[rows]!=""])

    if (length(known)>0) {
      values[rows][values[rows]==""]<-known[1]
    }
  }

  values[values==""]<-NA_character_
  vmr[[column]]<-values
}

accession.list<-lapply(
  vmr[["Virus GENBANK accession"]],
  extract_accessions
)

accession.map<-data.frame(
  accession=unlist(accession.list),
  vmr_row=rep(
    seq_len(nrow(vmr)),
    lengths(accession.list)
  ),
  stringsAsFactors=FALSE
)

choose_vmr_species<-function(rows) {
  rows<-unique(rows[!is.na(rows)])

  if (length(rows)==0) {
    return(list(
      status="no_match",
      row=NA_integer_,
      rows=integer(),
      species=character(),
      ictv_ids=character(),
      families=character()
    ))
  }

  species<-unique(vmr$Species[rows])
  species<-species[!is.na(species) & species!=""]

  ictv.ids<-unique(vmr$ICTV_ID[rows])
  ictv.ids<-ictv.ids[!is.na(ictv.ids) & ictv.ids!=""]

  families<-unique(vmr$Family[rows])
  families<-families[!is.na(families) & families!=""]

  if (length(species)!=1 || length(ictv.ids)!=1) {
    return(list(
      status="ambiguous",
      row=NA_integer_,
      rows=rows,
      species=species,
      ictv_ids=ictv.ids,
      families=families
    ))
  }

  species.rows<-which(vmr$Species==species[1])
  exemplar.rows<-species.rows[
    vmr[["Exemplar or additional isolate"]][species.rows]=="E"
  ]

  selected<-if (length(exemplar.rows)>0) {
    exemplar.rows[1]
  } else {
    species.rows[1]
  }

  list(
    status="unique",
    row=selected,
    rows=rows,
    species=species,
    ictv_ids=ictv.ids,
    families=families
  )
}

genbank.text<-paste(
  readLines("data/raw/unresolved_refseq_records.gb"),
  collapse="\n"
)

genbank.records<-strsplit(
  genbank.text,
  "\n//(?:\n|$)",
  perl=TRUE
)[[1]]

refseq.links<-list()

for (record in genbank.records) {
  version.match<-regmatches(
    record,
    regexec(
      "(?m)^VERSION\\s+(\\S+)",
      record,
      perl=TRUE
    )
  )[[1]]

  if (length(version.match)<2) {
    next
  }

  refseq<-sub(
    "\\.[0-9]+$",
    "",
    version.match[2]
  )

  derived.match<-regmatches(
    record,
    regexec(
      paste0(
        "(?i)reference sequence was derived from\\s+",
        "([A-Z]{1,4}_?[0-9]{5,9}(?:\\.[0-9]+)?)"
      ),
      record,
      perl=TRUE
    )
  )[[1]]

  derived<-if (length(derived.match)>=2) {
    sub("\\.[0-9]+$", "", derived.match[2])
  } else {
    NA_character_
  }

  refseq.links[[length(refseq.links)+1]]<-data.frame(
    refseq_accession=refseq,
    derived_genbank_accession=derived,
    stringsAsFactors=FALSE
  )
}

refseq.links<-do.call(rbind, refseq.links)

clean_ictv_field<-function(x) {
  x[x=="\\N"]<-NA_character_
  quoted<-!is.na(x) & grepl('^".*"$', x)
  x[quoted]<-substring(
    x[quoted],
    2,
    nchar(x[quoted])-1
  )
  x<-gsub('""', '"', x, fixed=TRUE)
  x
}

read_ictv_tsv<-function(path, columns) {
  values<-read.delim(
    path,
    stringsAsFactors=FALSE,
    check.names=FALSE,
    colClasses="character",
    quote="",
    comment.char="",
    fill=TRUE
  )

  for (column in columns) {
    values[[column]]<-clean_ictv_field(
      values[[column]]
    )
  }

  values
}

node.columns<-c(
  "taxnode_id",
  "tree_id",
  "msl_release_num",
  "name",
  "ictv_id",
  "is_hidden",
  "is_deleted",
  "in_filename",
  "out_change",
  "out_target",
  "out_filename",
  "lineage",
  "rank"
)

nodes<-read_ictv_tsv(
  paste0(
    "data/raw/ICTVdatabase/data/",
    "taxonomy_node_export.utf8.txt"
  ),
  node.columns
)

merge.split<-read_ictv_tsv(
  paste0(
    "data/raw/ICTVdatabase/data/",
    "taxonomy_node_merge_split.utf8.txt"
  ),
  c("prev_ictv_id", "next_ictv_id")
)

visible.species<-
  nodes$rank=="species" &
  nodes$is_hidden=="0" &
  nodes$is_deleted=="0"

historical.nodes<-nodes[
  visible.species &
  as.integer(nodes$msl_release_num)<41,
]

current.nodes<-nodes[
  visible.species &
  nodes$msl_release_num=="41",
]

historical.nodes$normalized_name<-
  normalize_name(historical.nodes$name)

extract_family<-function(lineage) {
  if (is.na(lineage) || lineage=="") {
    return(NA_character_)
  }

  names<-strsplit(lineage, ";", fixed=TRUE)[[1]]
  families<-names[grepl("viridae$", names)]

  if (length(families)==0) {
    return(NA_character_)
  }

  families[1]
}

current.nodes$family<-vapply(
  current.nodes$lineage,
  extract_family,
  character(1)
)

get_current_candidates<-function(historical.ids) {
  historical.ids<-unique(
    historical.ids[
      !is.na(historical.ids) &
      historical.ids!=""
    ]
  )

  if (length(historical.ids)==0) {
    return(current.nodes[FALSE,])
  }

  direct.ids<-historical.ids[
    historical.ids %in% current.nodes$ictv_id
  ]

  linked.ids<-merge.split$next_ictv_id[
    merge.split$prev_ictv_id %in% historical.ids
  ]

  candidate.ids<-unique(c(direct.ids, linked.ids))
  candidate.ids<-candidate.ids[
    candidate.ids %in% current.nodes$ictv_id
  ]

  current.nodes[
    current.nodes$ictv_id %in% candidate.ids,
  ]
}

unresolved<-crosswalk[
  crosswalk$ictv_match_status!="matched",
]

audit.rows<-vector("list", nrow(unresolved))
accepted.vmr.rows<-rep(NA_integer_, nrow(unresolved))

for (i in seq_len(nrow(unresolved))) {
  accession<-sub(
    "\\.[0-9]+$",
    "",
    unresolved$genbank_accession[i]
  )

  derived<-refseq.links$derived_genbank_accession[
    refseq.links$refseq_accession==accession
  ]
  derived<-unique(derived[!is.na(derived) & derived!=""])

  derived.rows<-accession.map$vmr_row[
    accession.map$accession %in% derived
  ]

  refseq.match<-choose_vmr_species(derived.rows)

  refseq.status<-if (length(derived)==0) {
    "no_derived_accession"
  } else if (refseq.match$status=="no_match") {
    "no_current_vmr_accession_match"
  } else if (refseq.match$status=="ambiguous") {
    "ambiguous_current_vmr_match"
  } else if (
    length(refseq.match$families)!=1 ||
    refseq.match$families[1]!=
      unresolved$ncbi_family_name[i]
  ) {
    "family_conflict"
  } else {
    "unique_family_consistent"
  }

  species.key<-normalize_name(
    unresolved$ncbi_species_name[i]
  )

  historical.matches<-historical.nodes[
    historical.nodes$normalized_name==species.key &
    historical.nodes$normalized_name!="",
  ]

  current.candidates<-get_current_candidates(
    historical.matches$ictv_id
  )

  current.candidate.names<-unique(
    current.candidates$name
  )
  current.candidate.ids<-unique(
    current.candidates$ictv_id
  )
  current.candidate.families<-unique(
    current.candidates$family
  )

  current.vmr.ids<-paste0("ICTV", current.candidate.ids)
  current.vmr.rows<-which(
    vmr$ICTV_ID %in% current.vmr.ids
  )
  historical.vmr.match<-
    choose_vmr_species(current.vmr.rows)

  historical.status<-if (nrow(historical.matches)==0) {
    "no_exact_historical_species_name"
  } else if (length(current.candidate.ids)==0) {
    "no_current_descendant"
  } else if (
    length(current.candidate.names)!=1 ||
    length(current.candidate.ids)!=1
  ) {
    "ambiguous_current_species"
  } else if (
    length(current.candidate.families)!=1 ||
    current.candidate.families[1]!=
      unresolved$ncbi_family_name[i]
  ) {
    "family_conflict"
  } else if (historical.vmr.match$status!="unique") {
    "current_species_missing_or_ambiguous_in_vmr"
  } else {
    "unique_family_consistent"
  }

  final.status<-"unresolved"
  final.method<-"none"
  accepted.id<-NA_character_
  accepted.species<-NA_character_

  if (refseq.status=="unique_family_consistent") {
    final.status<-"accepted"
    final.method<-
      "refseq_derived_accession_to_ictv_accession"
    accepted.vmr.rows[i]<-refseq.match$row
    accepted.id<-refseq.match$ictv_ids[1]
    accepted.species<-refseq.match$species[1]
  } else if (
    historical.status=="unique_family_consistent"
  ) {
    final.status<-"accepted"
    final.method<-"historical_ictv_species_lineage"
    accepted.vmr.rows[i]<-historical.vmr.match$row
    accepted.id<-historical.vmr.match$ictv_ids[1]
    accepted.species<-historical.vmr.match$species[1]
  }

  audit.rows[[i]]<-data.frame(
    original_row=unresolved$original_row[i],
    virus_name=unresolved$virus_name[i],
    genbank_accession=unresolved$genbank_accession[i],
    original_model_role=
      unresolved$original_model_role[i],
    ncbi_species_taxid=
      unresolved$ncbi_species_taxid[i],
    ncbi_species_name=
      unresolved$ncbi_species_name[i],
    ncbi_family_name=
      unresolved$ncbi_family_name[i],
    refseq_derived_accession=join_values(derived),
    refseq_match_status=refseq.status,
    refseq_candidate_species=
      join_values(refseq.match$species),
    refseq_candidate_ictv_ids=
      join_values(refseq.match$ictv_ids),
    historical_exact_species_names=
      join_values(historical.matches$name),
    historical_ictv_ids=
      join_values(historical.matches$ictv_id),
    historical_msl_releases=
      join_values(historical.matches$msl_release_num),
    historical_proposal_files=join_values(c(
      historical.matches$in_filename,
      historical.matches$out_filename
    )),
    historical_match_status=historical.status,
    historical_current_candidate_species=
      join_values(current.candidate.names),
    historical_current_candidate_ictv_ids=
      join_values(paste0("ICTV", current.candidate.ids)),
    historical_current_candidate_families=
      join_values(current.candidate.families),
    reconciliation_status=final.status,
    reconciliation_method=final.method,
    accepted_current_species=accepted.species,
    accepted_current_ictv_id=accepted.id,
    current_vmr_release="VMR_MSL41.v1.20260729",
    ictv_database_commit=ictv.database.commit,
    stringsAsFactors=FALSE
  )
}

audit<-do.call(rbind, audit.rows)

reconciled<-crosswalk

vmr.output.columns<-c(
  current_realm="Realm",
  current_order="Order",
  current_family="Family",
  current_genus="Genus",
  current_species="Species",
  current_ictv_id="ICTV_ID",
  ictv_exemplar_virus_name="Virus name(s)",
  ictv_exemplar_accession="Virus GENBANK accession",
  ictv_genome_coverage="Genome coverage",
  ictv_genome_type="Genome",
  ictv_host_source="Host source"
)

for (i in which(audit$reconciliation_status=="accepted")) {
  output.row<-match(
    audit$original_row[i],
    reconciled$original_row
  )
  vmr.row<-accepted.vmr.rows[i]
  ictv.id<-vmr$ICTV_ID[vmr.row]
  candidate.rows<-which(vmr$ICTV_ID==ictv.id)

  reconciled$ictv_match_status[output.row]<-"matched"
  reconciled$ictv_match_method[output.row]<-
    audit$reconciliation_method[i]
  reconciled$ictv_candidate_rows[output.row]<-
    length(candidate.rows)
  reconciled$ictv_candidate_species[output.row]<-1

  for (output.column in names(vmr.output.columns)) {
    reconciled[[output.column]][output.row]<-
      vmr[[vmr.output.columns[[output.column]]]][vmr.row]
  }
}

unresolved.columns<-c(
  "virus_name",
  "genbank_accession",
  "viral_group",
  "reservoir",
  "original_model_role",
  "ncbi_virus_name",
  "ncbi_taxid",
  "ncbi_current_taxid",
  "ncbi_taxonomy_name",
  "ncbi_taxonomy_rank",
  "ncbi_order_name",
  "ncbi_family_name",
  "ncbi_genus_name",
  "ncbi_species_name",
  "ncbi_species_taxid",
  "ictv_match_status",
  "ictv_match_method"
)

still.unresolved<-reconciled[
  reconciled$ictv_match_status!="matched",
  unresolved.columns
]

stopifnot(
  nrow(crosswalk)==536,
  nrow(unresolved)==85,
  nrow(refseq.links)==75,
  nrow(audit)==85,
  sum(audit$reconciliation_status=="accepted")==5,
  sum(
    audit$reconciliation_method==
    "refseq_derived_accession_to_ictv_accession"
  )==3,
  sum(
    audit$reconciliation_method==
    "historical_ictv_species_lineage"
  )==2,
  sum(reconciled$ictv_match_status=="matched")==456,
  nrow(still.unresolved)==80,
  !any(
    reconciled$ictv_match_status=="matched" &
    (
      is.na(reconciled$current_species) |
      reconciled$current_species==""
    )
  )
)

write.csv(
  audit,
  paste0(
    "data/metadata/",
    "historical_ictv_reconciliation_audit.csv"
  ),
  row.names=FALSE,
  na=""
)

write.csv(
  reconciled,
  paste0(
    "data/metadata/",
    "original_to_current_ictv_crosswalk_reconciled.csv"
  ),
  row.names=FALSE,
  na=""
)

write.csv(
  still.unresolved,
  paste0(
    "data/metadata/",
    "unresolved_original_to_ictv_reconciled.csv"
  ),
  row.names=FALSE,
  na=""
)

cat("Created historical ICTV reconciliation outputs\n\n")
cat("Accepted exact reconciliations:",
    sum(audit$reconciliation_status=="accepted"),
    "\n")
print(table(audit$reconciliation_method))
cat("\nReconciled match status:\n")
print(table(reconciled$ictv_match_status))
