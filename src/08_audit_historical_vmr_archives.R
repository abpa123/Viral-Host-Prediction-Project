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

split_names<-function(x) {
  if (is.na(x) || x=="") {
    return(character())
  }

  values<-unlist(
    strsplit(x, "\\s*;\\s*|\\r?\\n", perl=TRUE)
  )

  values<-trimws(values)
  values[values!=""]
}

join_values<-function(x) {
  x<-unique(x[!is.na(x) & x!=""])

  if (length(x)==0) {
    return(NA_character_)
  }

  paste(x, collapse="; ")
}

name.queries<-rbind(
  data.frame(
    genbank_accession=unresolved$genbank_accession,
    evidence_source="original_virus_name",
    evidence_value=unresolved$virus_name,
    stringsAsFactors=FALSE
  ),
  data.frame(
    genbank_accession=unresolved$genbank_accession,
    evidence_source="ncbi_virus_name",
    evidence_value=unresolved$ncbi_virus_name,
    stringsAsFactors=FALSE
  ),
  data.frame(
    genbank_accession=unresolved$genbank_accession,
    evidence_source="ncbi_species_name",
    evidence_value=unresolved$ncbi_species_name,
    stringsAsFactors=FALSE
  )
)

alias.queries<-merge(
  unresolved[, c(
    "genbank_accession",
    "ncbi_species_taxid"
  )],
  alias.audit[, c(
    "ncbi_species_taxid",
    "ncbi_alias_type",
    "ncbi_alias"
  )],
  by="ncbi_species_taxid"
)

if (nrow(alias.queries)>0) {
  name.queries<-rbind(
    name.queries,
    data.frame(
      genbank_accession=
        alias.queries$genbank_accession,
      evidence_source=paste0(
        "ncbi_",
        alias.queries$ncbi_alias_type
      ),
      evidence_value=alias.queries$ncbi_alias,
      stringsAsFactors=FALSE
    )
  )
}

name.queries$normalized_value<-
  normalize_name(name.queries$evidence_value)

historical.audit<-historical.audit[
  historical.audit$reconciliation_status!="accepted",
]

accession.queries<-rbind(
  data.frame(
    genbank_accession=unresolved$genbank_accession,
    evidence_source="original_accession",
    evidence_value=sub(
      "\\.[0-9]+$",
      "",
      unresolved$genbank_accession
    ),
    stringsAsFactors=FALSE
  ),
  data.frame(
    genbank_accession=
      historical.audit$genbank_accession,
    evidence_source="refseq_derived_accession",
    evidence_value=
      historical.audit$refseq_derived_accession,
    stringsAsFactors=FALSE
  )
)

accession.queries<-accession.queries[
  !is.na(accession.queries$evidence_value) &
  accession.queries$evidence_value!="",
]

vmr.files<-list.files(
  "data/raw/historical_vmr",
  pattern="[.]xlsx$",
  full.names=TRUE
)

archive.hits<-list()

for (file in vmr.files) {
  filename<-basename(file)
  msl.release<-sub(
    ".*MSL([0-9]+).*",
    "\\1",
    filename
  )

  if (msl.release==filename || as.integer(msl.release)>=41) {
    next
  }

  sheet<-readxl::excel_sheets(file)[1]
  vmr<-suppressMessages(
    suppressWarnings(
      readxl::read_excel(
        file,
        sheet=sheet,
        col_types="text"
      )
    )
  )

  column.names<-names(vmr)
  species.column<-which(column.names=="Species")[1]
  accession.column<-grep(
    "GENBANK accession",
    column.names,
    ignore.case=TRUE
  )[1]

  if (is.na(species.column) || is.na(accession.column)) {
    next
  }

  sort.column<-grep(
    "^Species sort$|^Sort$",
    column.names,
    ignore.case=TRUE
  )[1]

  if (!is.na(sort.column)) {
    groups<-split(
      seq_len(nrow(vmr)),
      vmr[[sort.column]]
    )

    species<-vmr[[species.column]]
    species[is.na(species)]<-""

    for (rows in groups) {
      known<-unique(species[rows][species[rows]!=""])

      if (length(known)>0) {
        species[rows][species[rows]==""]<-known[1]
      }
    }

    vmr[[species.column]]<-species
  }

  name.columns<-unique(c(
    species.column,
    grep(
      paste0(
        "Virus +name ?\\(s\\)|",
        "abbreviation|isolate designation"
      ),
      column.names,
      ignore.case=TRUE
    )
  ))

  name.maps<-lapply(
    name.columns,
    function(column) {
      values<-lapply(vmr[[column]], split_names)

      data.frame(
        normalized_value=normalize_name(unlist(values)),
        vmr_row=rep(
          seq_len(nrow(vmr)),
          lengths(values)
        ),
        matched_field=column.names[column],
        stringsAsFactors=FALSE
      )
    }
  )

  name.map<-do.call(rbind, name.maps)

  name.hits<-merge(
    name.queries,
    name.map,
    by="normalized_value"
  )
  name.hits<-name.hits[
    name.hits$normalized_value!="",
  ]

  if (nrow(name.hits)>0) {
    archive.hits[[length(archive.hits)+1]]<-data.frame(
      genbank_accession=name.hits$genbank_accession,
      evidence_source=name.hits$evidence_source,
      evidence_value=name.hits$evidence_value,
      msl_release=msl.release,
      vmr_file=filename,
      matched_field=name.hits$matched_field,
      historical_species=
        vmr[[species.column]][name.hits$vmr_row],
      stringsAsFactors=FALSE
    )
  }

  accession.values<-lapply(
    vmr[[accession.column]],
    extract_accessions
  )

  accession.map<-data.frame(
    evidence_value=unlist(accession.values),
    vmr_row=rep(
      seq_len(nrow(vmr)),
      lengths(accession.values)
    ),
    stringsAsFactors=FALSE
  )

  accession.hits<-merge(
    accession.queries,
    accession.map,
    by="evidence_value"
  )

  if (nrow(accession.hits)>0) {
    archive.hits[[length(archive.hits)+1]]<-data.frame(
      genbank_accession=
        accession.hits$genbank_accession,
      evidence_source=accession.hits$evidence_source,
      evidence_value=accession.hits$evidence_value,
      msl_release=msl.release,
      vmr_file=filename,
      matched_field=column.names[accession.column],
      historical_species=
        vmr[[species.column]][accession.hits$vmr_row],
      stringsAsFactors=FALSE
    )
  }
}

hits<-unique(do.call(rbind, archive.hits))

clean_ictv_field<-function(x) {
  x[x=="\\N"]<-NA_character_
  quoted<-!is.na(x) & grepl('^".*"$', x)
  x[quoted]<-substring(
    x[quoted],
    2,
    nchar(x[quoted])-1
  )
  gsub('""', '"', x, fixed=TRUE)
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

nodes<-read_ictv_tsv(
  paste0(
    "data/raw/ICTVdatabase/data/",
    "taxonomy_node_export.utf8.txt"
  ),
  c(
    "msl_release_num",
    "name",
    "ictv_id",
    "is_hidden",
    "is_deleted",
    "lineage",
    "rank"
  )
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
historical.nodes$normalized_name<-
  normalize_name(historical.nodes$name)

current.nodes<-nodes[
  visible.species &
  nodes$msl_release_num=="41",
]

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

historical.nodes$family<-vapply(
  historical.nodes$lineage,
  extract_family,
  character(1)
)

audit.rows<-vector("list", nrow(hits))

for (i in seq_len(nrow(hits))) {
  historical.matches<-historical.nodes[
    historical.nodes$msl_release_num==
      hits$msl_release[i] &
    historical.nodes$normalized_name==
      normalize_name(hits$historical_species[i]),
  ]

  historical.ids<-unique(
    historical.matches$ictv_id
  )

  direct.ids<-historical.ids[
    historical.ids %in% current.nodes$ictv_id
  ]

  linked.ids<-merge.split$next_ictv_id[
    merge.split$prev_ictv_id %in% historical.ids
  ]

  current.ids<-unique(c(direct.ids, linked.ids))
  current.matches<-current.nodes[
    current.nodes$ictv_id %in% current.ids,
  ]

  original.family<-unresolved$ncbi_family_name[
    match(
      hits$genbank_accession[i],
      unresolved$genbank_accession
    )
  ]

  current.names<-unique(current.matches$name)
  current.families<-unique(current.matches$family)
  historical.families<-unique(
    historical.matches$family
  )

  status<-if (nrow(historical.matches)==0) {
    "historical_species_not_found"
  } else if (
    length(historical.families)!=1 ||
    historical.families[1]!=original.family
  ) {
    "family_conflict"
  } else if (nrow(current.matches)==0) {
    "no_current_descendant"
  } else if (
    length(current.names)!=1 ||
    length(unique(current.matches$ictv_id))!=1
  ) {
    "ambiguous_current_species"
  } else if (
    length(current.families)!=1 ||
    current.families[1]!=original.family
  ) {
    "family_conflict"
  } else {
    "unique_family_consistent"
  }

  audit.rows[[i]]<-data.frame(
    hits[i,],
    historical_ictv_ids=
      join_values(historical.ids),
    historical_candidate_families=
      join_values(historical.families),
    current_candidate_species=
      join_values(current.names),
    current_candidate_ictv_ids=
      join_values(paste0("ICTV", current.matches$ictv_id)),
    current_candidate_families=
      join_values(current.families),
    archive_match_status=status,
    stringsAsFactors=FALSE
  )
}

audit<-do.call(rbind, audit.rows)

audit<-audit[
  order(
    audit$genbank_accession,
    as.integer(audit$msl_release),
    audit$evidence_source,
    audit$historical_species
  ),
]

stopifnot(
  nrow(audit)>0,
  all(audit$genbank_accession %in%
      unresolved$genbank_accession),
  all(as.integer(audit$msl_release)<41)
)

write.csv(
  audit,
  paste0(
    "data/metadata/",
    "historical_vmr_archive_audit.csv"
  ),
  row.names=FALSE,
  na=""
)

cat("Created historical_vmr_archive_audit.csv\n\n")
cat("Archive files inspected:",
    sum(
      as.integer(sub(
        ".*MSL([0-9]+).*",
        "\\1",
        basename(vmr.files)
      ))<41,
      na.rm=TRUE
    ),
    "\n")
cat("Unresolved records with exact archive evidence:",
    length(unique(audit$genbank_accession)),
    "\n\n")
cat("Archive match status:\n")
print(sort(table(audit$archive_match_status), decreasing=TRUE))
