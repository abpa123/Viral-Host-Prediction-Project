vmr<-suppressWarnings(
  readxl::read_excel(
    "data/raw/VMR_MSL41.v1.20260729.xlsx",
    sheet="VMR MSL41",
    col_types="text"
  )
)

unresolved<-read.csv(
  "data/metadata/unresolved_original_to_ictv.csv",
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

requested.taxids<-scan(
  "data/raw/unresolved_species_taxids.txt",
  what="character",
  quiet=TRUE
)

json.lines<-readLines(
  "data/raw/unresolved_taxonomy_names.jsonl"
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

alias.records<-list()
json.taxids<-character()

for (i in seq_along(json.lines)) {
  record<-jsonlite::fromJSON(
    json.lines[i],
    simplifyVector=FALSE
  )

  taxonomy<-record$taxonomy
  taxid<-as.character(taxonomy$tax_id)
  query<-as.character(unlist(record$query))

  stopifnot(
    length(taxid)==1,
    taxid %in% query,
    taxonomy$rank=="SPECIES"
  )

  json.taxids<-c(json.taxids, taxid)

  scientific.name<-
    taxonomy$current_scientific_name$name

  informal.names<-unlist(
    taxonomy$current_scientific_name$informal_names,
    use.names=FALSE
  )

  other.common.names<-unlist(
    taxonomy$other_common_names,
    use.names=FALSE
  )

  add_aliases<-function(values, type) {
    values<-as.character(values)
    values<-trimws(values)
    values<-values[values!=""]

    if (length(values)==0) {
      return(invisible(NULL))
    }

    for (value in values) {
      alias.records[[length(alias.records)+1]] <<- data.frame(
        ncbi_species_taxid=taxid,
        ncbi_species_name=scientific.name,
        ncbi_alias_type=type,
        ncbi_alias=value,
        stringsAsFactors=FALSE
      )
    }

    invisible(NULL)
  }

  add_aliases(informal.names, "informal_name")
  add_aliases(other.common.names, "other_common_name")
}

unresolved.taxids<-unique(
  unresolved$ncbi_species_taxid[
    !is.na(unresolved$ncbi_species_taxid) &
    unresolved$ncbi_species_taxid!=""
  ]
)

stopifnot(
  length(json.lines)==83,
  length(unique(json.taxids))==83,
  length(unique(requested.taxids))==83,
  length(unresolved.taxids)==83,
  setequal(json.taxids, requested.taxids),
  setequal(json.taxids, unresolved.taxids)
)

aliases<-do.call(rbind, alias.records)
aliases$normalized_alias<-normalize_name(aliases$ncbi_alias)

ictv.name.fields<-c(
  "Species",
  "Virus name(s)",
  "Virus name abbreviation(s)",
  "Virus isolate designation"
)

name.maps<-lapply(
  ictv.name.fields,
  function(field) {
    values<-lapply(vmr[[field]], split_names)

    data.frame(
      normalized_name=normalize_name(unlist(values)),
      vmr_row=rep(
        seq_len(nrow(vmr)),
        lengths(values)
      ),
      ictv_match_source=field,
      stringsAsFactors=FALSE
    )
  }
)

name.map<-do.call(rbind, name.maps)

join_values<-function(x) {
  x<-unique(x[!is.na(x) & x!=""])

  if (length(x)==0) {
    return(NA_character_)
  }

  paste(x, collapse="; ")
}

audit.rows<-vector("list", nrow(aliases))

for (i in seq_len(nrow(aliases))) {
  key<-aliases$normalized_alias[i]

  name.hits<-
    name.map$normalized_name==key &
    name.map$normalized_name!=""

  candidate.rows<-unique(name.map$vmr_row[name.hits])
  candidate.species<-unique(
    vmr$Species[candidate.rows]
  )
  candidate.species<-candidate.species[
    !is.na(candidate.species) &
    candidate.species!=""
  ]

  status<-if (length(candidate.species)==0) {
    "no_exact_match"
  } else if (length(candidate.species)==1) {
    "unique_ictv_species"
  } else {
    "ambiguous_ictv_species"
  }

  source.fields<-name.map$ictv_match_source[name.hits]

  audit.rows[[i]]<-data.frame(
    aliases[i,],
    original_virus_count=sum(
      unresolved$ncbi_species_taxid==
      aliases$ncbi_species_taxid[i]
    ),
    exact_match_status=status,
    ictv_match_source=join_values(source.fields),
    ictv_candidate_rows=length(candidate.rows),
    ictv_candidate_species_count=
      length(candidate.species),
    ictv_candidate_species=
      join_values(candidate.species),
    ictv_candidate_ids=
      join_values(vmr$ICTV_ID[candidate.rows]),
    stringsAsFactors=FALSE
  )
}

audit<-do.call(rbind, audit.rows)

stopifnot(
  nrow(audit)==16,
  sum(audit$ncbi_alias_type=="informal_name")==11,
  sum(audit$ncbi_alias_type=="other_common_name")==5
)

write.csv(
  audit,
  "data/metadata/unresolved_ncbi_taxonomy_alias_audit.csv",
  row.names=FALSE,
  na=""
)

cat("Created unresolved_ncbi_taxonomy_alias_audit.csv\n\n")
cat("Taxonomy records:", length(json.lines), "\n")
cat("Aliases tested:", nrow(audit), "\n\n")

cat("Alias types:\n")
print(table(audit$ncbi_alias_type))

cat("\nExact ICTV match status:\n")
print(table(audit$exact_match_status))
