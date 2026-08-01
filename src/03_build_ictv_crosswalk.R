vmr<-suppressWarnings(
  readxl::read_excel(
    "data/raw/VMR_MSL41.v1.20260729.xlsx",
    sheet="VMR MSL41",
    col_types="text"
  )
)

original<-read.csv(
  "data/metadata/original_virus_ncbi_metadata.csv",
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

taxonomy<-read.delim(
  "data/raw/original_taxonomy_summary.tsv",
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

  m<-gregexpr(
    "[A-Z]{1,4}_?[0-9]{5,9}(?:\\.[0-9]+)?",
    x,
    perl=TRUE
  )

  values<-regmatches(x, m)[[1]]

  if (length(values)==0 || values[1]=="-1") {
    return(character())
  }

  values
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

accession.list<-lapply(
  vmr[["Virus GENBANK accession"]],
  extract_accessions
)

accession.map<-data.frame(
  key=sub(
    "\\.[0-9]+$",
    "",
    unlist(accession.list)
  ),
  vmr_row=rep(
    seq_len(nrow(vmr)),
    lengths(accession.list)
  ),
  stringsAsFactors=FALSE
)

virus.name.list<-lapply(
  vmr[["Virus name(s)"]],
  split_names
)

virus.name.map<-data.frame(
  key=normalize_name(unlist(virus.name.list)),
  vmr_row=rep(
    seq_len(nrow(vmr)),
    lengths(virus.name.list)
  ),
  stringsAsFactors=FALSE
)

species.map<-data.frame(
  key=normalize_name(vmr$Species),
  vmr_row=seq_len(nrow(vmr)),
  stringsAsFactors=FALSE
)

lookup_rows<-function(map, key) {
  if (is.na(key) || key=="") {
    return(integer())
  }

  rows<-which(
    !is.na(map$key) &
    map$key!="" &
    map$key==key
  )

  map$vmr_row[rows]
}

choose_match<-function(rows) {
  rows<-unique(rows[!is.na(rows)])

  if (length(rows)==0) {
    return(list(
      status="unmatched",
      row=NA_integer_,
      candidate_rows=0,
      candidate_species=0
    ))
  }

  species<-unique(vmr$Species[rows])
  species<-species[
    !is.na(species) &
    species!=""
  ]

  if (length(species)!=1) {
    return(list(
      status="ambiguous",
      row=NA_integer_,
      candidate_rows=length(rows),
      candidate_species=length(species)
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
    status="matched",
    row=selected,
    candidate_rows=length(rows),
    candidate_species=1
  )
}

original$ncbi_taxid<-trimws(original$ncbi_taxid)
taxonomy$Taxid<-trimws(taxonomy$Taxid)

taxid.redirects<-c(
  "157619"="2560316",
  "623144"="2560318"
)

lookup.taxid<-original$ncbi_taxid

redirected<-lookup.taxid %in% names(taxid.redirects)

lookup.taxid[redirected]<-
  unname(taxid.redirects[lookup.taxid[redirected]])

tax.match<-match(
  lookup.taxid,
  taxonomy$Taxid
)

if (any(is.na(tax.match))) {
  cat("Taxids still missing from taxonomy table:\n")
  print(unique(lookup.taxid[is.na(tax.match)]))
  stop("Taxonomy matching is incomplete")
}

original$ncbi_current_taxid<-
  taxonomy[["Taxid"]][tax.match]

original$ncbi_taxonomy_name<-
  taxonomy[["Tax name"]][tax.match]

original$ncbi_taxonomy_rank<-
  taxonomy[["Rank"]][tax.match]

original$ncbi_order_name<-
  taxonomy[["Order name"]][tax.match]

original$ncbi_family_name<-
  taxonomy[["Family name"]][tax.match]

original$ncbi_genus_name<-
  taxonomy[["Genus name"]][tax.match]

original$ncbi_species_name<-
  taxonomy[["Species name"]][tax.match]

original$ncbi_species_taxid<-
  taxonomy[["Species taxid"]][tax.match]

result<-vector("list", nrow(original))

for (i in seq_len(nrow(original))) {
  methods<-list(
    exact_accession=list(
      map=accession.map,
      key=sub(
        "\\.[0-9]+$",
        "",
        original$genbank_accession[i]
      )
    ),
    ncbi_taxonomy_species_to_ictv_species=list(
      map=species.map,
      key=normalize_name(
        original$ncbi_species_name[i]
      )
    ),
    ncbi_name_to_ictv_species=list(
      map=species.map,
      key=normalize_name(
        original$ncbi_virus_name[i]
      )
    ),
    ncbi_name_to_ictv_virus_name=list(
      map=virus.name.map,
      key=normalize_name(
        original$ncbi_virus_name[i]
      )
    ),
    original_name_to_ictv_virus_name=list(
      map=virus.name.map,
      key=normalize_name(
        original$virus_name[i]
      )
    ),
    original_name_to_ictv_species=list(
      map=species.map,
      key=normalize_name(
        original$virus_name[i]
      )
    )
  )

  final<-list(
    status="unmatched",
    row=NA_integer_,
    candidate_rows=0,
    candidate_species=0
  )

  method.used<-"none"
  first.ambiguous<-NULL
  first.ambiguous.method<-"none"

  for (method in names(methods)) {
    candidate.rows<-lookup_rows(
      methods[[method]]$map,
      methods[[method]]$key
    )

    attempt<-choose_match(candidate.rows)

    if (attempt$status=="matched") {
      final<-attempt
      method.used<-method
      break
    }

    if (
      attempt$status=="ambiguous" &&
      is.null(first.ambiguous)
    ) {
      first.ambiguous<-attempt
      first.ambiguous.method<-method
    }
  }

  if (
    final$status=="unmatched" &&
    !is.null(first.ambiguous)
  ) {
    final<-first.ambiguous
    method.used<-first.ambiguous.method
  }

  result[[i]]<-data.frame(
    ictv_match_status=final$status,
    ictv_match_method=method.used,
    ictv_candidate_rows=final$candidate_rows,
    ictv_candidate_species=final$candidate_species,
    vmr_row=final$row,
    stringsAsFactors=FALSE
  )
}

matches<-do.call(rbind, result)
output<-cbind(original, matches)

matched<-output$ictv_match_status=="matched"
rows<-as.integer(output$vmr_row)

get_vmr_value<-function(column) {
  values<-rep(NA_character_, nrow(output))
  values[matched]<-vmr[[column]][rows[matched]]
  values
}

output$current_realm<-get_vmr_value("Realm")
output$current_order<-get_vmr_value("Order")
output$current_family<-get_vmr_value("Family")
output$current_genus<-get_vmr_value("Genus")
output$current_species<-get_vmr_value("Species")
output$current_ictv_id<-get_vmr_value("ICTV_ID")

output$ictv_exemplar_virus_name<-
  get_vmr_value("Virus name(s)")

output$ictv_exemplar_accession<-
  get_vmr_value("Virus GENBANK accession")

output$ictv_genome_coverage<-
  get_vmr_value("Genome coverage")

output$ictv_genome_type<-
  get_vmr_value("Genome")

output$ictv_host_source<-
  get_vmr_value("Host source")

output$vmr_row<-NULL

stopifnot(nrow(output)==536)

stopifnot(
  !any(
    output$ictv_match_status=="matched" &
    (
      is.na(output$current_species) |
      output$current_species==""
    )
  )
)

write.csv(
  output,
  "data/metadata/original_to_current_ictv_crosswalk.csv",
  row.names=FALSE,
  na=""
)

cat("Created original_to_current_ictv_crosswalk.csv\n\n")

cat("Match status:\n")
print(table(output$ictv_match_status))

cat("\nMatch methods:\n")
print(table(output$ictv_match_method))

cat("\nMatch status by original role:\n")
print(table(
  output$original_model_role,
  output$ictv_match_status
))

unresolved<-output[
  output$ictv_match_status!="matched",
]

cat("\nUnresolved viruses:", nrow(unresolved), "\n")

if (nrow(unresolved)>0) {
  print(
    head(
      unresolved[, c(
        "virus_name",
        "genbank_accession",
        "ncbi_virus_name",
        "ncbi_species_name",
        "ncbi_species_taxid",
        "viral_group",
        "reservoir",
        "original_model_role",
        "ictv_match_status",
        "ictv_match_method"
      )],
      30
    ),
    row.names=FALSE
  )
}
