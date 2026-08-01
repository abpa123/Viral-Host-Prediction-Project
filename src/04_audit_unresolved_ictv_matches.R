crosswalk<-read.csv(
  "data/metadata/original_to_current_ictv_crosswalk.csv",
  stringsAsFactors=FALSE,
  check.names=FALSE,
  colClasses="character"
)

stopifnot(nrow(crosswalk)==536)

unresolved<-crosswalk[
  crosswalk$ictv_match_status!="matched",
]

columns<-c(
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

write.csv(
  unresolved[, columns],
  "data/metadata/unresolved_original_to_ictv.csv",
  row.names=FALSE,
  na=""
)

cat("Created unresolved_original_to_ictv.csv\n\n")
cat("Unresolved viruses:", nrow(unresolved), "\n\n")

cat("By original model role:\n")
print(
  sort(
    table(unresolved$original_model_role),
    decreasing=TRUE
  )
)

cat("\nBy original viral group:\n")
print(
  sort(
    table(unresolved$viral_group),
    decreasing=TRUE
  )
)

cat("\nBy NCBI family:\n")
print(
  sort(
    table(unresolved$ncbi_family_name),
    decreasing=TRUE
  )
)

cat("\nBy NCBI genus:\n")
print(
  head(
    sort(
      table(unresolved$ncbi_genus_name),
      decreasing=TRUE
    ),
    30
  )
)

cat("\nBy NCBI taxonomy rank:\n")
print(
  sort(
    table(unresolved$ncbi_taxonomy_rank),
    decreasing=TRUE
  )
)

cat("\nUnresolved primary-training viruses:\n")

primary<-unresolved[
  unresolved$original_model_role=="primary_training",
  c(
    "virus_name",
    "genbank_accession",
    "reservoir",
    "ncbi_species_name",
    "ncbi_genus_name",
    "ncbi_family_name"
  )
]

print(primary, row.names=FALSE)
