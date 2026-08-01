original<-read.csv(
  "data/metadata/original_virus_inventory.csv",
  stringsAsFactors=FALSE,
  colClasses="character"
)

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

datasets.clean<-data.frame(
  accession=datasets[["Accession"]],
  ncbi_virus_name=datasets[["Virus Name"]],
  ncbi_virus_common_name=datasets[["Virus Common Name"]],
  ncbi_taxid=datasets[["Virus Taxonomic ID"]],
  ncbi_host_name=datasets[["Host Name"]],
  ncbi_host_common_name=datasets[["Host Common Name"]],
  ncbi_host_taxid=datasets[["Host Taxonomic ID"]],
  metadata_source="NCBI Datasets",
  stringsAsFactors=FALSE
)

efetch.clean<-data.frame(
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

ncbi<-rbind(datasets.clean, efetch.clean)

stopifnot(nrow(ncbi)==536)
stopifnot(anyDuplicated(ncbi$accession)==0)
stopifnot(all(original$genbank_accession %in% ncbi$accession))

m<-match(original$genbank_accession, ncbi$accession)

output<-data.frame(
  original,
  ncbi_virus_name=ncbi$ncbi_virus_name[m],
  ncbi_virus_common_name=ncbi$ncbi_virus_common_name[m],
  ncbi_taxid=ncbi$ncbi_taxid[m],
  ncbi_host_name=ncbi$ncbi_host_name[m],
  ncbi_host_common_name=ncbi$ncbi_host_common_name[m],
  ncbi_host_taxid=ncbi$ncbi_host_taxid[m],
  ncbi_metadata_source=ncbi$metadata_source[m],
  stringsAsFactors=FALSE
)

stopifnot(nrow(output)==536)
stopifnot(all(output$fasta_match=="TRUE"))
stopifnot(!any(is.na(output$ncbi_taxid) | output$ncbi_taxid==""))

write.csv(
  output,
  "data/metadata/original_virus_ncbi_metadata.csv",
  row.names=FALSE,
  na=""
)

cat("Created original_virus_ncbi_metadata.csv\n\n")
cat("Rows:", nrow(output), "\n")
cat("Unique accessions:", length(unique(output$genbank_accession)), "\n")
cat("Unique NCBI taxids:", length(unique(output$ncbi_taxid)), "\n\n")

cat("Metadata sources:\n")
print(table(output$ncbi_metadata_source))

cat("\nOriginal and current names that differ:\n")
different<-tolower(trimws(output$virus_name))!=
  tolower(trimws(output$ncbi_virus_name))

print(
  head(
    output[different, c(
      "virus_name",
      "genbank_accession",
      "ncbi_virus_name",
      "ncbi_taxid"
    )],
    25
  ),
  row.names=FALSE
)
