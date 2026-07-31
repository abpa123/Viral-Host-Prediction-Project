d<-read.csv(
  "data/original/BabayanEtAl_VirusData.csv",
  check.names=FALSE,
  stringsAsFactors=FALSE
)

fasta.lines<-readLines("sequences/original/BabayanEtAl_sequences.fasta")
fasta.headers<-sub("^>", "", fasta.lines[grepl("^>", fasta.lines)])

reservoir<-trimws(d[["Reservoir"]])
known<-!is.na(reservoir) & reservoir!="" & reservoir!="Orphan"

host.counts<-table(reservoir[known])
primary.classes<-names(host.counts[host.counts>=15])

role<-rep("rare_host_prediction", nrow(d))
role[reservoir %in% primary.classes]<-"primary_training"
role[reservoir=="Orphan" & !is.na(reservoir)]<-"orphan_prediction"
role[is.na(reservoir) | reservoir==""]<-"missing_label"

inventory<-data.frame(
  original_row=seq_len(nrow(d)),
  virus_name=d[["Virus name"]],
  genbank_accession=d[["Genbank accession"]],
  accession_without_version=sub("\\..*$", "", d[["Genbank accession"]]),
  viral_group=d[["Viral group"]],
  reservoir=reservoir,
  original_model_role=role,
  fasta_match=d[["Genbank accession"]] %in% fasta.headers,
  stringsAsFactors=FALSE
)

stopifnot(nrow(inventory)==536)
stopifnot(all(inventory$fasta_match))

write.csv(
  inventory,
  "data/metadata/original_virus_inventory.csv",
  row.names=FALSE,
  na=""
)

cat("Created original_virus_inventory.csv\n")
print(table(inventory$original_model_role))
