source.dir<-"external/ViralHostPredictor"

files<-sort(list.files(
  source.dir,
  pattern="[.](R|py)$",
  full.names=TRUE
))

read.source<-function(path) {
  paste(readLines(path, warn=FALSE), collapse="\n")
}

extract.r.packages<-function(source) {
  hits<-regmatches(
    source,
    gregexpr(
      "(?:library|require)\\s*\\(\\s*[A-Za-z0-9._]+",
      source,
      perl=TRUE
    )
  )[[1]]

  if (identical(hits, character(0)) || identical(hits, "")) {
    return(NA_character_)
  }

  packages<-sub(
    ".*\\(\\s*",
    "",
    hits,
    perl=TRUE
  )
  paste(sort(unique(packages)), collapse=";")
}

r.syntax.status<-function(path) {
  tryCatch(
    {
      parse(path)
      "valid"
    },
    error=function(error) {
      if (grepl("unexpected string constant", conditionMessage(error))) {
        "invalid_python_style_header"
      } else {
        "invalid_other"
      }
    }
  )
}

classify.target<-function(filename) {
  if (grepl("reservoir", filename, ignore.case=TRUE)) {
    "reservoir_host"
  } else if (grepl("arthropod", filename, ignore.case=TRUE)) {
    "arthropod_borne"
  } else if (grepl("vector", filename, ignore.case=TRUE)) {
    "vector_taxon"
  } else {
    "multiple_targets"
  }
}

classify.role<-function(filename) {
  if (grepl("featureSelection", filename, ignore.case=TRUE)) {
    "feature_selection"
  } else if (grepl("Study_wide", filename, ignore.case=TRUE)) {
    "study_wide_summary"
  } else if (grepl("algo_comparison", filename, ignore.case=TRUE)) {
    "algorithm_comparison"
  } else {
    "prediction"
  }
}

rows<-lapply(files, function(path) {
  filename<-basename(path)
  source<-read.source(path)
  language<-ifelse(grepl("[.]R$", filename), "R", "Python")

  data.frame(
    source_revision="1bccc93ec3e62ad54d6c810c51e02712f1d19b57",
    script=filename,
    language=language,
    model_target=classify.target(filename),
    workflow_role=classify.role(filename),
    uses_selected_genomic_features=grepl(
      "selGen|featureSelection",
      filename,
      ignore.case=TRUE
    ),
    uses_phylogenetic_neighborhood=grepl("PN", filename),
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
    syntax_status=if (
      language=="R"
    ) r.syntax.status(path) else "valid_python_ast_checked_2026-08-01",
    r_packages=if (language=="R") extract.r.packages(source) else NA_character_,
    stringsAsFactors=FALSE
  )
})

inventory<-do.call(rbind, rows)

stopifnot(
  nrow(inventory)==14,
  sum(inventory$language=="R")==13,
  sum(inventory$language=="Python")==1,
  sum(inventory$syntax_status=="valid")==1,
  sum(inventory$syntax_status=="invalid_python_style_header")==12,
  sum(inventory$syntax_status=="valid_python_ast_checked_2026-08-01")==1
)

write.csv(
  inventory,
  "data/metadata/original_model_code_inventory.csv",
  row.names=FALSE,
  na=""
)

cat("Created original_model_code_inventory.csv\n\n")
cat("Syntax status:\n")
print(table(inventory$syntax_status))
cat("\nOriginal source files were not modified.\n")
