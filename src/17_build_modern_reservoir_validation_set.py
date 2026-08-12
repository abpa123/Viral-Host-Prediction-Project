#!/usr/bin/env python3
"""Build independently supported modern reservoir labels with explicit leakage flags."""

import csv
import gzip
import hashlib
import io
import re
import sys
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path

from openpyxl import load_workbook


PROJECT = Path(__file__).resolve().parents[1]
PREDICTIONS = (
    PROJECT
    / "results/modern_reservoir_model/modern_reservoir_predictions_consensus.csv"
)
MANIFEST = PROJECT / "data/metadata/modern/modern_vertebrate_accession_manifest.csv"
ORIGINAL_FINAL = PROJECT / "data/metadata/taxonomy/final_original_virus_taxonomy.csv"
ORIGINAL_CROSSWALK = (
    PROJECT / "data/metadata/taxonomy/original_to_current_ictv_crosswalk_reconciled.csv"
)
ICTV_DATABASE = PROJECT / "data/raw/ICTVdatabase"
ICTV_NODES = ICTV_DATABASE / "data/taxonomy_node_export.utf8.txt"
ICTV_LINKS = ICTV_DATABASE / "data/taxonomy_node_merge_split.utf8.txt"
CURRENT_VMR = PROJECT / "data/raw/VMR_MSL41.v1.20260729.xlsx"

RAW = PROJECT / "data/raw"
RESERVOIR_ARCHIVE = RAW / "Mollentze_Streicker_2020_Zoonotic_Reservoirs.zip"
RESERVOIR_URL = "https://zenodo.org/api/records/3516613/files/Mollentze_Streicker_2020_Zoonotic_Reservoirs.zip/content"
RESERVOIR_SHA256 = "ace054958fc18b716ff61e67b7415544e2bd19616204b8a5593700eca4b57939"
RESERVOIR_MEMBER = "Distribute/Data/Internal/VirusReservoirs.csv"
RESERVOIR_DOI = "10.5281/zenodo.3516613"
RESERVOIR_LICENSE = "CC-BY-4.0"

VIRION = RAW / "virion_2025-12-12.csv.gz"
VIRION_URL = "https://zenodo.org/api/records/17913990/files/virion.csv.gz/content"
VIRION_MD5 = "8b1f2fd1d957f8354d51b0a9660be1d3"
VIRION_DOI = "10.5281/zenodo.17913990"
VIRION_LICENSE = "ODbL-1.0"

OUTDIR = PROJECT / "data/metadata/validation"
VALIDATION = OUTDIR / "modern_reservoir_validation_set.csv"
EVIDENCE = OUTDIR / "modern_reservoir_validation_evidence_audit.csv"
VIRION_CANDIDATES = OUTDIR / "modern_reservoir_validation_virion_candidates.csv"

MODEL_CLASSES = {
    "Artiodactyl",
    "Carnivore",
    "Fish",
    "Galloanserae",
    "Insect",
    "Neoaves",
    "Plant",
    "Primate",
    "Pterobat",
    "Rodent",
    "Vespbat",
}
RESERVOIR_CLASS_MAP = {
    **{value: value for value in MODEL_CLASSES},
    "Human": "Primate",
    "NonHumanPrimate": "Primate",
    "Galliformes": "Galloanserae",
    "Anseriformes": "Galloanserae",
    **{
        order: "Neoaves"
        for order in (
            "Passeriformes",
            "Charadriiformes",
            "Pelecaniformes",
            "Psittaciformes",
            "Columbiformes",
            "Suliformes",
            "Sphenisciformes",
        )
    },
}
ORDER_CLASS_MAP = {
    "artiodactyla": "Artiodactyl",
    "cetartiodactyla": "Artiodactyl",
    "carnivora": "Carnivore",
    "primates": "Primate",
    "rodentia": "Rodent",
    "galliformes": "Galloanserae",
    "anseriformes": "Galloanserae",
    **{
        order.lower(): "Neoaves"
        for order in (
            "Passeriformes",
            "Charadriiformes",
            "Pelecaniformes",
            "Psittaciformes",
            "Columbiformes",
            "Suliformes",
            "Sphenisciformes",
            "Accipitriformes",
            "Strigiformes",
            "Gruiformes",
            "Falconiformes",
            "Coraciiformes",
            "Piciformes",
            "Procellariiformes",
            "Cuculiformes",
        )
    },
}

VALIDATION_FIELDS = """ictv_id ictv_species family genus virus_name selected_accessions
consensus_reservoir consensus_runs total_runs run_agreement validation_status documented_reservoir
host_taxon mapped_babayan_class evidence_type source_database source_dataset_doi source_license
citation_identifiers source_record_identifiers confidence taxonomy_mapping_method decision_reason
training_exact_species_overlap training_accession_overlap training_exact_name_overlap
training_species_overlap_any training_species_overlap_basis training_genus_overlap training_family_overlap
eligible_exact_species_holdout eligible_genus_holdout eligible_family_holdout""".split()
EVIDENCE_FIELDS = """source_row universal_name source_ictv_msl2018b_species source_reservoir
mapped_babayan_class independent_citation_identifiers current_ictv_ids modern_ictv_ids
taxonomy_mapping_status evidence_status evidence_reason source_dataset_doi""".split()
VIRION_FIELDS = """ictv_id ictv_species validation_status suggested_babayan_class host host_taxid
host_order detection_methods databases pmids references association_count match_methods review_status
review_reason source_dataset_doi source_license""".split()


def text(value):
    return "" if value is None else str(value).strip()


def normalized(value):
    value = "".join(
        c
        for c in unicodedata.normalize("NFKD", text(value))
        if not unicodedata.combining(c)
    ).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def accession_root(value):
    return text(value).upper().split(".", 1)[0]


def joined(values):
    return "; ".join(sorted({text(value) for value in values if text(value)}))


def truth(value):
    return text(value).lower() in {"1", "true", "yes"}


def read_csv(path, encoding="utf-8", **kwargs):
    with path.open(newline="", encoding=encoding) as handle:
        return list(csv.DictReader(handle, **kwargs))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path, algorithm):
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(url, path, algorithm, expected):
    if path.is_file() and digest(path, algorithm) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "ViralHostPredictionProject/1.0"}
    )
    with urllib.request.urlopen(request, timeout=300) as response, partial.open(
        "wb"
    ) as output:
        while block := response.read(1024 * 1024):
            output.write(block)
    if digest(partial, algorithm) != expected:
        raise ValueError(f"Checksum mismatch for {path.name}")
    partial.replace(path)


def clean_tsv(value):
    value = text(value)
    if value == r"\N":
        return ""
    if len(value) >= 2 and value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value.replace('""', '"')


def ictv_history():
    raw_nodes = read_csv(ICTV_NODES, delimiter="\t", quoting=csv.QUOTE_NONE)
    raw_links = read_csv(ICTV_LINKS, delimiter="\t", quoting=csv.QUOTE_NONE)
    release34, current, forward = defaultdict(list), set(), defaultdict(set)
    for raw in raw_nodes:
        row = {key: clean_tsv(value) for key, value in raw.items()}
        if (
            row.get("rank", "").lower() != "species"
            or row.get("is_hidden") != "0"
            or row.get("is_deleted") != "0"
        ):
            continue
        release = text(row.get("msl_release_num"))
        ictv_id = text(row.get("ictv_id"))
        if release == "34":
            release34[normalized(row.get("name"))].append(ictv_id)
        elif release == "41":
            current.add(ictv_id)
    for raw in raw_links:
        row = {key: clean_tsv(value) for key, value in raw.items()}
        if row.get("prev_ictv_id") and row.get("next_ictv_id"):
            forward[row["prev_ictv_id"]].add(row["next_ictv_id"])
    return release34, current, forward


def descendants(ids, current, forward):
    queue, seen, found = deque(ids), set(), set()
    while queue:
        ictv_id = queue.popleft()
        if ictv_id in seen:
            continue
        seen.add(ictv_id)
        if ictv_id in current:
            found.add(ictv_id)
        else:
            queue.extend(forward.get(ictv_id, set()) - seen)
    return {value if value.startswith("ICTV") else f"ICTV{value}" for value in found}


def independent_citations(value):
    citations = {
        part.strip().lstrip("\ufeff") for part in re.split(r"[;,]", text(value))
    }
    return citations - {"", "NA", "?", "Babayan2018"}


def reservoir_rows():
    with zipfile.ZipFile(RESERVOIR_ARCHIVE) as archive:
        content = archive.read(RESERVOIR_MEMBER).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(content)))


def current_vmr_taxonomy():
    workbook = load_workbook(CURRENT_VMR, read_only=True, data_only=True)
    values = workbook["VMR MSL41"].iter_rows(values_only=True)
    header = [text(value) for value in next(values)]
    columns = {name: index for index, name in enumerate(header)}
    result = {}
    for values_row in values:
        ictv_id = text(values_row[columns["ICTV_ID"]])
        species = text(values_row[columns["Species"]])
        if ictv_id and species and ictv_id not in result:
            result[ictv_id] = {
                "ictv_species": species,
                "family": text(values_row[columns["Family"]]),
                "genus": text(values_row[columns["Genus"]]),
            }
    workbook.close()
    return result


def build_source_evidence(modern_ids):
    release34, current, forward = ictv_history()
    accepted, audit = defaultdict(list), []
    for source_row, row in enumerate(reservoir_rows(), 2):
        old_name = text(row.get("SppName_ICTV_MSL2018b"))
        historical_ids = (
            release34.get(normalized(old_name), [])
            if old_name not in {"", "NA", "?"}
            else []
        )
        current_ids = descendants(historical_ids, current, forward)
        matched_modern = current_ids & modern_ids
        citations = independent_citations(row.get("Reference_Reservoir"))
        reservoir = text(row.get("Reservoir"))
        mapped_class = RESERVOIR_CLASS_MAP.get(reservoir, "")
        if not old_name or old_name in {"NA", "?"}:
            taxonomy_status = "missing_2018b_species"
        elif not historical_ids:
            taxonomy_status = "no_exact_msl34_species"
        elif not current_ids:
            taxonomy_status = "no_current_descendant"
        elif len(current_ids) > 1:
            taxonomy_status = "ambiguous_current_split"
        else:
            taxonomy_status = "unique_exact_lineage"
        if not matched_modern:
            evidence_status, reason = (
                "not_in_modern_prediction_set",
                "No unique current descendant is among the 1,011 predictions",
            )
        elif len(current_ids) != 1:
            evidence_status, reason = "rejected", taxonomy_status
        elif not citations:
            evidence_status, reason = (
                "rejected",
                "No reservoir citation independent of Babayan2018",
            )
        elif not mapped_class:
            evidence_status, reason = (
                "rejected",
                "Reservoir is missing, ambiguous, unsplit Chiroptera, or outside the model target classes",
            )
        else:
            evidence_status, reason = (
                "eligible_evidence",
                "Independent curated reservoir-maintenance evidence",
            )
            accepted[next(iter(matched_modern))].append(
                {
                    "source_row": source_row,
                    "reservoir": reservoir,
                    "mapped_class": mapped_class,
                    "citations": citations,
                    "old_name": old_name,
                }
            )
        if matched_modern or evidence_status == "eligible_evidence":
            audit.append(
                {
                    "source_row": source_row,
                    "universal_name": text(row.get("UniversalName")),
                    "source_ictv_msl2018b_species": old_name,
                    "source_reservoir": reservoir,
                    "mapped_babayan_class": mapped_class,
                    "independent_citation_identifiers": joined(citations),
                    "current_ictv_ids": joined(current_ids),
                    "modern_ictv_ids": joined(matched_modern),
                    "taxonomy_mapping_status": taxonomy_status,
                    "evidence_status": evidence_status,
                    "evidence_reason": reason,
                    "source_dataset_doi": RESERVOIR_DOI,
                }
            )
    return accepted, audit


def training_overlap(final_rows, crosswalk_rows):
    primary_rows = {
        row["original_row"]
        for row in final_rows
        if row["original_model_role"] == "primary_training"
    }
    exact_ids = {
        row["modern_ictv_id"]
        for row in final_rows
        if row["original_row"] in primary_rows and row["status"] == "confident_mapped"
    }
    accessions, names, genera, families = set(), set(), set(), set()
    for row in crosswalk_rows:
        if row["original_row"] not in primary_rows:
            continue
        accessions.add(accession_root(row.get("genbank_accession")))
        names.update(
            normalized(row.get(field))
            for field in ("virus_name", "ncbi_virus_name", "ncbi_species_name")
        )
        genera.add(text(row.get("ncbi_genus_name")))
        families.add(text(row.get("ncbi_family_name")))
    for row in final_rows:
        if row["original_row"] in primary_rows:
            genera.add(text(row.get("modern_ictv_genus")))
            families.add(text(row.get("modern_ictv_family")))
    return exact_ids, accessions - {""}, names - {""}, genera - {""}, families - {""}


def build_validation(predictions, evidence_by_id, manifest_rows, training):
    manifest = defaultdict(list)
    for row in manifest_rows:
        if row.get("validation_status") == "included":
            manifest[row["ictv_id"]].append(row)
    (
        exact_ids,
        training_accessions,
        training_names,
        training_genera,
        training_families,
    ) = training
    output = []
    for prediction in predictions:
        ictv_id = prediction["ictv_id"]
        evidence = evidence_by_id.get(ictv_id, [])
        classes = {row["mapped_class"] for row in evidence}
        citations = {value for row in evidence for value in row["citations"]}
        source_rows = {f"VirusReservoirs.csv:{row['source_row']}" for row in evidence}
        reservoirs = {row["reservoir"] for row in evidence}
        if len(classes) == 1:
            status, label = "accepted", next(iter(classes))
            reason = "Unique Babayan class from independently cited curated reservoir-maintenance evidence"
            confidence = "high" if len(citations) >= 2 else "moderate"
        elif len(classes) > 1:
            status, label, confidence = "rejected_ambiguous", "", ""
            reason = "Independent evidence supports multiple Babayan reservoir classes"
        else:
            status, label, confidence = "unresolved", "", ""
            reason = "No qualifying independent reservoir-maintenance evidence"
        modern_accessions = {
            accession_root(value)
            for row in manifest[ictv_id]
            for value in (row.get("accession"), row.get("ncbi_accession_version"))
            if value
        }
        modern_names = {
            normalized(prediction.get("ictv_species")),
            normalized(prediction.get("virus_name")),
        } - {""}
        id_overlap = ictv_id in exact_ids
        accession_overlap = bool(modern_accessions & training_accessions)
        name_overlap = bool(modern_names & training_names)
        overlap_basis = []
        if id_overlap:
            overlap_basis.append("current_ictv_species")
        if accession_overlap:
            overlap_basis.append("genbank_accession")
        if name_overlap:
            overlap_basis.append("exact_normalized_name")
        species_overlap = bool(overlap_basis)
        genus_overlap = prediction["genus"] in training_genera
        family_overlap = prediction["family"] in training_families
        output.append(
            {
                **{
                    field: prediction.get(field, "") for field in VALIDATION_FIELDS[:10]
                },
                "validation_status": status,
                "documented_reservoir": joined(reservoirs),
                "host_taxon": joined(reservoirs),
                "mapped_babayan_class": label,
                "evidence_type": (
                    "curated_literature_reservoir_maintenance" if evidence else ""
                ),
                "source_database": "Mollentze_Streicker_2020" if evidence else "",
                "source_dataset_doi": RESERVOIR_DOI if evidence else "",
                "source_license": RESERVOIR_LICENSE if evidence else "",
                "citation_identifiers": joined(citations),
                "source_record_identifiers": joined(source_rows),
                "confidence": confidence,
                "taxonomy_mapping_method": (
                    "ictv_msl34_exact_name_lineage_to_msl41" if evidence else ""
                ),
                "decision_reason": reason,
                "training_exact_species_overlap": str(id_overlap).lower(),
                "training_accession_overlap": str(accession_overlap).lower(),
                "training_exact_name_overlap": str(name_overlap).lower(),
                "training_species_overlap_any": str(species_overlap).lower(),
                "training_species_overlap_basis": joined(overlap_basis),
                "training_genus_overlap": str(genus_overlap).lower(),
                "training_family_overlap": str(family_overlap).lower(),
                "eligible_exact_species_holdout": str(
                    status == "accepted" and not species_overlap
                ).lower(),
                "eligible_genus_holdout": str(
                    status == "accepted" and not species_overlap and not genus_overlap
                ).lower(),
                "eligible_family_holdout": str(
                    status == "accepted" and not species_overlap and not family_overlap
                ).lower(),
            }
        )
    return output


def virion_candidates(predictions, manifest_rows, validation):
    modern_ids = {row["ictv_id"] for row in predictions}
    accession_map, taxid_map = defaultdict(set), defaultdict(set)
    for row in manifest_rows:
        if (
            row["ictv_id"] not in modern_ids
            or row.get("validation_status") != "included"
        ):
            continue
        accession_map[accession_root(row.get("accession"))].add(row["ictv_id"])
        if text(row.get("ncbi_taxid")):
            taxid_map[text(row["ncbi_taxid"])].add(row["ictv_id"])
    prediction_by_id = {row["ictv_id"]: row for row in predictions}
    status_by_id = {row["ictv_id"]: row["validation_status"] for row in validation}
    groups = defaultdict(lambda: defaultdict(set))
    counts = Counter()
    csv.field_size_limit(sys.maxsize)
    with gzip.open(VIRION, "rt", newline="", encoding="latin-1") as handle:
        for row in csv.DictReader(handle):
            if (
                row["Database"] == "GenBank"
                or row["DetectionMethod"]
                not in {"Isolation/Observation", "PCR/Sequencing"}
                or truth(row["HostFlagID"])
            ):
                continue
            matches, methods = set(), []
            root = accession_root(row.get("NCBIAccession"))
            if root and root in accession_map:
                matches |= accession_map[root]
                methods.append("exact_accession")
            taxid = text(row.get("VirusTaxID"))
            if taxid and taxid in taxid_map:
                matches |= taxid_map[taxid]
                methods.append("exact_virus_taxid")
            if len(matches) != 1:
                continue
            ictv_id = next(iter(matches))
            key = (
                ictv_id,
                text(row.get("HostTaxID")),
                normalized(row.get("HostOrder")),
                text(row.get("DetectionMethod")),
            )
            counts[key] += 1
            group = groups[key]
            for field, value in (
                ("hosts", row.get("Host") or row.get("HostOriginal")),
                ("orders", row.get("HostOrder")),
                ("databases", row.get("Database")),
                ("pmids", row.get("PMID")),
                ("references", row.get("ReferenceText")),
                ("methods", methods),
            ):
                if isinstance(value, list):
                    group[field].update(value)
                elif text(value):
                    group[field].add(text(value))
    output = []
    for key, values in groups.items():
        ictv_id, host_taxid, order, detection = key
        prediction = prediction_by_id[ictv_id]
        output.append(
            {
                "ictv_id": ictv_id,
                "ictv_species": prediction["ictv_species"],
                "validation_status": status_by_id[ictv_id],
                "suggested_babayan_class": ORDER_CLASS_MAP.get(order, ""),
                "host": joined(values["hosts"]),
                "host_taxid": host_taxid,
                "host_order": joined(values["orders"]),
                "detection_methods": detection,
                "databases": joined(values["databases"]),
                "pmids": joined(values["pmids"]),
                "references": joined(values["references"]),
                "association_count": counts[key],
                "match_methods": joined(values["methods"]),
                "review_status": "manual_review",
                "review_reason": "Detection supports host association, not reservoir maintenance",
                "source_dataset_doi": VIRION_DOI,
                "source_license": VIRION_LICENSE,
            }
        )
    return sorted(
        output,
        key=lambda row: (
            row["ictv_species"],
            row["host_order"],
            row["host_taxid"],
            row["detection_methods"],
        ),
    )


def main():
    required = [
        PREDICTIONS,
        MANIFEST,
        ORIGINAL_FINAL,
        ORIGINAL_CROSSWALK,
        ICTV_NODES,
        ICTV_LINKS,
        CURRENT_VMR,
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))
    download(RESERVOIR_URL, RESERVOIR_ARCHIVE, "sha256", RESERVOIR_SHA256)
    download(VIRION_URL, VIRION, "md5", VIRION_MD5)
    predictions, manifest_rows = read_csv(PREDICTIONS), read_csv(MANIFEST)
    if len(predictions) != 1011 or len({row["ictv_id"] for row in predictions}) != 1011:
        raise ValueError("Expected 1,011 unique modern predictions")
    current = current_vmr_taxonomy()
    if any(row["ictv_id"] not in current for row in predictions):
        raise ValueError("A modern prediction is absent from the frozen current VMR")

    evidence_by_id, audit = build_source_evidence(
        {row["ictv_id"] for row in predictions}
    )
    training = training_overlap(read_csv(ORIGINAL_FINAL), read_csv(ORIGINAL_CROSSWALK))
    validation = build_validation(predictions, evidence_by_id, manifest_rows, training)
    candidates = virion_candidates(predictions, manifest_rows, validation)
    write_csv(VALIDATION, VALIDATION_FIELDS, validation)
    write_csv(EVIDENCE, EVIDENCE_FIELDS, audit)
    write_csv(VIRION_CANDIDATES, VIRION_FIELDS, candidates)

    counts = Counter(row["validation_status"] for row in validation)
    exact = sum(truth(row["eligible_exact_species_holdout"]) for row in validation)
    genus = sum(truth(row["eligible_genus_holdout"]) for row in validation)
    family = sum(truth(row["eligible_family_holdout"]) for row in validation)
    print(
        f"Accepted {counts['accepted']} independently supported labels from {len(validation)} modern species"
    )
    print(
        f"Primary exact-species holdout: {exact} species; genus holdout: {genus}; family holdout: {family}"
    )
    print(
        f"VIRION manual-review candidates: {len(candidates)} (none automatically accepted)"
    )
    for path in (VALIDATION, EVIDENCE, VIRION_CANDIDATES):
        print(f"Created {path.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
