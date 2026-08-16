#!/usr/bin/env python3

import csv
import hashlib
import re
import unicodedata
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
INVENTORY = PROJECT / "data/metadata/original/original_virus_inventory.csv"
NCBI = PROJECT / "data/metadata/original/original_virus_ncbi_metadata.csv"
TAXONOMY = PROJECT / "data/metadata/taxonomy/final_original_virus_taxonomy.csv"
RAW = PROJECT / "data/raw"
SOURCE_ARCHIVE = RAW / "Mollentze_Streicker_2020_Zoonotic_Reservoirs.zip"
SOURCE_URL = (
    "https://zenodo.org/api/records/3516613/files/"
    "Mollentze_Streicker_2020_Zoonotic_Reservoirs.zip/content"
)
SOURCE_SHA256 = "ace054958fc18b716ff61e67b7415544e2bd19616204b8a5593700eca4b57939"
SOURCE_DATA = "Distribute/Data/Internal/VirusReservoirs.csv"
SOURCE_BIB = "Distribute/Data/Internal/VirusReservoirs_Citations.bib"
SOURCE_DOI = "10.5281/zenodo.3516613"
OUTPUT = PROJECT / "data/metadata/validation/original_reservoir_ground_truth_audit.csv"

FIELDS = """original_row virus_name genbank_accession viral_group babayan_reservoir
original_model_role current_ictv_species current_ictv_id current_family current_genus
taxonomy_status taxonomy_confidence ncbi_sample_host ncbi_sample_host_taxid
candidate_match_method candidate_source_name candidate_reservoir_taxon
candidate_babayan_class candidate_citation_keys candidate_dois candidate_pmids
candidate_urls candidate_source_dataset_doi evidence_screen_status
comparison_to_babayan review_priority literature_search_query audit_status
independently_supported_class review_confidence accepted_source_urls decision_reason
review_notes""".split()

DIRECT_CLASSES = {
    "Artiodactyl",
    "Carnivore",
    "Cetacean",
    "Diprotodontia",
    "Erinaceidae",
    "Fish",
    "Galloanserae",
    "Insect",
    "Lagomorph",
    "Macropod",
    "Neoaves",
    "Perissodactyla",
    "Plant",
    "Primate",
    "Pterobat",
    "Reptile",
    "Rodent",
    "Scandentia",
    "Soricomorph",
    "Vespbat",
}
CLASS_MAP = {value: value for value in DIRECT_CLASSES}
CLASS_MAP.update(
    {
        "Human": "Primate",
        "NonHumanPrimate": "Primate",
        "Galliformes": "Galloanserae",
        "Anseriformes": "Galloanserae",
    }
)
for bird_order in (
    "Passeriformes",
    "Charadriiformes",
    "Pelecaniformes",
    "Psittaciformes",
    "Columbiformes",
    "Suliformes",
    "Sphenisciformes",
):
    CLASS_MAP[bird_order] = "Neoaves"


def clean(value):
    return "" if value is None else str(value).strip()


def normalized(value):
    value = "".join(
        character
        for character in unicodedata.normalize("NFKD", clean(value))
        if not unicodedata.combining(character)
    ).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def joined(values):
    return "; ".join(sorted({clean(value) for value in values if clean(value)}))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def ensure_source():
    if SOURCE_ARCHIVE.is_file() and digest(SOURCE_ARCHIVE) == SOURCE_SHA256:
        return
    RAW.mkdir(parents=True, exist_ok=True)
    partial = SOURCE_ARCHIVE.with_suffix(".zip.part")
    urllib.request.urlretrieve(SOURCE_URL, partial)
    if digest(partial) != SOURCE_SHA256:
        partial.unlink(missing_ok=True)
        raise ValueError(
            "Downloaded reservoir evidence archive failed checksum validation"
        )
    partial.replace(SOURCE_ARCHIVE)


def archive_csv(archive, member):
    with archive.open(member) as handle:
        lines = (line.decode("utf-8-sig") for line in handle)
        return list(csv.DictReader(lines))


def citation_keys(value):
    return {
        item.strip()
        for item in re.split(r"[;,]", clean(value))
        if item.strip() not in {"", "NA", "?", "Babayan2018"}
    }


def bibliography(archive):
    text = archive.read(SOURCE_BIB).decode("utf-8-sig", errors="replace")
    records = {}
    for block in re.split(r"\n(?=@[A-Za-z]+\{)", text):
        match = re.match(r"@[A-Za-z]+\{([^,]+),", block.strip())
        if not match:
            continue
        fields = {}
        for field in ("doi", "pmid", "url"):
            found = re.search(
                rf"(?im)^\s*{field}\s*=\s*[{{\"]([^}}\"]+)[}}\"]\s*,?",
                block,
            )
            fields[field] = clean(found.group(1)) if found else ""
        records[match.group(1).strip()] = fields
    return records


def source_candidates(source_rows):
    candidates = defaultdict(list)
    for row in source_rows:
        keys = citation_keys(row.get("Reference_Reservoir"))
        mapped_class = CLASS_MAP.get(clean(row.get("Reservoir")), "")
        candidates[normalized(row.get("UniversalName"))].append(
            {
                "name": clean(row.get("UniversalName")),
                "reservoir": clean(row.get("Reservoir")),
                "mapped_class": mapped_class,
                "citations": keys,
            }
        )
    return candidates


def screen(original_label, matches, candidates):
    classes = {row["mapped_class"] for row in candidates}
    unresolved_priority = "2" if original_label in {"", "Orphan"} else "4"
    if not matches:
        return "no_exact_name_source_match", "not_assessed", unresolved_priority
    if not candidates:
        priority = "2" if original_label in {"", "Orphan"} else "3"
        return (
            "exact_name_match_without_independent_mappable_evidence",
            "not_assessed",
            priority,
        )
    if len(classes) > 1:
        return "multiple_candidate_reservoir_classes", "ambiguous", "1"
    candidate = next(iter(classes))
    if original_label in {"", "Orphan"}:
        return "candidate_for_unlabeled_or_orphan_record", "new_candidate", "1"
    if candidate == original_label:
        return "candidate_supports_babayan_label", "agrees", "2"
    return "candidate_conflicts_with_babayan_label", "differs", "1"


def build_rows(inventory, ncbi_rows, taxonomy_rows, candidates, references):
    ncbi = {row["original_row"]: row for row in ncbi_rows}
    taxonomy = {row["original_row"]: row for row in taxonomy_rows}
    output = []
    for original in inventory:
        row_id = original["original_row"]
        current = taxonomy[row_id]
        sample = ncbi[row_id]
        matches = candidates.get(normalized(original["virus_name"]), [])
        evidence = [row for row in matches if row["citations"] and row["mapped_class"]]
        status, comparison, priority = screen(original["reservoir"], matches, evidence)
        keys = {key for row in evidence for key in row["citations"]}
        citations = [references.get(key, {}) for key in keys]
        output.append(
            {
                "original_row": row_id,
                "virus_name": original["virus_name"],
                "genbank_accession": original["genbank_accession"],
                "viral_group": original["viral_group"],
                "babayan_reservoir": original["reservoir"],
                "original_model_role": original["original_model_role"],
                "current_ictv_species": current["modern_ictv_species"],
                "current_ictv_id": current["modern_ictv_id"],
                "current_family": current["modern_ictv_family"],
                "current_genus": current["modern_ictv_genus"],
                "taxonomy_status": current["status"],
                "taxonomy_confidence": current["confidence"],
                "ncbi_sample_host": sample["ncbi_host_name"],
                "ncbi_sample_host_taxid": sample["ncbi_host_taxid"],
                "candidate_match_method": (
                    "exact_historical_virus_name" if matches else ""
                ),
                "candidate_source_name": joined(row["name"] for row in matches),
                "candidate_reservoir_taxon": joined(
                    row["reservoir"] for row in matches
                ),
                "candidate_babayan_class": joined(
                    row["mapped_class"] for row in evidence
                ),
                "candidate_citation_keys": joined(keys),
                "candidate_dois": joined(item.get("doi") for item in citations),
                "candidate_pmids": joined(item.get("pmid") for item in citations),
                "candidate_urls": joined(item.get("url") for item in citations),
                "candidate_source_dataset_doi": SOURCE_DOI if matches else "",
                "evidence_screen_status": status,
                "comparison_to_babayan": comparison,
                "review_priority": priority,
                "literature_search_query": (
                    f'"{original["virus_name"]}" natural reservoir maintenance host'
                ),
                "audit_status": "pending_primary_source_review",
                "independently_supported_class": "",
                "review_confidence": "",
                "accepted_source_urls": "",
                "decision_reason": "",
                "review_notes": "",
            }
        )
    return output


def validate(rows):
    if len(rows) != 536:
        raise ValueError(f"Expected 536 audit rows, found {len(rows)}")
    if len({row["original_row"] for row in rows}) != 536:
        raise ValueError("Original row identifiers are not unique")
    if any(row["audit_status"] != "pending_primary_source_review" for row in rows):
        raise ValueError("Candidate evidence was incorrectly accepted as ground truth")


def main():
    ensure_source()
    with zipfile.ZipFile(SOURCE_ARCHIVE) as archive:
        candidates = source_candidates(archive_csv(archive, SOURCE_DATA))
        references = bibliography(archive)
    rows = build_rows(
        read_csv(INVENTORY),
        read_csv(NCBI),
        read_csv(TAXONOMY),
        candidates,
        references,
    )
    validate(rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    counts = defaultdict(int)
    for row in rows:
        counts[row["evidence_screen_status"]] += 1
    print(f"Created {OUTPUT.relative_to(PROJECT)} with {len(rows)} records")
    for status in sorted(counts):
        print(f"  {status}: {counts[status]}")


if __name__ == "__main__":
    main()
