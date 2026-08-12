#!/usr/bin/env python3
"""Finalize all exact, family-consistent ICTV mappings for the original viruses."""

import argparse
import csv
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path

from openpyxl import load_workbook


TAXONOMY_DIR = Path("data/metadata/taxonomy")
RAW = Path("data/raw")
ICTV_DATABASE = RAW / "ICTVdatabase"
HISTORICAL_VMR_DIR = RAW / "historical_vmr"
CURRENT_VMR = RAW / "VMR_MSL41.v1.20260729.xlsx"
INPUTS = {
    "crosswalk": TAXONOMY_DIR / "original_to_current_ictv_crosswalk_reconciled.csv",
    "queue": TAXONOMY_DIR / "remaining_ictv_reconciliation_queue.csv",
    "aliases": TAXONOMY_DIR / "unresolved_ncbi_taxonomy_alias_audit.csv",
    "decisions": TAXONOMY_DIR / "taxonomy_reconciliation_decisions.csv",
    "vmr": CURRENT_VMR,
}
OUTPUTS = {
    "mapping": TAXONOMY_DIR / "final_original_virus_taxonomy.csv",
    "review": TAXONOMY_DIR / "final_original_virus_taxonomy_manual_review.csv",
    "stages": TAXONOMY_DIR / "final_taxonomy_stage_counts.csv",
    "audit": TAXONOMY_DIR / "final_taxonomy_exact_evidence_audit.csv",
}
ICTV_NODES = ICTV_DATABASE / "data/taxonomy_node_export.utf8.txt"
ICTV_LINKS = ICTV_DATABASE / "data/taxonomy_node_merge_split.utf8.txt"

ACCESSION_RE = re.compile(
    r"(?<![A-Z0-9_])(?:[A-Z]{1,4}_?[0-9]{5,9})(?:\.[0-9]+)?(?![A-Z0-9_])"
)
MSL_RE = re.compile(r"MSL(\d+)", re.I)
TAXONOMY_COLUMNS = "Realm Subrealm Kingdom Subkingdom Phylum Subphylum Class Subclass Order Suborder Family Subfamily Genus Subgenus Species ICTV_ID".split()
FINAL_FIELDS = """original_row virus_name genbank_accession viral_group reservoir original_model_role
modern_ictv_family modern_ictv_genus modern_ictv_species modern_ictv_id match_method confidence
status evidence_source evidence_value current_vmr_release ictv_database_commit""".split()
REVIEW_FIELDS = """review_priority original_row virus_name genbank_accession original_model_role viral_group reservoir
ncbi_species_taxid ncbi_species_name ncbi_family_name ncbi_genus_name evidence_class evidence_flags
refseq_derived_accession ncbi_aliases final_exact_evidence_status final_candidate_species
final_candidate_ictv_ids final_candidate_families recommended_next_action""".split()
AUDIT_FIELDS = """original_row virus_name genbank_accession query_source query_value source_type source_file
matched_field historical_msl_release historical_species historical_ictv_ids candidate_current_species
candidate_current_ictv_ids candidate_current_families evidence_status""".split()


def text(value):
    return "" if value is None else str(value).strip()


def normalized(value):
    value = "".join(
        char
        for char in unicodedata.normalize("NFKD", text(value))
        if not unicodedata.combining(char)
    ).lower()
    value = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", value).replace("&", " and ")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value).split())


def accession(value):
    return text(value).upper().split(".", 1)[0]


def accessions(value):
    return sorted(
        {
            accession(match.group())
            for match in ACCESSION_RE.finditer(text(value).upper())
        }
    )


def names(value):
    return [
        part.strip() for part in re.split(r"\s*;\s*|\r?\n", text(value)) if part.strip()
    ]


def joined(values):
    return "; ".join(sorted({text(value) for value in values if text(value)}))


def read_csv(path, **kwargs):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, **kwargs))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def worksheet_rows(path, sheet=None):
    workbook = load_workbook(path, read_only=True, data_only=True)
    worksheet = workbook[sheet] if sheet else workbook[workbook.sheetnames[0]]
    values = worksheet.iter_rows(values_only=True)
    try:
        header = list(map(text, next(values)))
    except StopIteration:
        workbook.close()
        return []
    rows = [
        {
            header[i]: text(value)
            for i, value in enumerate(row)
            if i < len(header) and header[i]
        }
        for row in values
    ]
    workbook.close()
    return rows


def fill_species_groups(rows):
    if not rows:
        return
    sort_field = next(
        (
            field
            for field in ("Species Sort", "Species sort", "Sort")
            if field in rows[0]
        ),
        None,
    )
    if not sort_field:
        return
    groups = defaultdict(list)
    for row in rows:
        if text(row.get(sort_field)):
            groups[text(row[sort_field])].append(row)
    for group in groups.values():
        for field in TAXONOMY_COLUMNS:
            value = next(
                (text(row.get(field)) for row in group if text(row.get(field))), ""
            )
            if value:
                for row in group:
                    row[field] = text(row.get(field)) or value


def build_current_vmr(path):
    rows = worksheet_rows(path, "VMR MSL41")
    if not rows:
        raise ValueError("Current VMR is empty")
    fill_species_groups(rows)
    species, by_accession, by_species, by_virus = (
        {},
        defaultdict(set),
        defaultdict(set),
        defaultdict(set),
    )
    for row in rows:
        ictv_id, species_name = text(row.get("ICTV_ID")), text(row.get("Species"))
        if not ictv_id or not species_name:
            continue
        candidate = {
            "ictv_id": ictv_id,
            "species": species_name,
            "family": text(row.get("Family")),
            "genus": text(row.get("Genus")),
            "exemplar": text(row.get("Exemplar or additional isolate")),
        }
        if ictv_id not in species or candidate["exemplar"] == "E":
            species[ictv_id] = candidate
        by_species[normalized(species_name)].add(ictv_id)
        for value in names(row.get("Virus name(s)")):
            by_virus[normalized(value)].add(ictv_id)
        for value in accessions(row.get("Virus GENBANK accession")):
            by_accession[value].add(ictv_id)
    return species, by_accession, by_species, by_virus


def clean_tsv(value):
    value = text(value)
    if value == r"\N":
        return ""
    if value.startswith('"') and value.endswith('"'):
        value = value[1:-1]
    return value.replace('""', '"')


def build_history():
    nodes = read_csv(ICTV_NODES, delimiter="\t", quoting=csv.QUOTE_NONE)
    links = read_csv(ICTV_LINKS, delimiter="\t", quoting=csv.QUOTE_NONE)
    history, current, forward = defaultdict(list), {}, defaultdict(set)
    for raw in nodes:
        node = {key: clean_tsv(value) for key, value in raw.items()}
        if (
            node.get("rank", "").lower() != "species"
            or node.get("is_hidden") != "0"
            or node.get("is_deleted") != "0"
        ):
            continue
        try:
            release = int(node.get("msl_release_num", ""))
        except ValueError:
            continue
        lineage = [part.strip() for part in node.get("lineage", "").split(";")]
        node["family"] = next(
            (part for part in lineage if part.lower().endswith("viridae")), ""
        )
        node["normalized_name"] = normalized(node.get("name"))
        if release == 41:
            current[node.get("ictv_id", "")] = node
        elif release < 41 and node["normalized_name"]:
            history[release, node["normalized_name"]].append(node)
    for raw in links:
        link = {key: clean_tsv(value) for key, value in raw.items()}
        if link.get("prev_ictv_id") and link.get("next_ictv_id"):
            forward[link["prev_ictv_id"]].add(link["next_ictv_id"])
    return history, current, forward


def descendants(ids, current, forward):
    pending, seen, found = deque(filter(None, map(text, ids))), set(), set()
    while pending:
        ictv_id = pending.popleft()
        if ictv_id in seen:
            continue
        seen.add(ictv_id)
        if ictv_id in current:
            found.add(ictv_id)
        else:
            pending.extend(forward.get(ictv_id, set()) - seen)
    return found


def make_queries(crosswalk, queue, aliases):
    accession_queries = [
        (source, value)
        for source, value in (
            ("original_accession", accession(crosswalk.get("genbank_accession"))),
            (
                "refseq_derived_accession",
                accession(queue.get("refseq_derived_accession")),
            ),
        )
        if value
    ]
    name_queries = [
        (source, text(crosswalk.get(field)))
        for source, field in (
            ("original_virus_name", "virus_name"),
            ("ncbi_virus_name", "ncbi_virus_name"),
            ("ncbi_species_name", "ncbi_species_name"),
        )
        if normalized(crosswalk.get(field))
    ]
    for alias_row in aliases.get(text(queue.get("ncbi_species_taxid")), []):
        value = text(alias_row.get("ncbi_alias"))
        if normalized(value):
            name_queries.append(
                (f"ncbi_{text(alias_row.get('ncbi_alias_type')) or 'alias'}", value)
            )
    return sorted(set(accession_queries)), sorted(set(name_queries))


def family_match(ids, expected_family, species):
    ids = {ictv_id for ictv_id in ids if ictv_id in species}
    families = {
        species[ictv_id]["family"] for ictv_id in ids if species[ictv_id]["family"]
    }
    return (
        ids
        if len(ids) == 1
        and text(expected_family)
        and families == {text(expected_family)}
        else set()
    ), families


def audit_row(
    crosswalk,
    source,
    value,
    source_type,
    source_file,
    field,
    release,
    historical_species,
    historical_ids,
    current_ids,
    species,
    status,
):
    current_ids = sorted(set(current_ids))
    return {
        "original_row": text(crosswalk.get("original_row")),
        "virus_name": text(crosswalk.get("virus_name")),
        "genbank_accession": text(crosswalk.get("genbank_accession")),
        "query_source": source,
        "query_value": value,
        "source_type": source_type,
        "source_file": source_file,
        "matched_field": field,
        "historical_msl_release": release,
        "historical_species": historical_species,
        "historical_ictv_ids": joined(historical_ids),
        "candidate_current_species": joined(
            species[i]["species"] for i in current_ids if i in species
        ),
        "candidate_current_ictv_ids": joined(current_ids),
        "candidate_current_families": joined(
            species[i]["family"] for i in current_ids if i in species
        ),
        "evidence_status": status,
    }


def current_review(crosswalk, queue, query_groups, species, indexes):
    accepted, audit = [], []
    expected_family = queue.get("ncbi_family_name")
    configurations = (
        (
            query_groups[0],
            "Virus GENBANK accession",
            lambda value: indexes[0].get(accession(value), set()),
        ),
        (
            query_groups[1],
            "Species or Virus name(s)",
            lambda value: indexes[1].get(normalized(value), set())
            | indexes[2].get(normalized(value), set()),
        ),
    )
    for queries, field, lookup in configurations:
        for source, value in queries:
            candidates = set(lookup(value))
            valid, _ = family_match(candidates, expected_family, species)
            status = (
                "unique_family_consistent"
                if valid
                else ("no_match" if not candidates else "ambiguous_or_family_conflict")
            )
            if valid:
                accepted.append(valid)
            audit.append(
                audit_row(
                    crosswalk,
                    source,
                    value,
                    "current_vmr",
                    CURRENT_VMR.name,
                    field,
                    "",
                    "",
                    [],
                    candidates,
                    species,
                    status,
                )
            )
    combined = set.union(*accepted) if accepted else set()
    if len(combined) != 1:
        for row in audit:
            if row["evidence_status"] == "unique_family_consistent":
                row["evidence_status"] = "conflicting_exact_evidence"
        return set(), audit
    return combined, audit


def classify_history(nodes, current_ids, expected_family, species):
    families = {text(node.get("family")) for node in nodes if text(node.get("family"))}
    if not nodes:
        return "historical_species_not_found", set()
    if not expected_family or families != {expected_family}:
        return "family_conflict", set()
    if not current_ids:
        return "no_current_descendant", set()
    valid, current_families = family_match(current_ids, expected_family, species)
    if valid:
        return "unique_family_consistent", valid
    if len(current_ids) > 1:
        return "ambiguous_current_species", set()
    if current_families and current_families != {expected_family}:
        return "family_conflict", set()
    return "current_species_missing_or_ambiguous_in_vmr", set()


def historical_review(unresolved, species, history, current, forward):
    accession_queries, name_queries = defaultdict(list), defaultdict(list)
    for crosswalk, queue, accessions_, names_ in unresolved:
        for source, value in accessions_:
            accession_queries[accession(value)].append((source, crosswalk, queue))
        for source, value in names_:
            name_queries[normalized(value)].append((source, value, crosswalk, queue))

    candidates_by_row, audit = defaultdict(set), []
    for path in sorted(HISTORICAL_VMR_DIR.glob("*.xlsx")):
        match = MSL_RE.search(path.name)
        if not match or (release := int(match.group(1))) >= 41:
            continue
        rows = worksheet_rows(path)
        if not rows or "Species" not in rows[0]:
            continue
        fill_species_groups(rows)
        # Workbook header order makes the evidence audit reproducible.
        fields = list(rows[0])
        accession_field = next(
            (field for field in fields if "genbank accession" in field.lower()), ""
        )
        if not accession_field:
            continue
        name_fields = [
            field
            for field in fields
            if field == "Species"
            or re.search(
                r"virus\s+name\s*\(s\)|abbreviation|isolate designation", field, re.I
            )
        ]

        for row in rows:
            historical_species = text(row.get("Species"))
            if not historical_species:
                continue
            nodes = history.get((release, normalized(historical_species)), [])
            historical_ids = {
                text(node.get("ictv_id")) for node in nodes if text(node.get("ictv_id"))
            }
            current_ids = {
                value if value.startswith("ICTV") else f"ICTV{value}"
                for value in descendants(historical_ids, current, forward)
            }
            hits = [
                (source, value, crosswalk, queue, accession_field)
                for value in accessions(row.get(accession_field))
                for source, crosswalk, queue in accession_queries.get(value, [])
            ]
            hits += [
                (source, query, crosswalk, queue, field)
                for field in name_fields
                for value in names(row.get(field))
                for source, query, crosswalk, queue in name_queries.get(
                    normalized(value), []
                )
                if normalized(value)
            ]
            for source, query, crosswalk, queue, field in hits:
                status, valid = classify_history(
                    nodes, current_ids, text(queue.get("ncbi_family_name")), species
                )
                original_row = text(crosswalk.get("original_row"))
                candidates_by_row[original_row].update(valid)
                audit.append(
                    audit_row(
                        crosswalk,
                        source,
                        query,
                        "historical_vmr",
                        path.name,
                        field,
                        str(release),
                        historical_species,
                        historical_ids,
                        current_ids,
                        species,
                        status,
                    )
                )

    for row in audit:
        if (
            row["evidence_status"] == "unique_family_consistent"
            and len(candidates_by_row[row["original_row"]]) != 1
        ):
            row["evidence_status"] = "conflicting_exact_evidence"
    return {
        key: value for key, value in candidates_by_row.items() if len(value) == 1
    }, audit


def final_row(
    source,
    mapping,
    method,
    confidence,
    status,
    evidence_source,
    evidence_value,
    release,
    commit,
):
    mapping = mapping or {}
    return {
        **{field: text(source.get(field)) for field in FINAL_FIELDS[:6]},
        "modern_ictv_family": text(mapping.get("family")),
        "modern_ictv_genus": text(mapping.get("genus")),
        "modern_ictv_species": text(mapping.get("species")),
        "modern_ictv_id": text(mapping.get("ictv_id")),
        "match_method": method,
        "confidence": confidence,
        "status": status,
        "evidence_source": evidence_source,
        "evidence_value": evidence_value,
        "current_vmr_release": release,
        "ictv_database_commit": commit,
    }


def validate_inputs(crosswalk, queue, decisions, vmr):
    if len(crosswalk) != 536 or len({row["original_row"] for row in crosswalk}) != 536:
        raise ValueError("Crosswalk must contain 536 unique original_row values")
    if len(queue) != 80:
        raise ValueError(f"Expected 80 review rows, found {len(queue)}")
    if sum(row["ictv_match_status"] == "matched" for row in crosswalk) != 456:
        raise ValueError("Expected 456 frozen accepted mappings")
    releases = {
        text(row.get("current_vmr_release"))
        for row in decisions
        if text(row.get("current_vmr_release"))
    }
    commits = {
        text(row.get("ictv_database_commit"))
        for row in decisions
        if text(row.get("ictv_database_commit"))
    }
    if len(releases) != 1 or len(commits) != 1:
        raise ValueError(
            "Frozen decisions must contain one VMR release and one ICTV database commit"
        )
    release, commit = next(iter(releases)), next(iter(commits))
    local_commit = subprocess.run(
        ["git", "-C", str(ICTV_DATABASE), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if local_commit != commit:
        raise ValueError(
            f"ICTVdatabase commit mismatch: frozen={commit}, local={local_commit}"
        )
    if vmr.stem != release:
        raise ValueError(f"VMR release mismatch: frozen={release}, local={vmr.stem}")
    return release, commit


def stage_rows(mapped, review):
    counts = Counter(row["match_method"] for row in mapped)
    preferred = """exact_accession ncbi_taxonomy_species_to_ictv_species ncbi_name_to_ictv_species
ncbi_name_to_ictv_virus_name original_name_to_ictv_virus_name original_name_to_ictv_species
refseq_derived_accession_to_ictv_accession historical_ictv_species_lineage final_current_vmr_exact_review
final_historical_vmr_exact_lineage_review""".split()
    methods = [method for method in preferred if counts[method]] + sorted(
        set(counts) - set(preferred)
    )
    rows, cumulative = [], 0
    for method in methods:
        cumulative += counts[method]
        rows.append(
            {
                "stage": method,
                "newly_confident": counts[method],
                "cumulative_confident": cumulative,
                "unresolved_remaining": 536 - cumulative,
            }
        )
    rows.append(
        {
            "stage": "final_manual_review",
            "newly_confident": 0,
            "cumulative_confident": len(mapped),
            "unresolved_remaining": len(review),
        }
    )
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Finalize the 536-record original-virus ICTV taxonomy mapping"
    )
    for name, default in INPUTS.items():
        parser.add_argument(f"--{name}", type=Path, default=default)
    args = parser.parse_args()
    required = [
        *(getattr(args, name) for name in INPUTS),
        ICTV_NODES,
        ICTV_LINKS,
        HISTORICAL_VMR_DIR,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    crosswalk, queue, aliases, decisions = (
        read_csv(getattr(args, name))
        for name in ("crosswalk", "queue", "aliases", "decisions")
    )
    release, commit = validate_inputs(crosswalk, queue, decisions, args.vmr)
    accepted = [row for row in crosswalk if row["ictv_match_status"] == "matched"]
    print(f"Starting from {len(accepted)} accepted and {len(queue)} unresolved records")

    species, by_accession, by_species, by_virus = build_current_vmr(args.vmr)
    history, current_nodes, forward = build_history()
    aliases_by_taxid = defaultdict(list)
    for row in aliases:
        aliases_by_taxid[text(row.get("ncbi_species_taxid"))].append(row)
    crosswalk_by_row = {text(row["original_row"]): row for row in crosswalk}
    queue_by_row = {text(row["original_row"]): row for row in queue}

    current_promotions, current_audit, unresolved = {}, [], []
    for original_row, queue_row in queue_by_row.items():
        crosswalk_row = crosswalk_by_row[original_row]
        queries = make_queries(crosswalk_row, queue_row, aliases_by_taxid)
        candidates, audit = current_review(
            crosswalk_row,
            queue_row,
            queries,
            species,
            (by_accession, by_species, by_virus),
        )
        current_audit.extend(audit)
        if len(candidates) == 1:
            current_promotions[original_row] = candidates
        else:
            unresolved.append((crosswalk_row, queue_row, *queries))
    historical_promotions, historical_audit = historical_review(
        unresolved, species, history, current_nodes, forward
    )
    evidence = current_audit + historical_audit

    final, review = [], []
    for source in crosswalk:
        original_row = text(source["original_row"])
        if source["ictv_match_status"] == "matched":
            mapping = {
                key: text(source.get(f"current_{key}"))
                for key in ("family", "genus", "species", "ictv_id")
            }
            final.append(
                final_row(
                    source,
                    mapping,
                    text(source.get("ictv_match_method")),
                    "high",
                    "confident_mapped",
                    "frozen_exact_auditable_v1",
                    "",
                    release,
                    commit,
                )
            )
            continue
        queue_row = queue_by_row[original_row]
        promoted = current_promotions.get(original_row) or historical_promotions.get(
            original_row
        )
        if promoted:
            ictv_id = next(iter(promoted))
            supporting = [
                row
                for row in evidence
                if row["original_row"] == original_row
                and row["evidence_status"] == "unique_family_consistent"
                and ictv_id
                in {
                    part.strip()
                    for part in row["candidate_current_ictv_ids"].split(";")
                    if part.strip()
                }
            ]
            method = (
                "final_current_vmr_exact_review"
                if original_row in current_promotions
                else "final_historical_vmr_exact_lineage_review"
            )
            final.append(
                final_row(
                    source,
                    species[ictv_id],
                    method,
                    "high",
                    "confident_mapped",
                    joined(row["query_source"] for row in supporting),
                    joined(row["query_value"] for row in supporting),
                    release,
                    commit,
                )
            )
            continue

        final.append(
            final_row(
                source,
                None,
                "none",
                "unresolved",
                "manual_review",
                "",
                "",
                release,
                commit,
            )
        )
        relevant = [
            row
            for row in evidence
            if row["original_row"] == original_row
            and row["evidence_status"] not in {"no_match", ""}
        ]
        review.append(
            {
                **{field: text(queue_row.get(field)) for field in REVIEW_FIELDS[:15]},
                "final_exact_evidence_status": joined(
                    row["evidence_status"] for row in relevant
                )
                or "no_exact_match",
                "final_candidate_species": joined(
                    row["candidate_current_species"] for row in relevant
                ),
                "final_candidate_ictv_ids": joined(
                    row["candidate_current_ictv_ids"] for row in relevant
                ),
                "final_candidate_families": joined(
                    row["candidate_current_families"] for row in relevant
                ),
                "recommended_next_action": text(
                    queue_row.get("recommended_next_action")
                ),
            }
        )

    mapped = [row for row in final if row["status"] == "confident_mapped"]
    manual = [row for row in final if row["status"] == "manual_review"]
    if (
        len(final) != 536
        or len({row["original_row"] for row in final}) != 536
        or len(mapped) + len(manual) != 536
    ):
        raise ValueError("Final mapping must contain 536 unique, classified rows")
    if any(
        not row["modern_ictv_family"]
        or not row["modern_ictv_species"]
        or not row["modern_ictv_id"]
        for row in mapped
    ):
        raise ValueError("A mapped row is missing required taxonomy")

    write_csv(OUTPUTS["mapping"], FINAL_FIELDS, final)
    write_csv(OUTPUTS["review"], REVIEW_FIELDS, review)
    write_csv(OUTPUTS["audit"], AUDIT_FIELDS, evidence)
    write_csv(
        OUTPUTS["stages"],
        ["stage", "newly_confident", "cumulative_confident", "unresolved_remaining"],
        stage_rows(mapped, manual),
    )
    historical_files = [
        path
        for path in HISTORICAL_VMR_DIR.glob("*.xlsx")
        if (match := MSL_RE.search(path.name)) and int(match.group(1)) < 41
    ]
    print(f"Final: {len(mapped)} confidently mapped, {len(manual)} manual review")
    print(
        f"Reviewed current VMR plus {len(historical_files)} historical VMR files against ICTVdatabase {commit[:8]}"
    )
    for path in OUTPUTS.values():
        print(f"Created {path}")


if __name__ == "__main__":
    main()
