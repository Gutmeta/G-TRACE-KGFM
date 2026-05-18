from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

from .schema import relation_table_name
from .tsv import normalize_text, read_tsv, split_pipe, write_tsv


NODE_TABLES = {
    "Gene": ("gene_nodes.tsv", "gene_id", "hgnc_symbol", "aliases"),
    "Cell": ("cell_nodes.tsv", "cell_id", "cell_name", "synonyms"),
    "DiseaseStage": ("disease_stage_nodes.tsv", "disease_stage_id", "english_name", "synonyms"),
    "Pathway": ("pathway_nodes.tsv", "pathway_id", "pathway_name", "aliases"),
}

LOCAL_NODE_FIELDS = {
    "gene_nodes.tsv": [
        "gene_id",
        "hgnc_symbol",
        "gene_name",
        "gene_type",
        "aliases",
        "confidence_score",
        "curator_status",
        "mapping_status",
    ],
    "cell_nodes.tsv": [
        "cell_id",
        "cell_name",
        "cell_category",
        "cell_ontology_id",
        "synonyms",
        "marker_genes",
        "confidence_score",
        "curator_status",
        "mapping_status",
    ],
    "disease_stage_nodes.tsv": [
        "disease_stage_id",
        "preferred_name",
        "english_name",
        "synonyms",
        "stage_order",
        "mapping_status",
        "curator_status",
    ],
    "pathway_nodes.tsv": [
        "pathway_id",
        "pathway_name",
        "source",
        "external_id",
        "aliases",
        "mapping_status",
    ],
}

CANDIDATE_FIELDS = [
    "candidate_id",
    "source_type",
    "source_id",
    "source_name",
    "predicate",
    "target_type",
    "target_id",
    "target_name",
    "disease_stage_id",
    "disease_stage",
    "cell_context",
    "tissue_context",
    "evidence_ids",
    "evidence_type",
    "evidence_source",
    "direction",
    "species",
    "confidence_score",
    "curator_status",
    "relation_table",
    "normalization_notes",
]

EDGE_FIELDS = [
    "edge_id",
    "source_type",
    "source_id",
    "source_name",
    "predicate",
    "target_type",
    "target_id",
    "target_name",
    "disease_stage_id",
    "disease_stage",
    "cell_context",
    "tissue_context",
    "evidence_ids",
    "evidence_type",
    "evidence_source",
    "effect",
    "direction",
    "species",
    "confidence_score",
    "curator_status",
    "conflicting_evidence",
    "positive_evidence_count",
    "negative_evidence_count",
    "created_at",
    "updated_at",
    "notes",
    "review_priority",
    "review_basis",
]


@dataclass
class NormalizationSummary:
    node_rows: int
    candidate_rows: int
    confirmed_rows: int


def _index_prior_nodes(release_dir: Path) -> dict[str, dict[str, str]]:
    index: dict[str, dict[str, str]] = {}
    for node_type, (filename, id_field, name_field, aliases_field) in NODE_TABLES.items():
        for row in read_tsv(release_dir / filename):
            node_id = row.get(id_field, "")
            names = [row.get(name_field, ""), row.get(id_field, "")]
            names.extend(split_pipe(row.get(aliases_field, "")))
            for name in names:
                key = f"{node_type}:{normalize_text(name)}"
                if name and key not in index:
                    index[key] = {"id": node_id, "name": row.get(name_field, "")}
    return index


def _local_node_indexes(inputs: Path, prior_index: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    index = dict(prior_index)
    for node_type, (filename, id_field, name_field, aliases_field) in NODE_TABLES.items():
        for row in read_tsv(inputs / filename):
            node_id = row.get(id_field, "")
            canonical_name = row.get(name_field, "")
            names = [canonical_name, node_id]
            names.extend(split_pipe(row.get(aliases_field, "")))
            for name in names:
                key = f"{node_type}:{normalize_text(name)}"
                if name:
                    index[key] = {"id": node_id, "name": canonical_name}
    return index


def _lookup_node(index: dict[str, dict[str, str]], node_type: str, node_id: str, node_name: str) -> tuple[str, str, str]:
    notes: list[str] = []
    if node_id:
        return node_id, node_name, ""
    key = f"{node_type}:{normalize_text(node_name)}"
    match = index.get(key)
    if match:
        notes.append(f"mapped_by_name:{node_name}->{match['id']}")
        return match["id"], match["name"] or node_name, ";".join(notes)
    notes.append(f"unmapped:{node_type}:{node_name}")
    return node_id, node_name, ";".join(notes)


def normalize_project(inputs: Path, work: Path, release_dir: Path) -> NormalizationSummary:
    work.mkdir(parents=True, exist_ok=True)
    prior_index = _index_prior_nodes(release_dir)
    node_index = _local_node_indexes(inputs, prior_index)

    node_rows = 0
    for filename, fields in LOCAL_NODE_FIELDS.items():
        rows = read_tsv(inputs / filename)
        node_rows += write_tsv(work / filename, rows, fields)

    evidence_rows = read_tsv(inputs / "evidence.tsv")
    evidence_fields = list(evidence_rows[0].keys()) if evidence_rows else [
        "evidence_id",
        "evidence_type",
        "source_kind",
        "source_id",
        "source_name",
        "evidence_sentence",
        "confidence_score",
        "curator_status",
    ]
    write_tsv(work / "evidence.tsv", evidence_rows, evidence_fields)

    candidates: list[dict[str, str]] = []
    for row in read_tsv(inputs / "candidate_edges.tsv"):
        normalized = dict(row)
        notes: list[str] = []
        source_id, source_name, source_note = _lookup_node(
            node_index,
            normalized.get("source_type", ""),
            normalized.get("source_id", ""),
            normalized.get("source_name", ""),
        )
        target_id, target_name, target_note = _lookup_node(
            node_index,
            normalized.get("target_type", ""),
            normalized.get("target_id", ""),
            normalized.get("target_name", ""),
        )
        if source_note:
            notes.append(source_note)
        if target_note:
            notes.append(target_note)
        normalized["source_id"] = source_id
        normalized["source_name"] = source_name
        normalized["target_id"] = target_id
        normalized["target_name"] = target_name
        normalized["relation_table"] = normalized.get("relation_table") or relation_table_name(
            normalized.get("source_type", ""),
            normalized.get("target_type", ""),
        )
        normalized["disease_stage"] = normalized.get("disease_stage") or normalized.get("disease_stage_id", "")
        normalized["cell_context"] = normalized.get("cell_context") or "not_cell_specific"
        normalized["tissue_context"] = normalized.get("tissue_context") or "local_private_project"
        normalized["direction"] = normalized.get("direction") or "directed"
        normalized["species"] = normalized.get("species") or "human"
        normalized["curator_status"] = normalized.get("curator_status") or "needs_review"
        normalized["normalization_notes"] = ";".join(notes)
        candidates.append(normalized)

    candidate_rows = write_tsv(work / "candidate_edges.tsv", candidates, CANDIDATE_FIELDS)

    confirmed_rows = 0
    confirmed_path = inputs / "confirmed_edges.tsv"
    if confirmed_path.exists():
        today = dt.date.today().isoformat()
        confirmed: list[dict[str, str]] = []
        for row in read_tsv(confirmed_path):
            normalized = dict(row)
            source_id, source_name, _ = _lookup_node(
                node_index,
                normalized.get("source_type", ""),
                normalized.get("source_id", ""),
                normalized.get("source_name", ""),
            )
            target_id, target_name, _ = _lookup_node(
                node_index,
                normalized.get("target_type", ""),
                normalized.get("target_id", ""),
                normalized.get("target_name", ""),
            )
            normalized["source_id"] = source_id
            normalized["source_name"] = source_name
            normalized["target_id"] = target_id
            normalized["target_name"] = target_name
            normalized["created_at"] = normalized.get("created_at") or today
            normalized["updated_at"] = normalized.get("updated_at") or today
            normalized["curator_status"] = normalized.get("curator_status") or "reviewed"
            normalized["relation_table"] = normalized.get("relation_table") or relation_table_name(
                normalized.get("source_type", ""),
                normalized.get("target_type", ""),
            )
            confirmed.append(normalized)
        confirmed_rows = write_tsv(work / "confirmed_edges.tsv", confirmed, EDGE_FIELDS + ["relation_table"])

    return NormalizationSummary(node_rows=node_rows, candidate_rows=candidate_rows, confirmed_rows=confirmed_rows)

