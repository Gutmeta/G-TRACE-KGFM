from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from .normalizer import EDGE_FIELDS, LOCAL_NODE_FIELDS
from .schema import node_key, relation_table_name
from .tsv import read_tsv, safe_float, write_tsv


LOCAL_EDGE_FIELDS = EDGE_FIELDS + [
    "candidate_id",
    "kgfm_score",
    "kgfm_rank",
    "kgfm_model_version",
    "kgfm_feature_summary",
]

REVIEW_QUEUE_FIELDS = [
    "review_priority",
    "candidate_id",
    "kgfm_score",
    "kgfm_rank",
    "source_name",
    "predicate",
    "target_name",
    "disease_stage_id",
    "disease_stage",
    "cell_context",
    "evidence_ids",
    "evidence_source",
    "confidence_score",
    "curator_status",
    "relation_table",
    "review_basis",
]

NEO4J_NODE_FIELDS = ["node_key", "node_type", "node_id", "label", "source"]
NEO4J_REL_FIELDS = [
    "edge_id",
    "source_key",
    "target_key",
    "predicate",
    "relation_table",
    "kgfm_score",
    "curator_status",
]


@dataclass
class ExportSummary:
    local_edges: int
    review_rows: int
    local_release: Path
    graphml: Path
    neo4j: Path


def _load_scores(outputs: Path) -> dict[str, dict[str, str]]:
    return {row.get("candidate_id", ""): row for row in read_tsv(outputs / "kgfm_scores.tsv")}


def _priority(score: float, thresholds: dict[str, float]) -> str:
    if score >= thresholds.get("p1_review", 0.75):
        return "P1_model_high_priority"
    if score >= thresholds.get("p2_review", 0.55):
        return "P2_model_moderate_priority"
    return "P3_model_low_priority"


def _candidate_to_edge(row: dict[str, str], score_row: dict[str, str], thresholds: dict[str, float]) -> dict[str, str]:
    score = safe_float(score_row.get("kgfm_score", "0"))
    relation_table = row.get("relation_table") or relation_table_name(row.get("source_type", ""), row.get("target_type", ""))
    edge_id = f"LOCAL_{row.get('candidate_id', '')}"
    notes = row.get("normalization_notes", "")
    if notes:
        notes = f"{notes}; "
    notes += f"kgfm_score={score_row.get('kgfm_score', '')}; kgfm_rank={score_row.get('kgfm_rank', '')}"
    return {
        "edge_id": edge_id,
        "source_type": row.get("source_type", ""),
        "source_id": row.get("source_id", ""),
        "source_name": row.get("source_name", ""),
        "predicate": row.get("predicate", ""),
        "target_type": row.get("target_type", ""),
        "target_id": row.get("target_id", ""),
        "target_name": row.get("target_name", ""),
        "disease_stage_id": row.get("disease_stage_id", ""),
        "disease_stage": row.get("disease_stage", ""),
        "cell_context": row.get("cell_context", ""),
        "tissue_context": row.get("tissue_context", ""),
        "evidence_ids": row.get("evidence_ids", ""),
        "evidence_type": row.get("evidence_type", ""),
        "evidence_source": row.get("evidence_source", ""),
        "effect": row.get("effect", "unknown"),
        "direction": row.get("direction", "directed"),
        "species": row.get("species", "human"),
        "confidence_score": row.get("confidence_score", ""),
        "curator_status": row.get("curator_status", "needs_review"),
        "conflicting_evidence": row.get("conflicting_evidence", "false"),
        "positive_evidence_count": str(len([item for item in row.get("evidence_ids", "").split("|") if item])),
        "negative_evidence_count": "0",
        "created_at": row.get("created_at", ""),
        "updated_at": row.get("updated_at", ""),
        "notes": notes,
        "review_priority": _priority(score, thresholds),
        "review_basis": (
            f"kgfm_score={score_row.get('kgfm_score', '')}; "
            f"kgfm_rank={score_row.get('kgfm_rank', '')}; "
            "model_score_is_review_priority_only"
        ),
        "candidate_id": row.get("candidate_id", ""),
        "kgfm_score": score_row.get("kgfm_score", ""),
        "kgfm_rank": score_row.get("kgfm_rank", ""),
        "kgfm_model_version": score_row.get("model_version", ""),
        "kgfm_feature_summary": score_row.get("feature_summary", ""),
        "relation_table": relation_table,
    }


def _node_rows(work: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    specs = [
        ("gene_nodes.tsv", "Gene", "gene_id", "hgnc_symbol"),
        ("cell_nodes.tsv", "Cell", "cell_id", "cell_name"),
        ("disease_stage_nodes.tsv", "DiseaseStage", "disease_stage_id", "english_name"),
        ("pathway_nodes.tsv", "Pathway", "pathway_id", "pathway_name"),
    ]
    for filename, node_type, id_field, label_field in specs:
        for row in read_tsv(work / filename):
            rows.append(
                {
                    "node_key": node_key(node_type, row.get(id_field, "")),
                    "node_type": node_type,
                    "node_id": row.get(id_field, ""),
                    "label": row.get(label_field, ""),
                    "source": "local_project",
                }
            )
    return rows


def _write_graphml(path: Path, nodes: list[dict[str, str]], edges: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    known = {row["node_key"] for row in nodes}
    with path.open("w", encoding="utf-8") as handle:
        handle.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        handle.write('<graphml xmlns="http://graphml.graphdrawing.org/xmlns">\n')
        handle.write('  <key id="label" for="node" attr.name="label" attr.type="string"/>\n')
        handle.write('  <key id="type" for="node" attr.name="type" attr.type="string"/>\n')
        handle.write('  <key id="predicate" for="edge" attr.name="predicate" attr.type="string"/>\n')
        handle.write('  <key id="kgfm_score" for="edge" attr.name="kgfm_score" attr.type="double"/>\n')
        handle.write('  <graph id="G" edgedefault="directed">\n')
        for node in nodes:
            handle.write(f'    <node id="{escape(node["node_key"])}">\n')
            handle.write(f'      <data key="label">{escape(node["label"])}</data>\n')
            handle.write(f'      <data key="type">{escape(node["node_type"])}</data>\n')
            handle.write("    </node>\n")
        for edge in edges:
            source = node_key(edge.get("source_type", ""), edge.get("source_id", ""))
            target = node_key(edge.get("target_type", ""), edge.get("target_id", ""))
            if source not in known or target not in known:
                continue
            handle.write(
                f'    <edge id="{escape(edge["edge_id"])}" source="{escape(source)}" target="{escape(target)}">\n'
            )
            handle.write(f'      <data key="predicate">{escape(edge.get("predicate", ""))}</data>\n')
            handle.write(f'      <data key="kgfm_score">{escape(edge.get("kgfm_score", "0"))}</data>\n')
            handle.write("    </edge>\n")
        handle.write("  </graph>\n")
        handle.write("</graphml>\n")


def export_project(work: Path, outputs: Path, thresholds: dict[str, float]) -> ExportSummary:
    outputs.mkdir(parents=True, exist_ok=True)
    local_release = outputs / "local_release"
    graphml_dir = outputs / "graphml"
    neo4j_dir = outputs / "neo4j"
    local_release.mkdir(parents=True, exist_ok=True)
    graphml_dir.mkdir(parents=True, exist_ok=True)
    neo4j_dir.mkdir(parents=True, exist_ok=True)

    for filename, fields in LOCAL_NODE_FIELDS.items():
        write_tsv(local_release / filename, read_tsv(work / filename), fields)
    write_tsv(local_release / "evidence.tsv", read_tsv(work / "evidence.tsv"), list(read_tsv(work / "evidence.tsv")[0].keys()) if read_tsv(work / "evidence.tsv") else [])

    scores = _load_scores(outputs)
    scored_edges: list[dict[str, str]] = []
    for row in read_tsv(work / "scoring_candidates.tsv") or read_tsv(work / "candidate_edges.tsv"):
        score_row = scores.get(row.get("candidate_id", ""), {})
        if not score_row:
            continue
        if safe_float(score_row.get("kgfm_score", "0")) < thresholds.get("export_min_score", 0.0):
            continue
        scored_edges.append(_candidate_to_edge(row, score_row, thresholds))

    by_table: dict[str, list[dict[str, str]]] = {}
    for edge in scored_edges:
        by_table.setdefault(edge.pop("relation_table"), []).append(edge)
    for relation_table, rows in by_table.items():
        write_tsv(local_release / relation_table, rows, LOCAL_EDGE_FIELDS)

    review_rows = []
    for edge in scored_edges:
        review_rows.append(
            {
                "review_priority": edge.get("review_priority", ""),
                "candidate_id": edge.get("candidate_id", ""),
                "kgfm_score": edge.get("kgfm_score", ""),
                "kgfm_rank": edge.get("kgfm_rank", ""),
                "source_name": edge.get("source_name", ""),
                "predicate": edge.get("predicate", ""),
                "target_name": edge.get("target_name", ""),
                "disease_stage_id": edge.get("disease_stage_id", ""),
                "disease_stage": edge.get("disease_stage", ""),
                "cell_context": edge.get("cell_context", ""),
                "evidence_ids": edge.get("evidence_ids", ""),
                "evidence_source": edge.get("evidence_source", ""),
                "confidence_score": edge.get("confidence_score", ""),
                "curator_status": edge.get("curator_status", ""),
                "relation_table": relation_table_name(edge.get("source_type", ""), edge.get("target_type", "")),
                "review_basis": edge.get("review_basis", ""),
            }
        )
    review_rows.sort(key=lambda row: (-safe_float(row.get("kgfm_score", "0")), row.get("candidate_id", "")))
    write_tsv(outputs / "review_queue.tsv", review_rows, REVIEW_QUEUE_FIELDS)

    nodes = _node_rows(work)
    write_tsv(neo4j_dir / "nodes.tsv", nodes, NEO4J_NODE_FIELDS)
    rel_rows = [
        {
            "edge_id": edge.get("edge_id", ""),
            "source_key": node_key(edge.get("source_type", ""), edge.get("source_id", "")),
            "target_key": node_key(edge.get("target_type", ""), edge.get("target_id", "")),
            "predicate": edge.get("predicate", ""),
            "relation_table": relation_table_name(edge.get("source_type", ""), edge.get("target_type", "")),
            "kgfm_score": edge.get("kgfm_score", ""),
            "curator_status": edge.get("curator_status", ""),
        }
        for edge in scored_edges
    ]
    write_tsv(neo4j_dir / "relations.tsv", rel_rows, NEO4J_REL_FIELDS)
    graphml_path = graphml_dir / "local_graph.graphml"
    _write_graphml(graphml_path, nodes, scored_edges)

    manifest = {
        "local_edges": len(scored_edges),
        "review_rows": len(review_rows),
        "semantic_note": "kgfm_score is a review-priority signal, not a biological assertion.",
    }
    (outputs / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return ExportSummary(
        local_edges=len(scored_edges),
        review_rows=len(review_rows),
        local_release=local_release,
        graphml=graphml_path,
        neo4j=neo4j_dir,
    )

