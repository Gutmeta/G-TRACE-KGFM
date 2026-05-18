from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .tsv import read_header, read_tsv, safe_float


NODE_INPUTS = {
    "gene_nodes.tsv": {"gene_id", "hgnc_symbol"},
    "cell_nodes.tsv": {"cell_id", "cell_name"},
    "disease_stage_nodes.tsv": {"disease_stage_id", "english_name"},
    "pathway_nodes.tsv": {"pathway_id", "pathway_name"},
}

EVIDENCE_REQUIRED = {
    "evidence_id",
    "evidence_type",
    "source_kind",
    "source_id",
    "confidence_score",
    "curator_status",
}

CANDIDATE_REQUIRED = {
    "candidate_id",
    "source_type",
    "source_name",
    "predicate",
    "target_type",
    "target_name",
    "disease_stage_id",
    "evidence_ids",
    "confidence_score",
    "curator_status",
}

CONFIRMED_REQUIRED = {
    "edge_id",
    "source_type",
    "source_name",
    "predicate",
    "target_type",
    "target_name",
    "disease_stage_id",
}

ALLOWED_NODE_TYPES = {"Gene", "Cell", "DiseaseStage", "Pathway"}

PREDICATES_BY_PAIR = {
    ("Gene", "Gene"): {
        "promotes",
        "inhibits",
        "upstream_of",
        "downstream_of",
        "transcriptionally_regulates",
        "interacts_with",
        "co_pathway_with",
        "coexpressed_with",
        "mutation_associated_with",
        "ligand_receptor_pair",
        "associated_with",
    },
    ("Gene", "Cell"): {
        "marker_of",
        "highly_expressed_in",
        "lowly_expressed_in",
        "promotes_cell_state",
        "inhibits_cell_state",
        "regulates_differentiation_of",
        "regulates_migration_of",
        "regulates_proliferation_of",
        "regulates_cell_death_of",
        "regulates_activation_of",
        "regulates_immunosuppression_in",
        "ligand_expressed_by",
        "receptor_expressed_by",
        "associated_with",
    },
    ("Cell", "Cell"): {
        "communicates_with",
        "signals_to",
        "promotes",
        "inhibits",
        "recruits",
        "induces_differentiation_of",
        "suppresses_immune_response_of",
        "associated_with",
    },
    ("Gene", "DiseaseStage"): {
        "enriched_in",
        "stage_specific_expression_in",
        "upregulated_in",
        "downregulated_in",
        "associated_with",
    },
    ("Cell", "DiseaseStage"): {"enriched_in", "depleted_in", "associated_with"},
    ("Pathway", "Gene"): {"involves_gene", "co_pathway_with", "associated_with"},
    ("Pathway", "DiseaseStage"): {"activated_in", "suppressed_in", "enriched_in", "associated_with"},
}


@dataclass
class ValidationResult:
    ok: bool
    messages: list[str]


def relation_table_name(source_type: str, target_type: str) -> str:
    mapping = {
        ("Gene", "Gene"): "gene_gene_edges.tsv",
        ("Gene", "Cell"): "gene_cell_edges.tsv",
        ("Cell", "Cell"): "cell_cell_edges.tsv",
        ("Gene", "DiseaseStage"): "gene_disease_stage_edges.tsv",
        ("Cell", "DiseaseStage"): "cell_disease_stage_edges.tsv",
        ("Pathway", "Gene"): "pathway_gene_edges.tsv",
        ("Pathway", "DiseaseStage"): "pathway_stage_edges.tsv",
    }
    return mapping.get((source_type, target_type), "candidate_edges.tsv")


def relation_label(row: dict[str, str]) -> str:
    return f"{row.get('source_type', '')}|{row.get('predicate', '')}|{row.get('target_type', '')}"


def node_key(node_type: str, node_id: str) -> str:
    return f"{node_type}:{node_id}"


def validate_project_inputs(inputs: Path) -> ValidationResult:
    messages: list[str] = []
    ok = True

    for filename, required in NODE_INPUTS.items():
        path = inputs / filename
        header = set(read_header(path))
        if not path.exists():
            ok = False
            messages.append(f"missing required input table: {filename}")
            continue
        missing = required - header
        if missing:
            ok = False
            messages.append(f"{filename} missing columns: {', '.join(sorted(missing))}")

    for filename, required in (
        ("evidence.tsv", EVIDENCE_REQUIRED),
        ("candidate_edges.tsv", CANDIDATE_REQUIRED),
    ):
        path = inputs / filename
        header = set(read_header(path))
        if not path.exists():
            ok = False
            messages.append(f"missing required input table: {filename}")
            continue
        missing = required - header
        if missing:
            ok = False
            messages.append(f"{filename} missing columns: {', '.join(sorted(missing))}")

    confirmed = inputs / "confirmed_edges.tsv"
    if confirmed.exists():
        missing = CONFIRMED_REQUIRED - set(read_header(confirmed))
        if missing:
            ok = False
            messages.append(f"confirmed_edges.tsv missing columns: {', '.join(sorted(missing))}")

    candidate_rows = read_tsv(inputs / "candidate_edges.tsv")
    for index, row in enumerate(candidate_rows, start=2):
        source_type = row.get("source_type", "")
        target_type = row.get("target_type", "")
        predicate = row.get("predicate", "")
        if source_type not in ALLOWED_NODE_TYPES or target_type not in ALLOWED_NODE_TYPES:
            ok = False
            messages.append(f"candidate_edges.tsv:{index} has unsupported node type pair {source_type}->{target_type}")
            continue
        allowed = PREDICATES_BY_PAIR.get((source_type, target_type), set())
        if predicate not in allowed:
            ok = False
            messages.append(
                f"candidate_edges.tsv:{index} predicate {predicate!r} is not valid for {source_type}->{target_type}"
            )
        score = safe_float(row.get("confidence_score", ""), -1.0)
        if score < 0.0 or score > 1.0:
            ok = False
            messages.append(f"candidate_edges.tsv:{index} confidence_score must be 0..1")

    if ok:
        messages.append("local builder input validation passed")
    return ValidationResult(ok=ok, messages=messages)

