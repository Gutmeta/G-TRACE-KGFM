from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .pretraining import PRETRAINING_SOURCE_FIELDS
from .tsv import read_tsv, write_tsv


PUBLIC_KG_SCHEMA_VERSION = "gtrace-public-kg-mapping-v0.1"

STANDARD_REQUIRED_FIELDS = (
    "source_type",
    "source_id",
    "predicate",
    "target_type",
    "target_id",
)

DEFAULT_PUBLIC_KG_MAPPERS: dict[str, dict[str, Any]] = {
    "ppi": {
        "description": "Protein or gene interaction rows mapped as Gene-Gene edges.",
        "recommended_databases": ["STRING", "BioGRID"],
        "edge_id_prefix": "PPI",
        "confidence_score_scale": 1000.0,
        "field_map": {
            "source_id": ["gene_a_id", "protein1_id", "source_gene_id", "gene_a_symbol", "protein1"],
            "source_name": ["gene_a_symbol", "protein1_symbol", "source_gene_symbol", "gene_a_id"],
            "target_id": ["gene_b_id", "protein2_id", "target_gene_id", "gene_b_symbol", "protein2"],
            "target_name": ["gene_b_symbol", "protein2_symbol", "target_gene_symbol", "gene_b_id"],
            "confidence_score": ["confidence_score", "combined_score", "score"],
            "evidence_source": ["evidence_source", "evidence", "experimental_system", "publication_ids"],
            "source_database": ["source_database", "database"],
            "notes": ["notes", "interaction_type", "publication_ids"],
        },
        "defaults": {
            "source_type": "Gene",
            "predicate": "interacts_with",
            "target_type": "Gene",
            "confidence_score": "0.70",
            "evidence_source": "public PPI source",
        },
    },
    "pathway_gene": {
        "description": "Pathway membership rows mapped as Pathway-Gene edges.",
        "recommended_databases": ["Reactome", "MSigDB"],
        "edge_id_prefix": "PWG",
        "field_map": {
            "source_id": ["pathway_id", "source_pathway_id", "term_id"],
            "source_name": ["pathway_name", "source_pathway_name", "term_name", "pathway_id"],
            "target_id": ["gene_id", "target_gene_id", "gene_symbol"],
            "target_name": ["gene_symbol", "target_gene_symbol", "gene_name", "gene_id"],
            "confidence_score": ["confidence_score", "score"],
            "evidence_source": ["evidence_source", "evidence_code", "publication_ids"],
            "source_database": ["source_database", "database"],
            "notes": ["notes", "collection", "species"],
        },
        "defaults": {
            "source_type": "Pathway",
            "predicate": "involves_gene",
            "target_type": "Gene",
            "confidence_score": "0.70",
            "evidence_source": "public pathway membership source",
        },
    },
    "tf_target": {
        "description": "Transcription-factor target rows mapped as Gene-Gene regulatory edges.",
        "recommended_databases": ["DoRothEA", "TRRUST"],
        "edge_id_prefix": "TFT",
        "field_map": {
            "source_id": ["tf_id", "tf_gene_id", "source_gene_id", "tf_symbol"],
            "source_name": ["tf_symbol", "tf_name", "source_gene_symbol", "tf_id"],
            "target_id": ["target_gene_id", "target_id", "target_gene_symbol"],
            "target_name": ["target_gene_symbol", "target_symbol", "target_name", "target_gene_id"],
            "confidence_score": ["confidence_score", "score", "mor_confidence"],
            "evidence_source": ["evidence_source", "evidence", "publication_ids", "reference"],
            "source_database": ["source_database", "database"],
            "notes": ["notes", "confidence_level", "mode_of_regulation"],
        },
        "predicate_map": {
            "field": ["mode_of_regulation", "effect", "mor", "regulation"],
            "default": "transcriptionally_regulates",
            "values": {
                "activation": "promotes",
                "activates": "promotes",
                "positive": "promotes",
                "up": "promotes",
                "repression": "inhibits",
                "represses": "inhibits",
                "negative": "inhibits",
                "down": "inhibits",
            },
        },
        "defaults": {
            "source_type": "Gene",
            "predicate": "transcriptionally_regulates",
            "target_type": "Gene",
            "confidence_score": "0.70",
            "evidence_source": "public TF-target source",
        },
    },
    "disease_gene": {
        "description": "Disease-gene association rows mapped as Gene-DiseaseStage edges.",
        "recommended_databases": ["Open Targets", "CTD", "DisGeNET"],
        "edge_id_prefix": "DGA",
        "field_map": {
            "source_id": ["gene_id", "source_gene_id", "gene_symbol"],
            "source_name": ["gene_symbol", "gene_name", "source_gene_symbol", "gene_id"],
            "target_id": ["disease_stage_id", "disease_id", "target_disease_id"],
            "target_name": ["disease_name", "disease_stage_name", "target_disease_name", "disease_id"],
            "disease_stage_id": ["disease_stage_id", "disease_id"],
            "confidence_score": ["confidence_score", "association_score", "score"],
            "evidence_source": ["evidence_source", "evidence", "publication_ids", "datasource"],
            "source_database": ["source_database", "database"],
            "notes": ["notes", "association_type", "datasource"],
        },
        "predicate_map": {
            "field": ["association_type", "direction", "predicate"],
            "default": "associated_with",
            "values": {
                "associated": "associated_with",
                "association": "associated_with",
                "risk": "associated_with",
                "upregulated": "upregulated_in",
                "overexpressed": "upregulated_in",
                "downregulated": "downregulated_in",
                "underexpressed": "downregulated_in",
                "enriched": "enriched_in",
            },
        },
        "defaults": {
            "source_type": "Gene",
            "predicate": "associated_with",
            "target_type": "DiseaseStage",
            "confidence_score": "0.70",
            "evidence_source": "public disease-gene source",
        },
    },
    "cell_marker": {
        "description": "Cell marker rows mapped as Gene-Cell edges.",
        "recommended_databases": ["CellMarker", "PanglaoDB"],
        "edge_id_prefix": "CMK",
        "field_map": {
            "source_id": ["gene_id", "marker_gene_id", "gene_symbol"],
            "source_name": ["gene_symbol", "marker_symbol", "gene_name", "gene_id"],
            "target_id": ["cell_id", "cell_type_id", "cell_name"],
            "target_name": ["cell_name", "cell_type", "target_cell_name", "cell_id"],
            "cell_context": ["cell_context", "cell_name", "cell_type", "tissue"],
            "confidence_score": ["confidence_score", "marker_score", "score"],
            "evidence_source": ["evidence_source", "evidence", "publication_ids"],
            "source_database": ["source_database", "database"],
            "notes": ["notes", "tissue", "organ", "species"],
        },
        "predicate_map": {
            "field": ["marker_type", "expression_direction", "predicate"],
            "default": "marker_of",
            "values": {
                "marker": "marker_of",
                "positive": "marker_of",
                "high": "highly_expressed_in",
                "highly_expressed": "highly_expressed_in",
                "low": "lowly_expressed_in",
                "lowly_expressed": "lowly_expressed_in",
            },
        },
        "defaults": {
            "source_type": "Gene",
            "predicate": "marker_of",
            "target_type": "Cell",
            "confidence_score": "0.70",
            "evidence_source": "public cell-marker source",
        },
    },
}


@dataclass(frozen=True)
class PublicKGMappingSummary:
    input_path: Path
    output_path: Path
    schema: str
    input_rows: int
    written_rows: int
    skipped_rows: int


def load_public_kg_source_config(path: Path) -> dict[str, dict[str, Any]]:
    """Load public KG mapper definitions from a local JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    schemas = data.get("schemas", data)
    if not isinstance(schemas, dict):
        raise ValueError(f"{path} must contain a schema mapping")
    return schemas


def available_public_kg_schemas(schema_config: Mapping[str, Any] | None = None) -> list[str]:
    """Return schema names supported by the supplied config or built-in defaults."""
    return sorted(_schema_config(schema_config))


def map_public_kg_tsv(
    input_path: Path,
    output_path: Path,
    schema: str,
    schema_config: Mapping[str, Any] | None = None,
    *,
    source_database: str | None = None,
    id_prefix: str | None = None,
) -> PublicKGMappingSummary:
    """Map a cleaned local public-KG TSV into the pretraining source TSV contract.

    This function performs no network access. It expects the caller to download
    and clean the source database file separately, then pass the cleaned TSV.
    Rows missing the minimal source, predicate, or target fields are skipped.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_rows = read_tsv(input_path)
    mapped_rows = map_public_kg_rows(
        source_rows,
        schema,
        schema_config,
        source_database=source_database,
        id_prefix=id_prefix,
    )
    written = write_tsv(output_path, mapped_rows, PRETRAINING_SOURCE_FIELDS)
    return PublicKGMappingSummary(
        input_path=input_path,
        output_path=output_path,
        schema=schema,
        input_rows=len(source_rows),
        written_rows=written,
        skipped_rows=len(source_rows) - written,
    )


def map_public_kg_rows(
    rows: Iterable[Mapping[str, str]],
    schema: str,
    schema_config: Mapping[str, Any] | None = None,
    *,
    source_database: str | None = None,
    id_prefix: str | None = None,
) -> list[dict[str, str]]:
    """Map in-memory rows from one public-KG schema into standard source rows."""
    mapped_rows: list[dict[str, str]] = []
    for row_number, row in enumerate(rows, start=1):
        mapped = map_public_kg_row(
            row,
            schema,
            row_number=row_number,
            schema_config=schema_config,
            source_database=source_database,
            id_prefix=id_prefix,
        )
        if mapped:
            mapped_rows.append(mapped)
    return mapped_rows


def map_public_kg_row(
    row: Mapping[str, str],
    schema: str,
    *,
    row_number: int = 1,
    schema_config: Mapping[str, Any] | None = None,
    source_database: str | None = None,
    id_prefix: str | None = None,
) -> dict[str, str] | None:
    """Map one public-KG row, returning None when required fields are absent."""
    spec = _resolve_schema(schema, schema_config)
    field_map = spec.get("field_map", {})
    defaults = spec.get("defaults", {})
    mapped = {field: "" for field in PRETRAINING_SOURCE_FIELDS}

    for field in PRETRAINING_SOURCE_FIELDS:
        if field in field_map:
            mapped[field] = _first_value(row, _as_list(field_map[field]))
        if not mapped[field] and field in defaults:
            mapped[field] = str(defaults[field])

    mapped["predicate"] = _predicate_for_row(row, mapped.get("predicate", ""), spec)

    if source_database:
        mapped["source_database"] = source_database
    if not mapped["source_database"]:
        mapped["source_database"] = _first_value(row, ["source_database", "database"]) or schema
    if not mapped["evidence_source"]:
        mapped["evidence_source"] = f"{mapped['source_database']} public KG"

    mapped["confidence_score"] = _normalized_confidence(mapped.get("confidence_score", ""), spec)
    if not mapped["edge_id"]:
        prefix = id_prefix or str(spec.get("edge_id_prefix") or schema.upper())
        mapped["edge_id"] = f"{_clean_edge_prefix(prefix)}{row_number:07d}"

    if not mapped["notes"]:
        mapped["notes"] = f"mapped_schema={schema}"
    elif "mapped_schema=" not in mapped["notes"]:
        mapped["notes"] = f"{mapped['notes']}; mapped_schema={schema}"

    if any(not mapped.get(field) for field in STANDARD_REQUIRED_FIELDS):
        return None
    return mapped


def map_ppi_tsv(input_path: Path, output_path: Path, **kwargs: Any) -> PublicKGMappingSummary:
    return map_public_kg_tsv(input_path, output_path, "ppi", **kwargs)


def map_pathway_gene_tsv(input_path: Path, output_path: Path, **kwargs: Any) -> PublicKGMappingSummary:
    return map_public_kg_tsv(input_path, output_path, "pathway_gene", **kwargs)


def map_tf_target_tsv(input_path: Path, output_path: Path, **kwargs: Any) -> PublicKGMappingSummary:
    return map_public_kg_tsv(input_path, output_path, "tf_target", **kwargs)


def map_disease_gene_tsv(input_path: Path, output_path: Path, **kwargs: Any) -> PublicKGMappingSummary:
    return map_public_kg_tsv(input_path, output_path, "disease_gene", **kwargs)


def map_cell_marker_tsv(input_path: Path, output_path: Path, **kwargs: Any) -> PublicKGMappingSummary:
    return map_public_kg_tsv(input_path, output_path, "cell_marker", **kwargs)


def _schema_config(schema_config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if schema_config is None:
        return DEFAULT_PUBLIC_KG_MAPPERS
    maybe_schemas = schema_config.get("schemas") if isinstance(schema_config, dict) else None
    if isinstance(maybe_schemas, dict):
        return maybe_schemas
    return schema_config


def _resolve_schema(schema: str, schema_config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    configs = _schema_config(schema_config)
    if schema not in configs:
        available = ", ".join(sorted(configs))
        raise KeyError(f"unsupported public KG schema {schema!r}; available: {available}")
    spec = configs[schema]
    if not isinstance(spec, Mapping):
        raise TypeError(f"schema {schema!r} must be a mapping")
    return spec


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _first_value(row: Mapping[str, str], fields: Iterable[str]) -> str:
    for field in fields:
        value = row.get(field, "")
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _predicate_for_row(row: Mapping[str, str], default_predicate: str, spec: Mapping[str, Any]) -> str:
    rule = spec.get("predicate_map")
    if not isinstance(rule, Mapping):
        return default_predicate
    raw_value = _first_value(row, _as_list(rule.get("field")))
    if not raw_value:
        return default_predicate or str(rule.get("default", ""))
    values = rule.get("values", {})
    if isinstance(values, Mapping):
        predicate = values.get(raw_value) or values.get(raw_value.casefold())
        if predicate:
            return str(predicate)
    return default_predicate or str(rule.get("default", ""))


def _normalized_confidence(value: str, spec: Mapping[str, Any]) -> str:
    defaults = spec.get("defaults", {})
    default = "0.70"
    if isinstance(defaults, Mapping):
        default = str(defaults.get("confidence_score", default))
    raw = (value or default).strip()
    try:
        score = float(raw)
    except ValueError:
        score = float(default)
    scale = float(spec.get("confidence_score_scale", 1.0) or 1.0)
    if scale > 1.0 and score > 1.0:
        score = score / scale
    score = max(0.0, min(1.0, score))
    return f"{score:.4f}".rstrip("0").rstrip(".")


def _clean_edge_prefix(prefix: str) -> str:
    cleaned = "".join(char for char in prefix.upper() if char.isalnum())
    return cleaned or "PKG"
