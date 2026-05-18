from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import dataclass
from pathlib import Path

from .training_data import TRIPLE_FIELDS, VOCAB_ENTITY_FIELDS, VOCAB_RELATION_FIELDS
from .schema import node_key, relation_label
from .tsv import read_tsv, write_tsv


PRETRAINING_SOURCE_FIELDS = [
    "edge_id",
    "source_type",
    "source_id",
    "source_name",
    "predicate",
    "target_type",
    "target_id",
    "target_name",
    "disease_stage_id",
    "cell_context",
    "confidence_score",
    "evidence_source",
    "source_database",
    "notes",
]


@dataclass
class PretrainingSummary:
    output_dir: Path
    training_file: Path
    positives: int
    sampled_negatives: int
    training_rows: int


@dataclass
class VocabExtensionSummary:
    entity_vocabulary: Path
    relation_vocabulary: Path
    added_entities: int
    added_relations: int
    total_entities: int
    total_relations: int


def _source_to_triple(row: dict[str, str], triple_id: str, label: str, source_file: str, source_kind: str) -> dict[str, str] | None:
    source_type = row.get("source_type", "")
    target_type = row.get("target_type", "")
    source_id = row.get("source_id", "")
    target_id = row.get("target_id", "")
    predicate = row.get("predicate", "")
    if not source_type or not target_type or not source_id or not target_id or not predicate:
        return None
    return {
        "triple_id": triple_id,
        "source_key": node_key(source_type, source_id),
        "source_type": source_type,
        "source_id": source_id,
        "source_name": row.get("source_name", ""),
        "relation_label": relation_label(row),
        "predicate": predicate,
        "target_key": node_key(target_type, target_id),
        "target_type": target_type,
        "target_id": target_id,
        "target_name": row.get("target_name", ""),
        "disease_stage_id": row.get("disease_stage_id", ""),
        "cell_context": row.get("cell_context", ""),
        "confidence_score": row.get("confidence_score", "") or "0.70",
        "label": label,
        "source_table": source_file,
        "source_kind": source_kind,
        "source_row_id": row.get("edge_id", ""),
    }


def _read_source_triples(sources_dir: Path) -> list[dict[str, str]]:
    positives: list[dict[str, str]] = []
    for path in sorted(sources_dir.glob("*.tsv")):
        for row in read_tsv(path):
            triple = _source_to_triple(row, f"PREPOS_{len(positives) + 1:07d}", "1", path.name, "public_biomed_pretraining")
            if triple:
                positives.append(triple)
    return positives


def _sample_pretraining_negatives(positives: list[dict[str, str]], per_positive: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    targets_by_type: dict[str, list[dict[str, str]]] = {}
    known = {(row["source_key"], row["relation_label"], row["target_key"]) for row in positives}
    for row in positives:
        targets_by_type.setdefault(row["target_type"], []).append(row)
    negatives: list[dict[str, str]] = []
    for row in positives:
        candidates = targets_by_type.get(row["target_type"], [])
        if len(candidates) < 2:
            continue
        made = 0
        attempts = 0
        while made < per_positive and attempts < per_positive * 50:
            attempts += 1
            target = rng.choice(candidates)
            target_key = target["target_key"]
            key = (row["source_key"], row["relation_label"], target_key)
            if target_key == row["target_key"] or key in known:
                continue
            negative = dict(row)
            negative["triple_id"] = f"PRENEG_{len(negatives) + 1:07d}"
            negative["target_key"] = target_key
            negative["target_type"] = target["target_type"]
            negative["target_id"] = target["target_id"]
            negative["target_name"] = target["target_name"]
            negative["confidence_score"] = "0.00"
            negative["label"] = "0"
            negative["source_kind"] = "public_biomed_typed_corruption"
            negative["source_row_id"] = row["triple_id"]
            negatives.append(negative)
            known.add(key)
            made += 1
    return negatives


def build_pretraining_data(
    sources_dir: Path,
    output_dir: Path,
    training_file: Path,
    seed: int = 13,
    negatives_per_positive: int = 1,
    include_gtrace_train: Path | None = None,
) -> PretrainingSummary:
    positives = _read_source_triples(sources_dir)
    if not positives:
        raise FileNotFoundError(f"no pretraining TSV rows found under {sources_dir}")
    negatives = _sample_pretraining_negatives(positives, negatives_per_positive, seed)
    rows = positives + negatives
    if include_gtrace_train:
        rows.extend(read_tsv(include_gtrace_train))
    random.Random(seed).shuffle(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(output_dir / "pretraining_positive_triples.tsv", positives, TRIPLE_FIELDS)
    write_tsv(output_dir / "pretraining_sampled_negative_triples.tsv", negatives, TRIPLE_FIELDS)
    write_tsv(training_file, rows, TRIPLE_FIELDS)
    metadata = {
        "schema_version": "gtrace-biomed-pretraining-v0.1",
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "sources_dir": str(sources_dir),
        "training_file": str(training_file),
        "include_gtrace_train": str(include_gtrace_train) if include_gtrace_train else "",
        "negatives_per_positive": negatives_per_positive,
        "counts": {
            "positives": len(positives),
            "sampled_negatives": len(negatives),
            "training_rows": len(rows),
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return PretrainingSummary(
        output_dir=output_dir,
        training_file=training_file,
        positives=len(positives),
        sampled_negatives=len(negatives),
        training_rows=len(rows),
    )


def extend_training_vocab_from_triples(data_dir: Path, triple_file: Path) -> VocabExtensionSummary:
    """Extend local training vocab files with entities/relations in a triple TSV.

    This is meant for public KG pretraining data. The generated vocab files are
    local training artifacts under `local_builder/training_data/` and are not
    written to the public G-TRACE release.
    """
    entity_path = data_dir / "entity_vocabulary.tsv"
    relation_path = data_dir / "relation_vocabulary.tsv"
    entities = read_tsv(entity_path)
    relations = read_tsv(relation_path)
    triples = read_tsv(triple_file)

    entity_by_key = {row["entity_key"]: row for row in entities}
    relation_by_label = {row["relation_label"]: row for row in relations}
    added_entities = 0
    added_relations = 0

    for row in triples:
        for prefix in ("source", "target"):
            key = row.get(f"{prefix}_key", "")
            if not key or key in entity_by_key:
                continue
            entity = {
                "entity_key": key,
                "entity_type": row.get(f"{prefix}_type", ""),
                "entity_id": row.get(f"{prefix}_id", ""),
                "entity_name": row.get(f"{prefix}_name", "") or row.get(f"{prefix}_id", ""),
                "origin": "public_biomed_pretraining",
            }
            entity_by_key[key] = entity
            entities.append(entity)
            added_entities += 1

        label = row.get("relation_label", "")
        if label and label not in relation_by_label:
            source_type, predicate, target_type = _split_relation_label(label)
            relation = {
                "relation_label": label,
                "source_type": source_type,
                "predicate": predicate,
                "target_type": target_type,
                "positive_count": "0",
                "negative_count": "0",
            }
            relation_by_label[label] = relation
            relations.append(relation)
            added_relations += 1

    pos_counts: dict[str, int] = {}
    neg_counts: dict[str, int] = {}
    for row in triples:
        label = row.get("relation_label", "")
        if not label or label not in relation_by_label:
            continue
        if row.get("label") == "1":
            pos_counts[label] = pos_counts.get(label, 0) + 1
        else:
            neg_counts[label] = neg_counts.get(label, 0) + 1
    for label, relation in relation_by_label.items():
        if label in pos_counts:
            relation["positive_count"] = str(int(relation.get("positive_count", "0") or 0) + pos_counts[label])
        if label in neg_counts:
            relation["negative_count"] = str(int(relation.get("negative_count", "0") or 0) + neg_counts[label])

    entities.sort(key=lambda row: (row.get("entity_type", ""), row.get("entity_key", "")))
    relations.sort(key=lambda row: row.get("relation_label", ""))
    write_tsv(entity_path, entities, VOCAB_ENTITY_FIELDS)
    write_tsv(relation_path, relations, VOCAB_RELATION_FIELDS)
    return VocabExtensionSummary(
        entity_vocabulary=entity_path,
        relation_vocabulary=relation_path,
        added_entities=added_entities,
        added_relations=added_relations,
        total_entities=len(entities),
        total_relations=len(relations),
    )


def _split_relation_label(label: str) -> tuple[str, str, str]:
    parts = label.split("|", 2)
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    return "", label, ""
