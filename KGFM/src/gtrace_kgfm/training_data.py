from __future__ import annotations

import datetime as dt
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .model import EDGE_FILES
from .schema import node_key, relation_label
from .tsv import normalize_text, read_tsv, safe_float, write_tsv


TRIPLE_FIELDS = [
    "triple_id",
    "source_key",
    "source_type",
    "source_id",
    "source_name",
    "relation_label",
    "predicate",
    "target_key",
    "target_type",
    "target_id",
    "target_name",
    "disease_stage_id",
    "cell_context",
    "confidence_score",
    "label",
    "source_table",
    "source_kind",
    "source_row_id",
]

VOCAB_ENTITY_FIELDS = ["entity_key", "entity_type", "entity_id", "entity_name", "origin"]
VOCAB_RELATION_FIELDS = ["relation_label", "source_type", "predicate", "target_type", "positive_count", "negative_count"]
UNKNOWN_RELATION_LABEL = "Any|unknown|Any"


@dataclass
class TrainingDataSummary:
    output_dir: Path
    positives: int
    hard_negatives: int
    sampled_negatives: int
    confidence_matched_negatives: int
    candidates: int
    train_rows: int
    valid_rows: int
    test_rows: int
    entity_holdout_rows: int
    relation_holdout_eval_rows: int


def _release_nodes(release_dir: Path) -> list[dict[str, str]]:
    specs = [
        ("gene_nodes.tsv", "Gene", "gene_id", "hgnc_symbol"),
        ("cell_nodes.tsv", "Cell", "cell_id", "cell_name"),
        ("disease_stage_nodes.tsv", "DiseaseStage", "disease_stage_id", "english_name"),
        ("pathway_nodes.tsv", "Pathway", "pathway_id", "pathway_name"),
    ]
    rows: list[dict[str, str]] = []
    for filename, node_type, id_field, name_field in specs:
        for row in read_tsv(release_dir / filename):
            rows.append(
                {
                    "entity_key": node_key(node_type, row.get(id_field, "")),
                    "entity_type": node_type,
                    "entity_id": row.get(id_field, ""),
                    "entity_name": row.get(name_field, ""),
                    "origin": "gtrace_release",
                }
            )
    for node_type in ("Gene", "Cell", "DiseaseStage", "Pathway"):
        rows.append(
            {
                "entity_key": f"{node_type}:<UNK>",
                "entity_type": node_type,
                "entity_id": "<UNK>",
                "entity_name": f"Unknown {node_type}",
                "origin": "reserved_unknown",
            }
        )
    return rows


def _edge_to_triple(row: dict[str, str], triple_id: str, label: str, source_table: str, source_kind: str) -> dict[str, str]:
    source_type = row.get("source_type", "")
    target_type = row.get("target_type", "")
    source_id = row.get("source_id", "")
    target_id = row.get("target_id", "")
    return {
        "triple_id": triple_id,
        "source_key": node_key(source_type, source_id),
        "source_type": source_type,
        "source_id": source_id,
        "source_name": row.get("source_name", ""),
        "relation_label": relation_label(row),
        "predicate": row.get("predicate", ""),
        "target_key": node_key(target_type, target_id),
        "target_type": target_type,
        "target_id": target_id,
        "target_name": row.get("target_name", ""),
        "disease_stage_id": row.get("disease_stage_id", ""),
        "cell_context": row.get("cell_context", ""),
        "confidence_score": row.get("confidence_score", ""),
        "label": label,
        "source_table": source_table,
        "source_kind": source_kind,
        "source_row_id": row.get("edge_id", "") or row.get("candidate_id", ""),
    }


def _candidate_to_triple(row: dict[str, str], triple_id: str, source_table: str) -> dict[str, str] | None:
    if row.get("subject_type") and row.get("object_type"):
        source_type = row.get("subject_type", "")
        target_type = row.get("object_type", "")
        source_id = row.get("subject_id", "")
        target_id = row.get("object_id", "")
        source_name = row.get("subject_name", "")
        target_name = row.get("object_name", "")
    else:
        source_type = "Gene"
        target_type = "Cell"
        source_id = row.get("subject_id", "")
        target_id = row.get("object_id", "")
        source_name = row.get("subject_name", "")
        target_name = row.get("object_name", "")
    if not source_id or not target_id or not row.get("predicate"):
        return None
    edge_row = {
        "source_type": source_type,
        "source_id": source_id,
        "source_name": source_name,
        "predicate": row.get("predicate", ""),
        "target_type": target_type,
        "target_id": target_id,
        "target_name": target_name,
        "disease_stage_id": row.get("stage_id") or row.get("stage_scope", ""),
        "cell_context": row.get("cell_context", ""),
        "confidence_score": "",
        "candidate_id": row.get("candidate_id", ""),
    }
    return _edge_to_triple(edge_row, triple_id, "", source_table, "candidate_unlabeled")


def _load_positive_triples(release_dir: Path) -> list[dict[str, str]]:
    triples: list[dict[str, str]] = []
    for filename in EDGE_FILES:
        for row in read_tsv(release_dir / filename):
            if not row.get("source_id") or not row.get("target_id"):
                continue
            triples.append(_edge_to_triple(row, f"POS_{len(triples) + 1:07d}", "1", filename, "release_reviewed"))
    return triples


def _load_rejected_triples(repo_root: Path) -> list[dict[str, str]]:
    rejected_path = repo_root / "data" / "curation" / "rejected_relations_archive.tsv"
    triples: list[dict[str, str]] = []
    for row in read_tsv(rejected_path):
        if not row.get("source_id") or not row.get("target_id"):
            continue
        triples.append(
            _edge_to_triple(
                row,
                f"HNEG_{len(triples) + 1:07d}",
                "0",
                row.get("relation_table", "rejected_relations_archive.tsv"),
                "curator_rejected",
            )
        )
    return triples


def _load_candidate_triples(repo_root: Path, max_candidates: int = 0) -> list[dict[str, str]]:
    candidate_paths = [
        repo_root / "data" / "corpus" / "rule_candidate_edges.tsv",
        repo_root / "data" / "fulltext" / "fulltext_candidate_edges.tsv",
        repo_root / "data" / "corpus" / "multitype_candidate_edges.tsv",
    ]
    triples: list[dict[str, str]] = []
    for path in candidate_paths:
        for row in read_tsv(path):
            triple = _candidate_to_triple(row, f"CAND_{len(triples) + 1:07d}", path.name)
            if triple:
                triples.append(triple)
            if max_candidates and len(triples) >= max_candidates:
                return triples
    return triples


def _known_positive_keys(positives: list[dict[str, str]]) -> set[tuple[str, str, str]]:
    return {(row["source_key"], row["relation_label"], row["target_key"]) for row in positives}


def _sample_negatives(
    positives: list[dict[str, str]],
    entities_by_type: dict[str, list[dict[str, str]]],
    per_positive: int,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    known = _known_positive_keys(positives)
    negatives: list[dict[str, str]] = []
    for row in positives:
        candidates = entities_by_type.get(row["target_type"], [])
        if not candidates:
            continue
        attempts = 0
        made = 0
        while made < per_positive and attempts < per_positive * 50:
            attempts += 1
            target = rng.choice(candidates)
            target_key = target["entity_key"]
            key = (row["source_key"], row["relation_label"], target_key)
            if target_key == row["target_key"] or key in known:
                continue
            neg = dict(row)
            neg["triple_id"] = f"SNEG_{len(negatives) + 1:07d}"
            neg["target_key"] = target_key
            neg["target_type"] = target["entity_type"]
            neg["target_id"] = target["entity_id"]
            neg["target_name"] = target["entity_name"]
            neg["confidence_score"] = "0.00"
            neg["label"] = "0"
            neg["source_kind"] = "sampled_type_corruption"
            neg["source_row_id"] = row["triple_id"]
            negatives.append(neg)
            known.add(key)
            made += 1
    return negatives


def _confidence_matched_negatives(
    positives: list[dict[str, str]],
    entities_by_type: dict[str, list[dict[str, str]]],
    per_positive: int,
    seed: int,
) -> list[dict[str, str]]:
    rng = random.Random(seed)
    known = _known_positive_keys(positives)
    negatives: list[dict[str, str]] = []
    for row in positives:
        candidates = entities_by_type.get(row["target_type"], [])
        if not candidates:
            continue
        attempts = 0
        made = 0
        while made < per_positive and attempts < per_positive * 60:
            attempts += 1
            target = rng.choice(candidates)
            target_key = target["entity_key"]
            key = (row["source_key"], row["relation_label"], target_key)
            if target_key == row["target_key"] or key in known:
                continue
            neg = dict(row)
            neg["triple_id"] = f"CMNEG_{len(negatives) + 1:07d}"
            neg["target_key"] = target_key
            neg["target_type"] = target["entity_type"]
            neg["target_id"] = target["entity_id"]
            neg["target_name"] = target["entity_name"]
            neg["label"] = "0"
            neg["source_kind"] = "confidence_matched_type_corruption"
            neg["source_row_id"] = row["triple_id"]
            negatives.append(neg)
            known.add(key)
            made += 1
    return negatives


def _shuffle_split(rows: list[dict[str, str]], seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    train_end = int(n * 0.8)
    valid_end = int(n * 0.9)
    return shuffled[:train_end], shuffled[train_end:valid_end], shuffled[valid_end:]


def _entity_holdout(rows: list[dict[str, str]], entity_keys: list[str], seed: int, fraction: float = 0.15) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rng = random.Random(seed)
    keys = list(entity_keys)
    rng.shuffle(keys)
    holdout = set(keys[: max(1, int(len(keys) * fraction))])
    train = [row for row in rows if row["source_key"] not in holdout and row["target_key"] not in holdout]
    eval_rows = [row for row in rows if row["source_key"] in holdout or row["target_key"] in holdout]
    return train, eval_rows


def _relation_holdout(rows: list[dict[str, str]], seed: int, min_positive: int = 10) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    positives_by_relation: dict[str, list[dict[str, str]]] = defaultdict(list)
    negatives_by_relation: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["label"] == "1":
            positives_by_relation[row["relation_label"]].append(row)
        else:
            negatives_by_relation[row["relation_label"]].append(row)
    eligible = [relation for relation, items in positives_by_relation.items() if len(items) >= min_positive]
    random.Random(seed).shuffle(eligible)
    held_relations = set(eligible[: max(1, min(3, len(eligible)))])
    train = [row for row in rows if row["relation_label"] not in held_relations]
    support: list[dict[str, str]] = []
    eval_rows: list[dict[str, str]] = []
    for relation in held_relations:
        pos = positives_by_relation[relation]
        neg = negatives_by_relation.get(relation, [])
        pos_support_n = min(20, max(1, len(pos) // 2))
        neg_support_n = min(60, max(0, len(neg) // 2))
        support.extend(pos[:pos_support_n])
        support.extend(neg[:neg_support_n])
        eval_rows.extend(pos[pos_support_n:])
        eval_rows.extend(neg[neg_support_n:])
    return train, support, eval_rows


def _relation_vocab(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    pos = Counter(row["relation_label"] for row in rows if row["label"] == "1")
    neg = Counter(row["relation_label"] for row in rows if row["label"] == "0")
    labels = sorted(set(pos) | set(neg))
    if UNKNOWN_RELATION_LABEL not in labels:
        labels.append(UNKNOWN_RELATION_LABEL)
    vocab = []
    for label in labels:
        source_type, predicate, target_type = label.split("|", 2)
        vocab.append(
            {
                "relation_label": label,
                "source_type": source_type,
                "predicate": predicate,
                "target_type": target_type,
                "positive_count": str(pos.get(label, 0)),
                "negative_count": str(neg.get(label, 0)),
            }
        )
    return vocab


def _write_model_card(output_dir: Path, summary: TrainingDataSummary) -> None:
    text = f"""# G-TRACE KGPFN-light Training Data

Generated: {dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()}

This directory contains local training data for the G-TRACE neural KGPFN-light
prototype. Release edges are positive examples, curator-rejected archived edges
are hard negatives, and sampled negatives are typed corruptions that avoid known
positive triples.

The relation-holdout split is designed to test in-context transfer. Its support
file supplies relation-specific examples; its eval file should be scored without
training on the held-out relation.

Counts:

- positives: {summary.positives}
- hard negatives: {summary.hard_negatives}
- sampled negatives: {summary.sampled_negatives}
- confidence-matched negatives: {summary.confidence_matched_negatives}
- unlabeled candidates: {summary.candidates}
- train rows: {summary.train_rows}
- valid rows: {summary.valid_rows}
- test rows: {summary.test_rows}
- entity holdout eval rows: {summary.entity_holdout_rows}
- relation holdout eval rows: {summary.relation_holdout_eval_rows}
"""
    (output_dir / "MODEL_CARD.md").write_text(text, encoding="utf-8")


def build_training_data(
    repo_root: Path,
    output_dir: Path,
    seed: int = 13,
    negatives_per_positive: int = 1,
    confidence_matched_per_positive: int = 1,
    max_candidates: int = 0,
) -> TrainingDataSummary:
    release_dir = repo_root / "data" / "release"
    output_dir.mkdir(parents=True, exist_ok=True)

    entity_vocab = _release_nodes(release_dir)
    entities_by_type: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in entity_vocab:
        if row["entity_id"] != "<UNK>":
            entities_by_type[row["entity_type"]].append(row)

    positives = _load_positive_triples(release_dir)
    hard_negatives = _load_rejected_triples(repo_root)
    sampled_negatives = _sample_negatives(positives, entities_by_type, negatives_per_positive, seed)
    confidence_matched_negatives = _confidence_matched_negatives(
        positives,
        entities_by_type,
        confidence_matched_per_positive,
        seed + 101,
    )
    candidates = _load_candidate_triples(repo_root, max_candidates=max_candidates)

    labeled = positives + hard_negatives + sampled_negatives + confidence_matched_negatives
    train, valid, test = _shuffle_split(labeled, seed)
    train_entity, entity_eval = _entity_holdout(labeled, [row["entity_key"] for row in entity_vocab if row["entity_id"] != "<UNK>"], seed)
    train_relation, relation_support, relation_eval = _relation_holdout(labeled, seed)

    write_tsv(output_dir / "entity_vocabulary.tsv", entity_vocab, VOCAB_ENTITY_FIELDS)
    write_tsv(output_dir / "relation_vocabulary.tsv", _relation_vocab(labeled), VOCAB_RELATION_FIELDS)
    write_tsv(output_dir / "positive_triples.tsv", positives, TRIPLE_FIELDS)
    write_tsv(output_dir / "hard_negative_triples.tsv", hard_negatives, TRIPLE_FIELDS)
    write_tsv(output_dir / "sampled_negative_triples.tsv", sampled_negatives, TRIPLE_FIELDS)
    write_tsv(output_dir / "confidence_matched_negative_triples.tsv", confidence_matched_negatives, TRIPLE_FIELDS)
    write_tsv(output_dir / "candidate_triples.tsv", candidates, TRIPLE_FIELDS)
    write_tsv(output_dir / "train.tsv", train, TRIPLE_FIELDS)
    write_tsv(output_dir / "valid.tsv", valid, TRIPLE_FIELDS)
    write_tsv(output_dir / "test.tsv", test, TRIPLE_FIELDS)
    write_tsv(output_dir / "entity_holdout_train.tsv", train_entity, TRIPLE_FIELDS)
    write_tsv(output_dir / "entity_holdout_eval.tsv", entity_eval, TRIPLE_FIELDS)
    write_tsv(output_dir / "relation_holdout_train.tsv", train_relation, TRIPLE_FIELDS)
    write_tsv(output_dir / "relation_holdout_support.tsv", relation_support, TRIPLE_FIELDS)
    write_tsv(output_dir / "relation_holdout_eval.tsv", relation_eval, TRIPLE_FIELDS)

    summary = TrainingDataSummary(
        output_dir=output_dir,
        positives=len(positives),
        hard_negatives=len(hard_negatives),
        sampled_negatives=len(sampled_negatives),
        confidence_matched_negatives=len(confidence_matched_negatives),
        candidates=len(candidates),
        train_rows=len(train),
        valid_rows=len(valid),
        test_rows=len(test),
        entity_holdout_rows=len(entity_eval),
        relation_holdout_eval_rows=len(relation_eval),
    )
    metadata = {
        "schema_version": "gtrace-kgpfn-light-data-v0.1",
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "seed": seed,
        "negatives_per_positive": negatives_per_positive,
        "confidence_matched_per_positive": confidence_matched_per_positive,
        "counts": summary.__dict__ | {"output_dir": str(output_dir)},
        "official_kgpfn_repo": "https://github.com/HKUST-KnowComp/KGPFN",
        "candidate_note": "candidate_triples.tsv is unlabeled and is not used as training truth by default.",
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_model_card(output_dir, summary)
    return summary
