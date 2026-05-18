from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from .schema import node_key, relation_label
from .tsv import safe_float, split_pipe, read_tsv, write_tsv


EDGE_FILES = (
    "gene_gene_edges.tsv",
    "gene_cell_edges.tsv",
    "cell_cell_edges.tsv",
    "gene_disease_stage_edges.tsv",
    "cell_disease_stage_edges.tsv",
    "pathway_gene_edges.tsv",
    "pathway_stage_edges.tsv",
)

SCORE_FIELDS = [
    "candidate_id",
    "relation_table",
    "source_key",
    "relation_label",
    "target_key",
    "disease_stage_id",
    "cell_context",
    "kgfm_score",
    "kgfm_rank",
    "model_version",
    "scored_at",
    "feature_summary",
]


@dataclass
class ScoreSummary:
    rows: int
    output: Path


class LightweightKGFM:
    """Explainable scorer that mirrors KGPFN context ingredients.

    This is not a neural KGPFN checkpoint. It is a stable local inference layer
    with the same data contract: relation-level global context, k-hop local
    context, relation graph interactions, and candidate scoring.
    """

    def __init__(self, model_config: dict[str, object], release_dir: Path, work_dir: Path, hops: int = 3):
        self.config = model_config
        self.model_version = str(model_config.get("model_version", "gtrace-kgfm-light"))
        self.weights: dict[str, float] = {
            key: float(value)
            for key, value in dict(model_config.get("weights", {})).items()
        }
        self.defaults: dict[str, float] = {
            key: float(value)
            for key, value in dict(model_config.get("defaults", {})).items()
        }
        self.hops = hops
        self.edges = self._load_context_edges(release_dir, work_dir)
        self.adjacency = self._build_adjacency(self.edges)
        self.relation_counts = Counter(relation_label(edge) for edge in self.edges)
        self.stage_relation_counts = Counter(
            (relation_label(edge), edge.get("disease_stage_id", "")) for edge in self.edges
        )
        self.source_relation_counts = Counter(
            (node_key(edge.get("source_type", ""), edge.get("source_id", "")), relation_label(edge))
            for edge in self.edges
        )
        self.target_relation_counts = Counter(
            (node_key(edge.get("target_type", ""), edge.get("target_id", "")), relation_label(edge))
            for edge in self.edges
        )
        self.relation_graph = self._build_relation_graph(self.edges)
        self.max_relation_support = max(
            1,
            int(self.defaults.get("max_relation_support", 100)),
            max(self.relation_counts.values(), default=1),
        )

    @staticmethod
    def _load_context_edges(release_dir: Path, work_dir: Path) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        for filename in EDGE_FILES:
            for row in read_tsv(release_dir / filename):
                copy = dict(row)
                copy["relation_table"] = filename
                rows.append(copy)
        for row in read_tsv(work_dir / "confirmed_edges.tsv"):
            rows.append(dict(row))
        return [row for row in rows if row.get("source_id") and row.get("target_id")]

    @staticmethod
    def _build_adjacency(edges: list[dict[str, str]]) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for row in edges:
            source = node_key(row.get("source_type", ""), row.get("source_id", ""))
            target = node_key(row.get("target_type", ""), row.get("target_id", ""))
            if source and target:
                adjacency[source].add(target)
                adjacency[target].add(source)
        return adjacency

    @staticmethod
    def _build_relation_graph(edges: list[dict[str, str]]) -> dict[str, set[str]]:
        by_head: dict[str, set[str]] = defaultdict(set)
        by_tail: dict[str, set[str]] = defaultdict(set)
        graph: dict[str, set[str]] = defaultdict(set)
        for row in edges:
            rel = relation_label(row)
            head = node_key(row.get("source_type", ""), row.get("source_id", ""))
            tail = node_key(row.get("target_type", ""), row.get("target_id", ""))
            by_head[head].add(rel)
            by_tail[tail].add(rel)
        # KGPFN-style relation graph interactions: h2h, t2t, h2t, and t2h.
        for rels in list(by_head.values()) + list(by_tail.values()):
            self_pairs = list(rels)
            for left in self_pairs:
                for right in self_pairs:
                    if left != right:
                        graph[left].add(right)
        for entity in set(by_head) | set(by_tail):
            for head_rel in by_head.get(entity, set()):
                for tail_rel in by_tail.get(entity, set()):
                    if head_rel != tail_rel:
                        graph[head_rel].add(tail_rel)
                        graph[tail_rel].add(head_rel)
        return graph

    def _khop_neighbors(self, start: str) -> set[str]:
        if not start:
            return set()
        seen = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        while queue:
            node, depth = queue.popleft()
            if depth >= self.hops:
                continue
            for neighbor in self.adjacency.get(node, set()):
                if neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, depth + 1))
        seen.discard(start)
        return seen

    def _bounded_log(self, value: int, maximum: int) -> float:
        if value <= 0:
            return 0.0
        return min(1.0, math.log1p(value) / math.log1p(max(1, maximum)))

    def _features(self, row: dict[str, str]) -> dict[str, float]:
        rel = relation_label(row)
        source = node_key(row.get("source_type", ""), row.get("source_id", ""))
        target = node_key(row.get("target_type", ""), row.get("target_id", ""))
        evidence_ids = split_pipe(row.get("evidence_ids", ""))
        source_neighbors = self._khop_neighbors(source)
        target_neighbors = self._khop_neighbors(target)
        union = source_neighbors | target_neighbors
        overlap = (len(source_neighbors & target_neighbors) / len(union)) if union else 0.0
        relation_support = self.relation_counts.get(rel, 0)
        stage_support = self.stage_relation_counts.get((rel, row.get("disease_stage_id", "")), 0)
        source_support = self.source_relation_counts.get((source, rel), 0)
        target_support = self.target_relation_counts.get((target, rel), 0)
        relation_neighbors = self.relation_graph.get(rel, set())
        nearby_relation_count = 0
        for context_edge in self.edges:
            context_source = node_key(context_edge.get("source_type", ""), context_edge.get("source_id", ""))
            context_target = node_key(context_edge.get("target_type", ""), context_edge.get("target_id", ""))
            if context_source == source or context_target == target:
                if relation_label(context_edge) in relation_neighbors:
                    nearby_relation_count += 1
        return {
            "evidence_confidence": safe_float(
                row.get("confidence_score", ""),
                self.defaults.get("unknown_confidence", 0.35),
            ),
            "evidence_count": min(1.0, len(evidence_ids) / self.defaults.get("max_evidence_count", 10.0)),
            "global_relation_support": self._bounded_log(relation_support, self.max_relation_support),
            "stage_context_support": self._bounded_log(stage_support, max(1, relation_support)),
            "local_source_relation_support": self._bounded_log(source_support, max(1, relation_support)),
            "local_target_relation_support": self._bounded_log(target_support, max(1, relation_support)),
            "local_neighborhood_overlap": overlap,
            "relation_graph_support": self._bounded_log(nearby_relation_count, 25),
        }

    def score_row(self, row: dict[str, str]) -> tuple[float, dict[str, float]]:
        features = self._features(row)
        score = 0.0
        for name, value in features.items():
            score += self.weights.get(name, 0.0) * value
        return max(0.0, min(1.0, score)), features


def load_model_config(model_path: Path) -> dict[str, object]:
    with model_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def score_candidates(
    release_dir: Path,
    work_dir: Path,
    output_dir: Path,
    model_path: Path,
    hops: int,
    scored_at: str,
) -> ScoreSummary:
    model = LightweightKGFM(load_model_config(model_path), release_dir, work_dir, hops=hops)
    candidates = read_tsv(work_dir / "scoring_candidates.tsv") or read_tsv(work_dir / "candidate_edges.tsv")
    scored_rows: list[dict[str, str]] = []
    for row in candidates:
        score, features = model.score_row(row)
        source = node_key(row.get("source_type", ""), row.get("source_id", ""))
        target = node_key(row.get("target_type", ""), row.get("target_id", ""))
        scored_rows.append(
            {
                "candidate_id": row.get("candidate_id", ""),
                "relation_table": row.get("relation_table", ""),
                "source_key": source,
                "relation_label": relation_label(row),
                "target_key": target,
                "disease_stage_id": row.get("disease_stage_id", ""),
                "cell_context": row.get("cell_context", ""),
                "kgfm_score": f"{score:.4f}",
                "kgfm_rank": "0",
                "model_version": model.model_version,
                "scored_at": scored_at,
                "feature_summary": json.dumps(features, sort_keys=True, separators=(",", ":")),
            }
        )
    scored_rows.sort(key=lambda item: (-safe_float(item["kgfm_score"]), item["candidate_id"]))
    for rank, row in enumerate(scored_rows, start=1):
        row["kgfm_rank"] = str(rank)
    output = output_dir / "kgfm_scores.tsv"
    write_tsv(output, scored_rows, SCORE_FIELDS)
    return ScoreSummary(rows=len(scored_rows), output=output)
