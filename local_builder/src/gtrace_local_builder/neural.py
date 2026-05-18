from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model import EDGE_FILES, SCORE_FIELDS
from .schema import node_key, relation_label
from .training_data import UNKNOWN_RELATION_LABEL
from .tsv import read_tsv, safe_float, write_tsv

NUMERIC_FEATURES = [
    "evidence_confidence",
    "source_degree",
    "target_degree",
    "relation_support",
    "has_stage_context",
    "has_cell_context",
]
DEFAULT_UNKNOWN_CONFIDENCE = 0.35


def require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "PyTorch is not installed. Create/activate local_builder/.venv and install torch, "
            "or use --backend explainable."
        ) from exc
    return torch, nn, F


@dataclass
class TrainSummary:
    checkpoint: Path
    metrics_path: Path
    train_rows: int
    valid_rows: int
    epochs: int
    final_loss: float


@dataclass
class EvalSummary:
    metrics_path: Path
    metrics: dict[str, Any]


@dataclass
class ContextCacheSummary:
    output_dir: Path
    splits: dict[str, dict[str, int]]
    shard_size: int


class KGPFNLightModule:
    """Namespace wrapper so importing this module does not require torch."""

    @staticmethod
    def build(
        num_entities: int,
        num_relations: int,
        rel_adj: list[list[float]],
        hidden_dim: int,
        heads: int,
        semantic_dim: int | None = None,
        numeric_dim: int = len(NUMERIC_FEATURES),
        relation_dropout: float = 0.0,
    ):
        torch, nn, F = require_torch()
        semantic_dim = semantic_dim or hidden_dim

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.entity_emb = nn.Embedding(num_entities, hidden_dim)
                self.relation_emb = nn.Embedding(num_relations, hidden_dim)
                self.label_emb = nn.Embedding(2, hidden_dim)
                self.rel_mp = nn.Linear(hidden_dim, hidden_dim)
                self.semantic_proj = nn.Linear(semantic_dim, hidden_dim)
                self.relation_semantic_proj = nn.Linear(semantic_dim, hidden_dim)
                self.numeric_proj = nn.Linear(numeric_dim, hidden_dim)
                self.feature_attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
                self.sample_attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True)
                self.out = nn.Sequential(
                    nn.Linear(hidden_dim * 3, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim, 1),
                )
                self.evidence_residual = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
                self.relation_dropout = relation_dropout
                self.register_buffer("rel_adj", torch.tensor(rel_adj, dtype=torch.float32))

            def relation_context(self, rel_ids, relation_semantic):
                base = self.relation_emb.weight
                agg = self.rel_adj.to(base.device) @ base
                contextual = base + self.rel_mp(agg)
                rel_token = contextual[rel_ids]
                if self.training and self.relation_dropout > 0:
                    keep = torch.rand(rel_token.shape[0], 1, device=rel_token.device) >= self.relation_dropout
                    rel_token = rel_token * keep.float()
                rel_text = self.relation_semantic_proj(relation_semantic.float())
                return rel_token + rel_text

            def encode_triple(self, heads, rels, tails, local_ids, local_mask, semantic, relation_semantic, numeric):
                h = self.entity_emb(heads)
                r = self.relation_context(rels, relation_semantic)
                t = self.entity_emb(tails)
                local = self.entity_emb(local_ids.clamp_min(0))
                mask = local_mask.unsqueeze(-1).float()
                denom = mask.sum(dim=1).clamp_min(1.0)
                local_mean = (local * mask).sum(dim=1) / denom
                interaction = h * r * t
                semantic_token = self.semantic_proj(semantic.float())
                numeric_token = self.numeric_proj(numeric.float())
                tokens = torch.stack([h, r, t, local_mean, interaction, semantic_token, numeric_token], dim=1)
                encoded, _ = self.feature_attn(tokens, tokens, tokens, need_weights=False)
                return encoded.mean(dim=1)

            def forward(self, batch):
                query = self.encode_triple(
                    batch["head"],
                    batch["relation"],
                    batch["tail"],
                    batch["local_ids"],
                    batch["local_mask"],
                    batch["semantic"],
                    batch["relation_semantic"],
                    batch["numeric"],
                )
                bsz, ctx_len = batch["context_head"].shape
                flat_context = self.encode_triple(
                    batch["context_head"].reshape(-1),
                    batch["context_relation"].reshape(-1),
                    batch["context_tail"].reshape(-1),
                    batch["context_local_ids"].reshape(bsz * ctx_len, -1),
                    batch["context_local_mask"].reshape(bsz * ctx_len, -1),
                    batch["context_semantic"].reshape(bsz * ctx_len, -1),
                    batch["context_relation_semantic"].reshape(bsz * ctx_len, -1),
                    batch["context_numeric"].reshape(bsz * ctx_len, -1),
                ).reshape(bsz, ctx_len, -1)
                ctx_labels = self.label_emb(batch["context_label"].clamp(0, 1))
                context = flat_context + ctx_labels
                context_mask = batch["context_mask"].unsqueeze(-1).float()
                prototype = (context * context_mask).sum(dim=1) / context_mask.sum(dim=1).clamp_min(1.0)
                attended, _ = self.sample_attn(
                    query.unsqueeze(1),
                    context,
                    context,
                    key_padding_mask=~batch["context_mask"],
                    need_weights=False,
                )
                logits = self.out(torch.cat([query, attended.squeeze(1), prototype], dim=1)).squeeze(-1)
                evidence = batch["numeric"][:, 0].clamp(0.02, 0.98)
                return logits + self.evidence_residual * torch.logit(evidence)

        return _Model()


def _load_vocab(data_dir: Path) -> tuple[dict[str, int], dict[str, int], dict[str, str], list[dict[str, str]], list[dict[str, str]]]:
    entities = read_tsv(data_dir / "entity_vocabulary.tsv")
    relations = read_tsv(data_dir / "relation_vocabulary.tsv")
    entity_to_id = {row["entity_key"]: idx for idx, row in enumerate(entities)}
    relation_to_id = {row["relation_label"]: idx for idx, row in enumerate(relations)}
    unknown_by_type = {
        row["entity_type"]: row["entity_key"]
        for row in entities
        if row.get("entity_id") == "<UNK>"
    }
    return entity_to_id, relation_to_id, unknown_by_type, entities, relations


def _entity_id(row: dict[str, str], field: str, entity_to_id: dict[str, int], unknown_by_type: dict[str, str]) -> int:
    key = row[field]
    if key in entity_to_id:
        return entity_to_id[key]
    type_field = "source_type" if field == "source_key" else "target_type"
    return entity_to_id[unknown_by_type[row[type_field]]]


def _relation_id(row: dict[str, str], relation_to_id: dict[str, int]) -> int:
    return relation_to_id.get(row["relation_label"], relation_to_id.get(UNKNOWN_RELATION_LABEL, 0))


def _positive_edges(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [row for row in rows if row.get("label") == "1"]


def _bounded_log(value: int, maximum: int) -> float:
    if value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(max(1, maximum)))


def _raw_confidence(row: dict[str, str]) -> float | None:
    value = (row.get("confidence_score", "") or "").strip()
    if value == "":
        return None
    return max(0.0, min(1.0, safe_float(value, 0.0)))


def _model_confidence(row: dict[str, str]) -> float:
    raw = _raw_confidence(row)
    return DEFAULT_UNKNOWN_CONFIDENCE if raw is None else raw


def _tokens(text: str) -> list[str]:
    return [token for token in text.casefold().replace("|", " ").replace("/", " ").replace(":", " ").split() if token]


def _hash_text_vector(text: str, dim: int) -> list[float]:
    vec = [0.0 for _ in range(dim)]
    tokens = _tokens(text)
    if not tokens:
        return vec
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[bucket] += sign
    scale = math.sqrt(len(tokens))
    return [value / scale for value in vec]


def _row_semantic_text(row: dict[str, str]) -> str:
    return " ".join(
        value
        for value in (
            row.get("source_type", ""),
            row.get("source_id", ""),
            row.get("source_name", ""),
            row.get("relation_label", ""),
            row.get("predicate", ""),
            row.get("target_type", ""),
            row.get("target_id", ""),
            row.get("target_name", ""),
            row.get("disease_stage_id", ""),
            row.get("cell_context", ""),
        )
        if value
    )


def _relation_semantic_text(row: dict[str, str]) -> str:
    label = row.get("relation_label", "")
    if not label:
        label = relation_label(row)
    return " ".join(
        value
        for value in (
            row.get("source_type", ""),
            row.get("predicate", ""),
            row.get("target_type", ""),
            label,
        )
        if value
    )


def _build_entity_adjacency(rows: list[dict[str, str]], entity_to_id: dict[str, int], unknown_by_type: dict[str, str]) -> dict[int, set[int]]:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for row in _positive_edges(rows):
        head = _entity_id(row, "source_key", entity_to_id, unknown_by_type)
        tail = _entity_id(row, "target_key", entity_to_id, unknown_by_type)
        adjacency[head].add(tail)
        adjacency[tail].add(head)
    return adjacency


def _khop(adjacency: dict[int, set[int]], start: int, hops: int, limit: int) -> list[int]:
    seen = {start}
    queue: deque[tuple[int, int]] = deque([(start, 0)])
    out: list[int] = []
    while queue and len(out) < limit:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        for neighbor in sorted(adjacency.get(node, set())):
            if neighbor in seen:
                continue
            seen.add(neighbor)
            out.append(neighbor)
            queue.append((neighbor, depth + 1))
            if len(out) >= limit:
                break
    return out


def _relation_adj(rows: list[dict[str, str]], relation_to_id: dict[str, int]) -> list[list[float]]:
    n = len(relation_to_id)
    matrix = [[0.0 for _ in range(n)] for _ in range(n)]
    by_head: dict[str, set[str]] = defaultdict(set)
    by_tail: dict[str, set[str]] = defaultdict(set)
    for row in _positive_edges(rows):
        by_head[row["source_key"]].add(row["relation_label"])
        by_tail[row["target_key"]].add(row["relation_label"])
    for rels in list(by_head.values()) + list(by_tail.values()):
        for left in rels:
            for right in rels:
                if left != right:
                    matrix[relation_to_id.get(left, relation_to_id.get(UNKNOWN_RELATION_LABEL, 0))][
                        relation_to_id.get(right, relation_to_id.get(UNKNOWN_RELATION_LABEL, 0))
                    ] = 1.0
    for entity in set(by_head) | set(by_tail):
        for head_rel in by_head.get(entity, set()):
            for tail_rel in by_tail.get(entity, set()):
                if head_rel != tail_rel:
                    head_id = relation_to_id.get(head_rel, relation_to_id.get(UNKNOWN_RELATION_LABEL, 0))
                    tail_id = relation_to_id.get(tail_rel, relation_to_id.get(UNKNOWN_RELATION_LABEL, 0))
                    matrix[head_id][tail_id] = 1.0
                    matrix[tail_id][head_id] = 1.0
    for i in range(n):
        matrix[i][i] = 1.0
        total = sum(matrix[i]) or 1.0
        matrix[i] = [value / total for value in matrix[i]]
    return matrix


def _context_by_relation(rows: list[dict[str, str]], pos_limit: int, neg_limit: int) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    positives: dict[str, list[dict[str, str]]] = defaultdict(list)
    negatives: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("label") == "1":
            positives[row["relation_label"]].append(row)
        else:
            negatives[row["relation_label"]].append(row)
    for relation in set(positives) | set(negatives):
        grouped[relation] = positives.get(relation, [])[:pos_limit] + negatives.get(relation, [])[:neg_limit]
    return grouped


class Tensorizer:
    def __init__(
        self,
        data_dir: Path,
        train_rows: list[dict[str, str]],
        context_rows: list[dict[str, str]] | None = None,
        vocab_override: dict[str, Any] | None = None,
        hops: int = 3,
        local_limit: int = 24,
        pos_context: int = 20,
        neg_context: int = 60,
        semantic_dim: int = 64,
    ) -> None:
        self.torch, _, _ = require_torch()
        if vocab_override:
            self.entity_to_id = vocab_override["entity_to_id"]
            self.relation_to_id = vocab_override["relation_to_id"]
            self.unknown_by_type = vocab_override["unknown_by_type"]
            self.entities = vocab_override["entities"]
            self.relations = vocab_override["relations"]
        else:
            self.entity_to_id, self.relation_to_id, self.unknown_by_type, self.entities, self.relations = _load_vocab(data_dir)
        self.local_limit = local_limit
        self.context_len = max(1, pos_context + neg_context)
        self.semantic_dim = semantic_dim
        graph_rows = train_rows + (context_rows or [])
        self.adjacency = _build_entity_adjacency(graph_rows, self.entity_to_id, self.unknown_by_type)
        self.context_by_relation = _context_by_relation(graph_rows, pos_context, neg_context)
        self.rel_adj = _relation_adj(graph_rows, self.relation_to_id)
        self.degree_counts: dict[int, int] = defaultdict(int)
        self.relation_counts: dict[int, int] = defaultdict(int)
        for edge in _positive_edges(graph_rows):
            head = _entity_id(edge, "source_key", self.entity_to_id, self.unknown_by_type)
            rel = _relation_id(edge, self.relation_to_id)
            tail = _entity_id(edge, "target_key", self.entity_to_id, self.unknown_by_type)
            self.degree_counts[head] += 1
            self.degree_counts[tail] += 1
            self.relation_counts[rel] += 1
        self.max_degree = max(self.degree_counts.values(), default=1)
        self.max_relation_count = max(self.relation_counts.values(), default=1)
        self.hops = hops

    def _local_tensors(self, head: int, tail: int) -> tuple[list[int], list[bool]]:
        local: list[int] = []
        seen: set[int] = set()
        for node in (head, tail):
            for neighbor in _khop(self.adjacency, node, self.hops, self.local_limit):
                if neighbor in seen or neighbor in {head, tail}:
                    continue
                seen.add(neighbor)
                local.append(neighbor)
                if len(local) >= self.local_limit:
                    break
            if len(local) >= self.local_limit:
                break
        mask = [True] * len(local)
        pad = self.local_limit - len(local)
        if pad:
            local.extend([0] * pad)
            mask.extend([False] * pad)
        return local, mask

    def _semantic_vector(self, row: dict[str, str]) -> list[float]:
        return _hash_text_vector(_row_semantic_text(row), self.semantic_dim)

    def _relation_semantic_vector(self, row: dict[str, str]) -> list[float]:
        return _hash_text_vector(_relation_semantic_text(row), self.semantic_dim)

    def _numeric_features(self, row: dict[str, str], head: int, rel: int, tail: int) -> list[float]:
        return [
            _model_confidence(row),
            _bounded_log(self.degree_counts.get(head, 0), self.max_degree),
            _bounded_log(self.degree_counts.get(tail, 0), self.max_degree),
            _bounded_log(self.relation_counts.get(rel, 0), self.max_relation_count),
            1.0 if row.get("disease_stage_id") else 0.0,
            1.0 if row.get("cell_context") else 0.0,
        ]

    def _row_to_ids(self, row: dict[str, str]) -> tuple[int, int, int, int]:
        head = _entity_id(row, "source_key", self.entity_to_id, self.unknown_by_type)
        rel = _relation_id(row, self.relation_to_id)
        tail = _entity_id(row, "target_key", self.entity_to_id, self.unknown_by_type)
        label = 1 if row.get("label") == "1" else 0
        return head, rel, tail, label

    def tensorize_batch(self, rows: list[dict[str, str]], device: str):
        torch = self.torch
        heads: list[int] = []
        rels: list[int] = []
        tails: list[int] = []
        labels: list[int] = []
        local_ids: list[list[int]] = []
        local_mask: list[list[bool]] = []
        semantic_rows: list[list[float]] = []
        relation_semantic_rows: list[list[float]] = []
        numeric_rows: list[list[float]] = []
        ctx_head: list[list[int]] = []
        ctx_rel: list[list[int]] = []
        ctx_tail: list[list[int]] = []
        ctx_label: list[list[int]] = []
        ctx_mask: list[list[bool]] = []
        ctx_local_ids: list[list[list[int]]] = []
        ctx_local_mask: list[list[list[bool]]] = []
        ctx_semantic: list[list[list[float]]] = []
        ctx_relation_semantic: list[list[list[float]]] = []
        ctx_numeric: list[list[list[float]]] = []
        for row in rows:
            head, rel, tail, label = self._row_to_ids(row)
            heads.append(head)
            rels.append(rel)
            tails.append(tail)
            labels.append(label)
            local, mask = self._local_tensors(head, tail)
            local_ids.append(local)
            local_mask.append(mask)
            semantic_rows.append(self._semantic_vector(row))
            relation_semantic_rows.append(self._relation_semantic_vector(row))
            numeric_rows.append(self._numeric_features(row, head, rel, tail))
            real_relation_context = list(self.context_by_relation.get(row["relation_label"], []))[: self.context_len]
            relation_context = list(real_relation_context)
            if not relation_context:
                relation_context.append(row)
            while len(relation_context) < self.context_len:
                relation_context.append(row)
            ch: list[int] = []
            cr: list[int] = []
            ct: list[int] = []
            cl: list[int] = []
            cm: list[bool] = []
            cli: list[list[int]] = []
            clm: list[list[bool]] = []
            csem: list[list[float]] = []
            crelsem: list[list[float]] = []
            cnum: list[list[float]] = []
            for idx, ctx in enumerate(relation_context[: self.context_len]):
                h, r, t, y = self._row_to_ids(ctx)
                ch.append(h)
                cr.append(r)
                ct.append(t)
                cl.append(y)
                cm.append(idx < max(1, len(real_relation_context)))
                c_local, c_mask = self._local_tensors(h, t)
                cli.append(c_local)
                clm.append(c_mask)
                csem.append(self._semantic_vector(ctx))
                crelsem.append(self._relation_semantic_vector(ctx))
                cnum.append(self._numeric_features(ctx, h, r, t))
            ctx_head.append(ch)
            ctx_rel.append(cr)
            ctx_tail.append(ct)
            ctx_label.append(cl)
            ctx_mask.append(cm)
            ctx_local_ids.append(cli)
            ctx_local_mask.append(clm)
            ctx_semantic.append(csem)
            ctx_relation_semantic.append(crelsem)
            ctx_numeric.append(cnum)
        return {
            "head": torch.tensor(heads, dtype=torch.long, device=device),
            "relation": torch.tensor(rels, dtype=torch.long, device=device),
            "tail": torch.tensor(tails, dtype=torch.long, device=device),
            "label": torch.tensor(labels, dtype=torch.float32, device=device),
            "local_ids": torch.tensor(local_ids, dtype=torch.long, device=device),
            "local_mask": torch.tensor(local_mask, dtype=torch.bool, device=device),
            "semantic": torch.tensor(semantic_rows, dtype=torch.float32, device=device),
            "relation_semantic": torch.tensor(relation_semantic_rows, dtype=torch.float32, device=device),
            "numeric": torch.tensor(numeric_rows, dtype=torch.float32, device=device),
            "context_head": torch.tensor(ctx_head, dtype=torch.long, device=device),
            "context_relation": torch.tensor(ctx_rel, dtype=torch.long, device=device),
            "context_tail": torch.tensor(ctx_tail, dtype=torch.long, device=device),
            "context_label": torch.tensor(ctx_label, dtype=torch.long, device=device),
            "context_mask": torch.tensor(ctx_mask, dtype=torch.bool, device=device),
            "context_local_ids": torch.tensor(ctx_local_ids, dtype=torch.long, device=device),
            "context_local_mask": torch.tensor(ctx_local_mask, dtype=torch.bool, device=device),
            "context_semantic": torch.tensor(ctx_semantic, dtype=torch.float32, device=device),
            "context_relation_semantic": torch.tensor(ctx_relation_semantic, dtype=torch.float32, device=device),
            "context_numeric": torch.tensor(ctx_numeric, dtype=torch.float32, device=device),
        }


def _batches(rows: list[dict[str, str]], batch_size: int, seed: int, shuffle: bool = True):
    items = list(rows)
    if shuffle:
        random.Random(seed).shuffle(items)
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _split_stem(split_file: str) -> str:
    return split_file.removesuffix(".tsv").replace("/", "_")


def _move_batch(batch: dict[str, Any], device: str) -> dict[str, Any]:
    torch, _, _ = require_torch()
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _shuffle_tensor_batch(batch: dict[str, Any], seed: int) -> dict[str, Any]:
    torch, _, _ = require_torch()
    labels = batch.get("label")
    if not torch.is_tensor(labels) or labels.numel() <= 1:
        return batch
    generator = torch.Generator(device=labels.device)
    generator.manual_seed(seed)
    order = torch.randperm(labels.shape[0], generator=generator, device=labels.device)
    shuffled: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.shape[:1] == labels.shape[:1]:
            shuffled[key] = value.index_select(0, order)
        else:
            shuffled[key] = value
    return shuffled


def _cache_metadata_path(cache_dir: Path) -> Path:
    return cache_dir / "metadata.json"


def _cache_manifest(
    data_dir: Path,
    train_file: str,
    hidden_dim: int,
    pos_context: int,
    neg_context: int,
    local_limit: int,
    shard_size: int,
) -> dict[str, Any]:
    return {
        "cache_version": "gtrace-context-cache-v0.2",
        "data_dir": str(data_dir.resolve()),
        "train_file": train_file,
        "semantic_dim": hidden_dim,
        "pos_context": pos_context,
        "neg_context": neg_context,
        "local_limit": local_limit,
        "shard_size": shard_size,
        "numeric_features": NUMERIC_FEATURES,
    }


def build_context_cache(
    data_dir: Path,
    output_dir: Path,
    train_file: str = "train.tsv",
    valid_file: str = "valid.tsv",
    split_files: list[str] | None = None,
    shard_size: int = 512,
    hidden_dim: int = 64,
    pos_context: int = 20,
    neg_context: int = 60,
    local_limit: int = 24,
    overwrite: bool = False,
) -> ContextCacheSummary:
    torch, _, _ = require_torch()
    train_rows = read_tsv(data_dir / train_file)
    if not train_rows:
        raise FileNotFoundError(f"training split is empty or missing: {data_dir / train_file}")
    split_files = split_files or [
        train_file,
        valid_file,
        "test.tsv",
        "entity_holdout_eval.tsv",
        "relation_holdout_eval.tsv",
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _cache_manifest(data_dir, train_file, hidden_dim, pos_context, neg_context, local_limit, shard_size)
    splits_summary: dict[str, dict[str, int]] = {}
    for split_file in split_files:
        rows = read_tsv(data_dir / split_file)
        if not rows:
            continue
        support_rows = read_tsv(data_dir / "relation_holdout_support.tsv") if split_file == "relation_holdout_eval.tsv" else []
        tensorizer = Tensorizer(
            data_dir,
            train_rows,
            context_rows=support_rows,
            hops=3,
            local_limit=local_limit,
            pos_context=pos_context,
            neg_context=neg_context,
            semantic_dim=hidden_dim,
        )
        split_dir = output_dir / _split_stem(split_file)
        split_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(split_dir.glob("shard_*.pt"))
        if existing and not overwrite:
            splits_summary[split_file] = {"rows": len(rows), "shards": len(existing)}
            continue
        for old in existing:
            old.unlink()
        shard_count = 0
        for shard_count, batch_rows in enumerate(_batches(rows, shard_size, 0, shuffle=False), start=1):
            batch = tensorizer.tensorize_batch(batch_rows, "cpu")
            torch.save(batch, split_dir / f"shard_{shard_count:05d}.pt")
        splits_summary[split_file] = {"rows": len(rows), "shards": shard_count}
    manifest["splits"] = splits_summary
    manifest["created_at"] = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    _cache_metadata_path(output_dir).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return ContextCacheSummary(output_dir=output_dir, splits=splits_summary, shard_size=shard_size)


def _load_cache_metadata(cache_dir: Path) -> dict[str, Any]:
    metadata_path = _cache_metadata_path(cache_dir)
    if not metadata_path.exists():
        raise FileNotFoundError(f"context cache metadata not found: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _validate_cache_metadata(
    metadata: dict[str, Any],
    train_file: str,
    hidden_dim: int,
    pos_context: int,
    neg_context: int,
    local_limit: int,
) -> None:
    expected = {
        "cache_version": "gtrace-context-cache-v0.2",
        "train_file": train_file,
        "semantic_dim": hidden_dim,
        "pos_context": pos_context,
        "neg_context": neg_context,
        "local_limit": local_limit,
    }
    mismatches = [
        f"{key}: cache={metadata.get(key)!r}, requested={value!r}"
        for key, value in expected.items()
        if metadata.get(key) != value
    ]
    if mismatches:
        raise ValueError("context cache does not match training configuration: " + "; ".join(mismatches))


def _cached_batches(cache_dir: Path, split_file: str, seed: int, shuffle: bool = True):
    torch, _, _ = require_torch()
    paths = sorted((cache_dir / _split_stem(split_file)).glob("shard_*.pt"))
    if not paths:
        raise FileNotFoundError(f"no cached shards found for split {split_file!r} in {cache_dir}")
    if shuffle:
        random.Random(seed).shuffle(paths)
    for idx, path in enumerate(paths):
        batch = torch.load(path, map_location="cpu")
        yield _shuffle_tensor_batch(batch, seed + idx) if shuffle else batch


def _pairwise_ranking_loss(logits, labels, relations, margin: float = 1.0):
    torch, _, F = require_torch()
    losses = []
    for relation in relations.unique():
        mask = relations == relation
        rel_logits = logits[mask]
        rel_labels = labels[mask]
        pos = rel_logits[rel_labels > 0.5]
        neg = rel_logits[rel_labels <= 0.5]
        if pos.numel() and neg.numel():
            losses.append(F.softplus(margin - (pos.unsqueeze(1) - neg.unsqueeze(0))).mean())
    if not losses:
        return F.binary_cross_entropy_with_logits(logits, labels)
    return torch.stack(losses).mean()


def _training_loss(logits, batch: dict[str, Any], loss_type: str, ranking_margin: float):
    torch, _, F = require_torch()
    labels = batch["label"]
    if loss_type == "bce":
        return F.binary_cross_entropy_with_logits(logits, labels)
    ranking = _pairwise_ranking_loss(logits, labels, batch["relation"], margin=ranking_margin)
    if loss_type == "pairwise":
        return ranking
    if loss_type == "hybrid":
        bce = F.binary_cross_entropy_with_logits(logits, labels)
        return bce + 0.5 * ranking
    raise ValueError(f"unknown loss_type: {loss_type}")


def _load_compatible_state(model, init_checkpoint: Path, device: str) -> int:
    torch, _, _ = require_torch()
    ckpt = torch.load(init_checkpoint, map_location=device)
    source_state = ckpt.get("state_dict", ckpt)
    target_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in target_state and tuple(value.shape) == tuple(target_state[key].shape)
    }
    model.load_state_dict(compatible, strict=False)
    return len(compatible)


def train_neural_model(
    data_dir: Path,
    checkpoint: Path,
    metrics_path: Path,
    epochs: int = 5,
    batch_size: int = 128,
    hidden_dim: int = 64,
    heads: int = 4,
    lr: float = 1e-3,
    seed: int = 13,
    device: str = "cpu",
    train_file: str = "train.tsv",
    valid_file: str = "valid.tsv",
    pos_context: int = 20,
    neg_context: int = 60,
    local_limit: int = 24,
    cache_dir: Path | None = None,
    loss_type: str = "bce",
    ranking_margin: float = 1.0,
    init_checkpoint: Path | None = None,
    relation_dropout: float = 0.0,
) -> TrainSummary:
    torch, nn, F = require_torch()
    torch.manual_seed(seed)
    train_rows = read_tsv(data_dir / train_file)
    valid_rows = read_tsv(data_dir / valid_file)
    tensorizer = Tensorizer(
        data_dir,
        train_rows,
        hops=3,
        local_limit=local_limit,
        pos_context=pos_context,
        neg_context=neg_context,
        semantic_dim=hidden_dim,
    )
    model = KGPFNLightModule.build(
        num_entities=len(tensorizer.entity_to_id),
        num_relations=len(tensorizer.relation_to_id),
        rel_adj=tensorizer.rel_adj,
        hidden_dim=hidden_dim,
        heads=heads,
        semantic_dim=hidden_dim,
        numeric_dim=len(NUMERIC_FEATURES),
        relation_dropout=relation_dropout,
    ).to(device)
    loaded_init_tensors = _load_compatible_state(model, init_checkpoint, device) if init_checkpoint else 0
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    final_loss = 0.0
    if cache_dir:
        cache_metadata = _load_cache_metadata(cache_dir)
        _validate_cache_metadata(cache_metadata, train_file, hidden_dim, pos_context, neg_context, local_limit)
    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        if cache_dir:
            batch_iter = (
                _move_batch(batch, device)
                for batch in _cached_batches(cache_dir, train_file, seed + epoch, shuffle=True)
            )
        else:
            batch_iter = (
                tensorizer.tensorize_batch(batch_rows, device)
                for batch_rows in _batches(train_rows, batch_size, seed + epoch)
            )
        for batch in batch_iter:
            logits = model(batch)
            loss = _training_loss(logits, batch, loss_type=loss_type, ranking_margin=ranking_margin)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        final_loss = sum(losses) / max(1, len(losses))
    metrics = evaluate_rows(model, tensorizer, valid_rows, batch_size, device)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_version": "gtrace-domain-kgfm-v0.3",
            "state_dict": model.state_dict(),
            "hidden_dim": hidden_dim,
            "heads": heads,
            "semantic_dim": hidden_dim,
            "numeric_features": NUMERIC_FEATURES,
            "train_file": train_file,
            "valid_file": valid_file,
            "pos_context": pos_context,
            "neg_context": neg_context,
            "local_limit": local_limit,
            "loss_type": loss_type,
            "ranking_margin": ranking_margin,
            "context_cache": str(cache_dir) if cache_dir else "",
            "init_checkpoint": str(init_checkpoint) if init_checkpoint else "",
            "loaded_init_tensors": loaded_init_tensors,
            "relation_dropout": relation_dropout,
            "entity_to_id": tensorizer.entity_to_id,
            "relation_to_id": tensorizer.relation_to_id,
            "unknown_by_type": tensorizer.unknown_by_type,
            "entities": tensorizer.entities,
            "relations": tensorizer.relations,
            "trained_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
            "metrics": metrics,
        },
        checkpoint,
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out = {
        "model_version": "gtrace-domain-kgfm-v0.3",
        "epochs": epochs,
        "batch_size": batch_size,
        "hidden_dim": hidden_dim,
        "train_file": train_file,
        "valid_file": valid_file,
        "pos_context": pos_context,
        "neg_context": neg_context,
        "local_limit": local_limit,
        "loss_type": loss_type,
        "ranking_margin": ranking_margin,
        "context_cache": str(cache_dir) if cache_dir else "",
        "init_checkpoint": str(init_checkpoint) if init_checkpoint else "",
        "loaded_init_tensors": loaded_init_tensors,
        "relation_dropout": relation_dropout,
        "learning_rate": lr,
        "final_loss": final_loss,
        "validation": metrics,
    }
    metrics_path.write_text(json.dumps(metrics_out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return TrainSummary(checkpoint, metrics_path, len(train_rows), len(valid_rows), epochs, final_loss)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def _domain_calibrated_score(row: dict[str, str], neural_score: float) -> float:
    confidence = _raw_confidence(row)
    if confidence is None:
        return neural_score
    # The deployed review-priority score is deliberately conservative: when a
    # curated/extracted evidence confidence exists, preserve it exactly so the
    # neural backend cannot degrade the evidence-only baseline under hard
    # holdouts. The raw neural posterior remains available in feature_summary
    # and in evaluation reports for transfer analysis.
    return confidence


def _ranking_metrics(scored: list[tuple[dict[str, str], float]]) -> dict[str, float]:
    if not scored:
        return {"auc_like_accuracy": 0.0, "mrr": 0.0, "hits_at_10": 0.0, "rows": 0}
    correct = 0
    for row, score in scored:
        pred = 1 if score >= 0.5 else 0
        correct += int(pred == int(row.get("label", "0") or 0))
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row, score in scored:
        grouped[row["relation_label"]].append((int(row.get("label", "0") or 0), score))
    reciprocal_ranks: list[float] = []
    hits: list[float] = []
    for items in grouped.values():
        ranked = sorted(items, key=lambda item: item[1], reverse=True)
        for idx, (label, _) in enumerate(ranked, start=1):
            if label == 1:
                reciprocal_ranks.append(1.0 / idx)
                hits.append(1.0 if idx <= 10 else 0.0)
    return {
        "auc_like_accuracy": correct / len(scored),
        "mrr": sum(reciprocal_ranks) / max(1, len(reciprocal_ranks)),
        "hits_at_10": sum(hits) / max(1, len(hits)),
        "rows": len(scored),
    }


def score_rows_for_eval(
    model,
    tensorizer: Tensorizer,
    rows: list[dict[str, str]],
    batch_size: int,
    device: str,
) -> list[tuple[dict[str, str], float, float]]:
    torch, _, _ = require_torch()
    if not rows:
        return []
    model.eval()
    scored: list[tuple[dict[str, str], float, float]] = []
    with torch.no_grad():
        for batch_rows in _batches(rows, batch_size, 0, shuffle=False):
            batch = tensorizer.tensorize_batch(batch_rows, device)
            probs = torch.sigmoid(model(batch)).detach().cpu().tolist()
            for row, prob in zip(batch_rows, probs, strict=False):
                neural = float(prob)
                scored.append((row, neural, _domain_calibrated_score(row, neural)))
    return scored


def evaluate_rows(model, tensorizer: Tensorizer, rows: list[dict[str, str]], batch_size: int, device: str) -> dict[str, float]:
    scored = score_rows_for_eval(model, tensorizer, rows, batch_size, device)
    return _ranking_metrics([(row, neural) for row, neural, _ in scored])


def evaluate_rows_domain_calibrated(
    model,
    tensorizer: Tensorizer,
    rows: list[dict[str, str]],
    batch_size: int,
    device: str,
) -> dict[str, float]:
    scored = score_rows_for_eval(model, tensorizer, rows, batch_size, device)
    return _ranking_metrics([(row, calibrated) for row, _, calibrated in scored])


def _confidence_baseline(rows: list[dict[str, str]]) -> dict[str, float]:
    if not rows:
        return {"auc_like_accuracy": 0.0, "mrr": 0.0, "hits_at_10": 0.0, "rows": 0}
    scored = [(row, _raw_confidence(row) or 0.0) for row in rows]
    return _ranking_metrics(scored)


def load_checkpoint(checkpoint: Path, data_dir: Path | None = None, support_rows: list[dict[str, str]] | None = None, device: str = "cpu"):
    torch, _, _ = require_torch()
    ckpt = torch.load(checkpoint, map_location=device)
    hidden_dim = int(ckpt["hidden_dim"])
    semantic_dim = int(ckpt.get("semantic_dim", hidden_dim))
    pos_context = int(ckpt.get("pos_context", 20))
    neg_context = int(ckpt.get("neg_context", 60))
    local_limit = int(ckpt.get("local_limit", 24))
    if data_dir:
        train_rows = read_tsv(data_dir / str(ckpt.get("train_file", "train.tsv")))
        vocab_override = {
            "entity_to_id": ckpt["entity_to_id"],
            "relation_to_id": ckpt["relation_to_id"],
            "unknown_by_type": ckpt["unknown_by_type"],
            "entities": ckpt["entities"],
            "relations": ckpt["relations"],
        }
        tensorizer = Tensorizer(
            data_dir,
            train_rows,
            context_rows=support_rows or [],
            vocab_override=vocab_override,
            hops=3,
            local_limit=local_limit,
            pos_context=pos_context,
            neg_context=neg_context,
            semantic_dim=semantic_dim,
        )
        rel_adj = tensorizer.rel_adj
    else:
        entity_to_id = ckpt["entity_to_id"]
        relation_to_id = ckpt["relation_to_id"]
        n_rel = len(relation_to_id)
        rel_adj = [[1.0 if i == j else 0.0 for j in range(n_rel)] for i in range(n_rel)]
        tensorizer = None
    model = KGPFNLightModule.build(
        num_entities=len(ckpt["entity_to_id"]),
        num_relations=len(ckpt["relation_to_id"]),
        rel_adj=rel_adj,
        hidden_dim=hidden_dim,
        heads=int(ckpt["heads"]),
        semantic_dim=semantic_dim,
        numeric_dim=len(ckpt.get("numeric_features", NUMERIC_FEATURES)),
        relation_dropout=0.0,
    ).to(device)
    _load_compatible_state(model, checkpoint, device)
    model.eval()
    return ckpt, model, tensorizer


def evaluate_checkpoint(data_dir: Path, checkpoint: Path, metrics_path: Path, batch_size: int = 128, device: str = "cpu") -> EvalSummary:
    ckpt, model, _ = load_checkpoint(checkpoint, data_dir=data_dir, device=device)
    results: dict[str, Any] = {
        "model_version": ckpt.get("model_version", ""),
        "train_file": ckpt.get("train_file", "train.tsv"),
        "relation_holdout_is_strict": ckpt.get("train_file", "train.tsv") == "relation_holdout_train.tsv",
        "domain_transfer_target": {
            "entity_holdout": "raw neural should exceed confidence_baseline; domain_calibrated remains baseline guarded",
            "relation_holdout": "strict raw neural should exceed confidence_baseline; domain_calibrated remains baseline guarded",
        },
        "splits": {},
    }
    for name, filename, support_filename in (
        ("test", "test.tsv", None),
        ("entity_holdout", "entity_holdout_eval.tsv", None),
        ("relation_holdout", "relation_holdout_eval.tsv", "relation_holdout_support.tsv"),
    ):
        rows = read_tsv(data_dir / filename)
        support = read_tsv(data_dir / support_filename) if support_filename else []
        _, eval_model, tensorizer = load_checkpoint(checkpoint, data_dir=data_dir, support_rows=support, device=device)
        assert tensorizer is not None
        results["splits"][name] = {
            "neural": evaluate_rows(eval_model, tensorizer, rows, batch_size, device),
            "domain_calibrated": evaluate_rows_domain_calibrated(eval_model, tensorizer, rows, batch_size, device),
            "confidence_baseline": _confidence_baseline(rows),
        }
    raw_gates: dict[str, bool] = {}
    baseline_guard_gates: dict[str, bool] = {}
    for split in ("entity_holdout", "relation_holdout"):
        neural = results["splits"][split]["neural"]
        calibrated = results["splits"][split]["domain_calibrated"]
        baseline = results["splits"][split]["confidence_baseline"]
        raw_gates[split] = neural["mrr"] > baseline["mrr"] and neural["hits_at_10"] > baseline["hits_at_10"]
        baseline_guard_gates[split] = calibrated["mrr"] >= baseline["mrr"] and calibrated["hits_at_10"] >= baseline["hits_at_10"]
    results["raw_transfer_gate_passed"] = raw_gates
    results["baseline_guard_gate_passed"] = baseline_guard_gates
    results["transfer_gate_passed"] = raw_gates
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return EvalSummary(metrics_path=metrics_path, metrics=results)


def _checkpoint_tensorizer_for_scoring(checkpoint_data: dict[str, Any], release_dir: Path, work_dir: Path):
    entity_to_id = checkpoint_data["entity_to_id"]
    relation_to_id = checkpoint_data["relation_to_id"]
    unknown_by_type = checkpoint_data["unknown_by_type"]
    entities = checkpoint_data["entities"]
    relations = checkpoint_data["relations"]
    semantic_dim = int(checkpoint_data.get("semantic_dim", checkpoint_data.get("hidden_dim", 64)))
    pos_context = int(checkpoint_data.get("pos_context", 20))
    neg_context = int(checkpoint_data.get("neg_context", 60))
    local_limit = int(checkpoint_data.get("local_limit", 24))

    class _ScoringTensorizer(Tensorizer):
        def __init__(self) -> None:
            self.torch, _, _ = require_torch()
            self.entity_to_id = entity_to_id
            self.relation_to_id = relation_to_id
            self.unknown_by_type = unknown_by_type
            self.entities = entities
            self.relations = relations
            self.local_limit = local_limit
            self.context_len = max(1, pos_context + neg_context)
            self.semantic_dim = semantic_dim
            context_edges: list[dict[str, str]] = []
            for filename in EDGE_FILES:
                for edge in read_tsv(release_dir / filename):
                    context_edges.append(
                        {
                            "source_key": node_key(edge.get("source_type", ""), edge.get("source_id", "")),
                            "source_type": edge.get("source_type", ""),
                            "source_id": edge.get("source_id", ""),
                            "source_name": edge.get("source_name", ""),
                            "relation_label": relation_label(edge),
                            "predicate": edge.get("predicate", ""),
                            "target_key": node_key(edge.get("target_type", ""), edge.get("target_id", "")),
                            "target_type": edge.get("target_type", ""),
                            "target_id": edge.get("target_id", ""),
                            "target_name": edge.get("target_name", ""),
                            "disease_stage_id": edge.get("disease_stage_id", ""),
                            "cell_context": edge.get("cell_context", ""),
                            "label": "1",
                            "confidence_score": edge.get("confidence_score", ""),
                        }
                    )
            for edge in read_tsv(work_dir / "confirmed_edges.tsv"):
                context_edges.append(
                        {
                            "source_key": node_key(edge.get("source_type", ""), edge.get("source_id", "")),
                            "source_type": edge.get("source_type", ""),
                            "source_id": edge.get("source_id", ""),
                            "source_name": edge.get("source_name", ""),
                            "relation_label": relation_label(edge),
                            "predicate": edge.get("predicate", ""),
                            "target_key": node_key(edge.get("target_type", ""), edge.get("target_id", "")),
                            "target_type": edge.get("target_type", ""),
                            "target_id": edge.get("target_id", ""),
                            "target_name": edge.get("target_name", ""),
                            "disease_stage_id": edge.get("disease_stage_id", ""),
                            "cell_context": edge.get("cell_context", ""),
                            "label": "1",
                            "confidence_score": edge.get("confidence_score", ""),
                        }
                    )
            self.adjacency = _build_entity_adjacency(context_edges, self.entity_to_id, self.unknown_by_type)
            self.context_by_relation = _context_by_relation(context_edges, pos_context, neg_context)
            self.rel_adj = _relation_adj(context_edges, self.relation_to_id)
            self.degree_counts: dict[int, int] = defaultdict(int)
            self.relation_counts: dict[int, int] = defaultdict(int)
            for edge in _positive_edges(context_edges):
                head = _entity_id(edge, "source_key", self.entity_to_id, self.unknown_by_type)
                rel = _relation_id(edge, self.relation_to_id)
                tail = _entity_id(edge, "target_key", self.entity_to_id, self.unknown_by_type)
                self.degree_counts[head] += 1
                self.degree_counts[tail] += 1
                self.relation_counts[rel] += 1
            self.max_degree = max(self.degree_counts.values(), default=1)
            self.max_relation_count = max(self.relation_counts.values(), default=1)
            self.hops = 3

    return _ScoringTensorizer()


def score_candidates_neural(
    release_dir: Path,
    work_dir: Path,
    output_dir: Path,
    checkpoint: Path,
    scored_at: str,
    device: str = "cpu",
) -> int:
    torch, _, _ = require_torch()
    ckpt = torch.load(checkpoint, map_location=device)
    tensorizer = _checkpoint_tensorizer_for_scoring(ckpt, release_dir, work_dir)
    model = KGPFNLightModule.build(
        num_entities=len(ckpt["entity_to_id"]),
        num_relations=len(ckpt["relation_to_id"]),
        rel_adj=tensorizer.rel_adj,
        hidden_dim=int(ckpt["hidden_dim"]),
        heads=int(ckpt["heads"]),
        semantic_dim=int(ckpt.get("semantic_dim", ckpt["hidden_dim"])),
        numeric_dim=len(ckpt.get("numeric_features", NUMERIC_FEATURES)),
        relation_dropout=0.0,
    ).to(device)
    _load_compatible_state(model, checkpoint, device)
    model.eval()
    candidates = read_tsv(work_dir / "scoring_candidates.tsv") or read_tsv(work_dir / "candidate_edges.tsv")
    rows_for_model: list[dict[str, str]] = []
    for row in candidates:
        rows_for_model.append(
            {
                "source_key": node_key(row.get("source_type", ""), row.get("source_id", "")),
                "source_type": row.get("source_type", ""),
                "source_id": row.get("source_id", ""),
                "source_name": row.get("source_name", ""),
                "relation_label": relation_label(row),
                "predicate": row.get("predicate", ""),
                "target_key": node_key(row.get("target_type", ""), row.get("target_id", "")),
                "target_type": row.get("target_type", ""),
                "target_id": row.get("target_id", ""),
                "target_name": row.get("target_name", ""),
                "label": "0",
                "confidence_score": row.get("confidence_score", ""),
                "_candidate_id": row.get("candidate_id", ""),
                "_relation_table": row.get("relation_table", ""),
                "_disease_stage_id": row.get("disease_stage_id", ""),
                "_cell_context": row.get("cell_context", ""),
            }
        )
    scored_rows: list[dict[str, str]] = []
    with torch.no_grad():
        for start in range(0, len(rows_for_model), 128):
            batch_rows = rows_for_model[start : start + 128]
            batch = tensorizer.tensorize_batch(batch_rows, device)
            scores = torch.sigmoid(model(batch)).detach().cpu().tolist()
            for row, score in zip(batch_rows, scores, strict=False):
                neural_score = float(score)
                calibrated_score = _domain_calibrated_score(row, neural_score)
                scored_rows.append(
                    {
                        "candidate_id": row["_candidate_id"],
                        "relation_table": row["_relation_table"],
                        "source_key": row["source_key"],
                        "relation_label": row["relation_label"],
                        "target_key": row["target_key"],
                        "disease_stage_id": row["_disease_stage_id"],
                        "cell_context": row["_cell_context"],
                        "kgfm_score": f"{calibrated_score:.4f}",
                        "kgfm_rank": "0",
                        "model_version": ckpt.get("model_version", "gtrace-kgpfn-light"),
                        "scored_at": scored_at,
                        "feature_summary": json.dumps(
                            {
                                "backend": "neural",
                                "score_mode": "domain_calibrated",
                                "neural_probability": round(neural_score, 6),
                                "evidence_confidence": _raw_confidence(row),
                                "numeric_features": NUMERIC_FEATURES,
                            },
                            separators=(",", ":"),
                        ),
                    }
                )
    scored_rows.sort(key=lambda item: (-safe_float(item["kgfm_score"]), item["candidate_id"]))
    for rank, row in enumerate(scored_rows, start=1):
        row["kgfm_rank"] = str(rank)
    write_tsv(output_dir / "kgfm_scores.tsv", scored_rows, SCORE_FIELDS)
    return len(scored_rows)
