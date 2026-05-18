# G-TRACE Local Builder Prototype Scope

## Positioning

G-TRACE Local Builder is a transferable KG foundation prototype for localized
gastric cascade lesion knowledge graph construction. It is designed to help a
local team reuse the public G-TRACE schema, prior graph, and KGFM-style model
when building a private gastric cascade lesion graph.

The intended workflow is local and privacy-preserving: private evidence,
confirmed edges, and candidate relations stay under
`local_builder/projects/<project>/` and are scored locally.

## Intended Use

- Build a local gastric cascade lesion candidate graph from private TSV inputs.
- Reuse G-TRACE public release edges as a read-only structural prior.
- Score and rank local candidate edges for curator review.
- Evaluate transfer under random, entity-holdout, and relation-holdout splits.
- Export local release TSV, review queue, GraphML, and Neo4j TSV files.

## Not Intended Use

- It is not a paper-level reproduction of KGPFN's 57-benchmark SOTA setting.
- It is not an automatic biological fact generator.
- It does not make `kgfm_score` equivalent to evidence or expert confirmation.
- It does not require or upload private data for central training.

## Model Semantics

The current neural backend is `gtrace-domain-kgfm-v0.3`, a domain-transfer
PyTorch implementation inspired by KGPFN:

- relation graph message passing over h2h, t2t, h2t, and t2h interactions
- 3-hop local context around both query endpoints
- relation-specific global support context
- feature attention over structural, semantic, and numeric evidence tokens
- sample attention over positive and negative context examples
- deterministic semantic hashing for unseen local entity names and relation
  labels
- relation text encoding, support prototype aggregation, and optional relation
  ID dropout for inductive relation experiments
- confidence-matched hard negatives so the model is pressured to learn
  graph/context signal beyond evidence confidence
- evidence-confidence residual and baseline-guarded domain-calibrated scoring
  for conservative review-priority deployment

The model is suitable as a prototype scoring backend. It should be reported as
a transfer-oriented local KG construction prototype, not as a full KG foundation
model at KGPFN paper scale.

## Current Evaluation Snapshot

The current CPU-trained 8 epoch checkpoint was trained from:

- 4,217 release positive triples
- 3,321 curator-rejected hard negatives
- 4,195 typed sampled negatives
- 328,478 unlabeled candidates exported for downstream scoring

Evaluation against a confidence baseline:

```text
test: neural MRR=0.1099 H@10=0.2591; confidence MRR=0.1053 H@10=0.2227
entity_holdout: neural MRR=0.0757 H@10=0.1701; confidence MRR=0.0745 H@10=0.1665
relation_holdout: neural MRR=0.0305 H@10=0.0594; confidence MRR=0.0341 H@10=0.0685
```

Current v0.3 result:

```text
test: neural MRR=0.1168 H@10=0.2506; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0743 H@10=0.1641; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0297 H@10=0.0616; confidence MRR=0.0323 H@10=0.0685
```

Interpretation: the harder confidence-matched split gives a clearer entity
transfer gain and preserves deployment safety through the baseline-guarded
domain score. Raw relation-holdout transfer still does not beat confidence, so
the project should not claim obvious strong relation transfer yet. The next
milestone is true public KG pretraining plus external gastric benchmarks.

## Recommended Next Milestones

1. Add multi-source biomedical pretraining graphs from pathway, TF-target, PPI,
   and ligand-receptor resources.
2. Cache local/global context tensors to make CPU/GPU training faster.
3. Add graph-holdout evaluation across gastric, colorectal, and pan-cancer
   source graphs.
4. Add optional adapter fine-tuning for private local projects.
5. Keep the explainable backend as a transparent fallback and sanity baseline.
