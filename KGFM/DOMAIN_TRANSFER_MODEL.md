# G-TRACE Domain KGFM

## Goal

The G-TRACE Domain KGFM is the stronger transfer target for G-TRACE KGFM. It
is scoped to localized gastric cascade lesion knowledge graph construction, not
to universal cross-domain KG reasoning.

The acceptance target is practical:

- entity-holdout should exceed the confidence baseline
- strict relation-holdout should be at least the confidence baseline
- scores remain review-priority signals, not biological assertions

## Architecture

`gtrace-domain-kgfm-v0.3` extends the earlier KGPFN-light prototype with domain
transfer features:

- relation graph message passing over h2h, t2t, h2t, and t2h relation
  interactions
- query-pair 3-hop local context from both source and target neighborhoods
- relation-specific in-context support examples, defaulting to 20 positive and
  60 negative examples
- relation text encoding so unseen relation labels are represented by
  source/predicate/target semantics, not only relation IDs
- support prototype aggregation from relation-specific positive/negative
  examples
- feature attention over entity, relation, local-neighborhood, semantic, and
  numeric evidence tokens
- sample attention over relation support examples
- optional relation ID dropout during training to force relation text and
  support context to carry transfer signal
- confidence-matched typed negative examples that preserve evidence confidence
  and make the model learn graph/context signal beyond confidence
- deterministic biomedical semantic hashing from entity names, relation labels,
  stage IDs, and cell context so unseen local entities can still contribute
  signal without uploading private text
- evidence-confidence residual calibration, plus a baseline-guarded inference
  score that preserves evidence confidence when it is available

## Strict Transfer Training

For ordinary model development:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_2.pt \
  --metrics KGFM/models/gtrace_domain_kgfm_v0_2_metrics.json
```

For strict relation-transfer evaluation, train without the held-out relation
families:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --train-file relation_holdout_train.tsv \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_2_transfer.pt \
  --metrics KGFM/models/gtrace_domain_kgfm_v0_2_transfer_metrics.json
```

Evaluate:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm evaluate-neural \
  --data-dir KGFM/training_data \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_2_transfer.pt \
  --metrics KGFM/models/gtrace_domain_kgfm_v0_2_transfer_eval.json
```

The evaluation report includes three views:

- `neural`: raw neural posterior
- `domain_calibrated`: deployed score used for review prioritization
- `confidence_baseline`: evidence-confidence-only baseline

## Context Tensor Cache

Context tensor cache precomputes the expensive parts of neural training:

- source/target 3-hop neighborhoods
- relation support examples
- semantic hash vectors
- numeric evidence/context features
- masks for local and global context

Build it once per data/config version:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm build-context-cache \
  --data-dir KGFM/training_data \
  --output KGFM/training_data/context_cache_v0_3
```

Then reuse it during training:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --cache-dir KGFM/training_data/context_cache_v0_3
```

If `hidden_dim`, `pos_context`, `neg_context`, `local_limit`, or `train_file`
changes, rebuild the cache.

## Pairwise Ranking Loss

The `--loss pairwise` mode optimizes `score(positive) > score(negative)` within
each relation batch. The recommended mode is `--loss hybrid`, which keeps BCE
calibration while adding pairwise review-ranking pressure.

Current v0.3 inductive training result:

```text
test: neural MRR=0.1168 H@10=0.2506; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0743 H@10=0.1641; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0297 H@10=0.0616; confidence MRR=0.0323 H@10=0.0685
```

Interpretation: confidence-matched negatives make the baseline harder and
entity transfer improves clearly, but raw relation-holdout transfer still does
not beat confidence. This is useful ablation evidence: the next real lift must
come from true multi-source public KG pretraining and independent external
benchmarks, not only from reshaping the current G-TRACE release split.

## Public Biomedical KG Pretraining

Public KG pretraining is an offline data path. Cleaned TSV files from resources
such as STRING, BioGRID, Reactome, MSigDB, TRRUST, DoRothEA, DisGeNET, CTD,
OpenTargets, CellMarker, PanglaoDB, CellPhoneDB, or CellChatDB should be mapped
into the source columns shown in
`KGFM/examples/pretraining_sources/public_biomed_edges.tsv`.

For TRRUST and Reactome-style files, run the public gene ID alignment step
before source normalization. This maps public symbols or Entrez IDs into the
same G-TRACE `Gxxxx` entity IDs used by the gastric cascade release:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm map-public-gene-ids \
  --schema trrust_tf_target \
  --input KGFM/pretraining_data/cleaned/trrust_tf_target.cleaned.tsv \
  --output KGFM/pretraining_data/cleaned/trrust_tf_target.gtrace_ids.tsv

PYTHONPATH=KGFM/src python3 -m gtrace_kgfm map-public-gene-ids \
  --schema reactome_pathway_gene \
  --input KGFM/pretraining_data/cleaned/reactome_pathway_gene.cleaned.tsv \
  --output KGFM/pretraining_data/cleaned/reactome_pathway_gene.gtrace_ids.tsv
```

Build normalized pretraining triples:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm build-pretraining-data \
  --sources-dir KGFM/pretraining_data/sources \
  --training-file KGFM/training_data/pretrain_train.tsv
```

Then train a pretraining checkpoint and fine-tune it on G-TRACE:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --train-file pretrain_train.tsv \
  --checkpoint KGFM/models/gtrace_domain_kgfm_pretrained.pt

PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --init-checkpoint KGFM/models/gtrace_domain_kgfm_pretrained.pt \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt \
  --cache-dir KGFM/training_data/context_cache_v0_3 \
  --loss hybrid \
  --relation-dropout 0.35
```

## Deployment Semantics

`gtrace-kgfm score --backend neural` writes the baseline-guarded
domain-calibrated value into `kgfm_score`. When evidence confidence exists, it
is preserved exactly; when it is missing, the neural posterior is used. The raw
neural posterior and evidence confidence are preserved in `feature_summary` for
auditability.

User-provided project data are processed in a user-selected local workspace.
The public G-TRACE schema and prior graph are used as reference knowledge for
normalization, context construction, and review-priority scoring.
