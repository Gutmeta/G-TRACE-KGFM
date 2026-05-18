# G-TRACE KGFM

G-TRACE KGFM is a lightweight KGFM-inspired prototype for privacy-preserving
gastric cascade knowledge graph construction and candidate-edge review
prioritization. It reuses the public G-TRACE schema and prior graph while
allowing users to organize local evidence into G-TRACE-compatible graph
extensions.

This project is scoped as a **transferable KG foundation prototype for
localized gastric cascade lesion knowledge graph construction**. It is not a
paper-scale reproduction of KGPFN's full 57-benchmark foundation-model setting.
See `PROTOTYPE_SCOPE.md` for the intended use, current metrics, and limits.

The module is designed as a companion to the public G-TRACE resource. It uses
the public schema and prior graph as reference knowledge for normalization,
context construction, model scoring, and audit-ready local graph export.

## Quick Start

Run from the repository root without installing:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm init demo --example demo
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm validate demo
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm normalize demo
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm candidates demo
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm score demo
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm export demo
```

Or install locally inside a virtual environment:

```bash
python3 -m pip install -e KGFM
gtrace-kgfm init demo --example demo
gtrace-kgfm validate demo
gtrace-kgfm normalize demo
gtrace-kgfm candidates demo
gtrace-kgfm score demo
gtrace-kgfm export demo
```

Docker build from the repository root:

```bash
docker build -f KGFM/Dockerfile -t gtrace-kgfm .
docker run --rm -v "$PWD/KGFM/projects:/opt/gtrace/KGFM/projects" \
  gtrace-kgfm init demo --example demo
```

## Project Layout

```text
KGFM/projects/<project>/
  inputs/       user-provided local TSV files
  work/         normalized intermediate files
  outputs/      scores, review queue, local release, exports
```

Required input tables:

- `gene_nodes.tsv`
- `cell_nodes.tsv`
- `disease_stage_nodes.tsv`
- `pathway_nodes.tsv`
- `evidence.tsv`
- `candidate_edges.tsv`

Optional input table:

- `confirmed_edges.tsv`, reviewed private support edges used as in-context
  relation support.

## Privacy and Model Semantics

- The workflow is designed for user-controlled local execution.
- User-provided tables are processed in a project workspace selected by the
  user.
- The public G-TRACE schema and prior graph are used as reference knowledge for
  normalization, context construction, and review-priority scoring.
- KGFM scores are prioritization signals only. They do not convert a candidate
  edge into a biological fact and do not overwrite `confidence_score` or
  `curator_status`.
- The first implementation uses a deterministic, explainable KGPFN-inspired
  scoring model. It keeps the same CLI and output interface expected by a later
  neural model.

## Outputs

```text
outputs/kgfm_scores.tsv
outputs/review_queue.tsv
outputs/local_release/
outputs/graphml/local_graph.graphml
outputs/neo4j/nodes.tsv
outputs/neo4j/relations.tsv
```

## Domain KGFM Neural Backend

The default `score` command uses the dependency-free explainable scorer. A
PyTorch domain-transfer KGFM backend is also available:

```bash
python3 -m venv KGFM/.venv
KGFM/.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

PYTHONPATH=KGFM/src python3 -m gtrace_kgfm build-training-data \
  --output KGFM/training_data

PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt \
  --loss hybrid \
  --relation-dropout 0.35

PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm evaluate-neural \
  --data-dir KGFM/training_data \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt

PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm score demo \
  --backend neural \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt
```

For strict relation-transfer development, train on the relation holdout training
split:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --train-file relation_holdout_train.tsv \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_2_transfer.pt
```

See `DOMAIN_TRANSFER_MODEL.md` for the strong-transfer target and evaluation
contract.

To speed up repeated neural experiments, precompute context tensors once:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm build-context-cache \
  --data-dir KGFM/training_data \
  --output KGFM/training_data/context_cache_v0_3
```

To optimize review-queue ranking directly, warm-start from the domain checkpoint
and run hybrid pairwise fine-tuning:

```bash
PYTHONPATH=KGFM/src KGFM/.venv/bin/python -m gtrace_kgfm train-neural \
  --data-dir KGFM/training_data \
  --checkpoint KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt \
  --init-checkpoint KGFM/models/gtrace_domain_kgfm_v0_2_pairwise.pt \
  --cache-dir KGFM/training_data/context_cache_v0_3 \
  --loss hybrid \
  --relation-dropout 0.35
```

To prepare public biomedical KG pretraining triples, place cleaned TSV files in
`KGFM/pretraining_data/sources/` using the columns shown in
`examples/pretraining_sources/public_biomed_edges.tsv`, then run:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm build-pretraining-data \
  --sources-dir KGFM/pretraining_data/sources \
  --training-file KGFM/training_data/pretrain_train.tsv
```

Cleaned public KG files can first be mapped into this protocol:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm map-public-kg \
  --schema ppi \
  --input cleaned_string_or_biogrid.tsv \
  --output KGFM/pretraining_data/sources/ppi_edges.tsv
```

For sources that use public gene symbols or Entrez IDs, map them to G-TRACE Gene
IDs before `map-public-kg` so pretraining shares entities with the gastric
cascade graph:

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

External benchmarks and multi-seed eval JSONs can be summarized offline:

```bash
PYTHONPATH=KGFM/src python3 -m gtrace_kgfm summarize-transfer-eval \
  --eval-json KGFM/models/gtrace_domain_kgfm_v0_3_inductive_eval.json \
  --prediction-tsv KGFM/examples/external_benchmark/stad_external_predictions_seed13.tsv
```

The neural backend follows the KGPFN paper at a smaller local domain scale:

- relation graph message passing over h2h, t2t, h2t, and t2h interactions
- 3-hop source/target local context
- relation-specific global support context
- relation text encoding and support prototype aggregation for inductive
  relation evaluation
- feature attention over query structural, semantic, and numeric evidence
  features
- sample attention over positive/negative context examples
- optional relation ID dropout during training
- baseline-guarded domain-calibrated scoring that preserves evidence
  confidence when available and uses the neural posterior when confidence is
  missing

The official KGPFN repository is public at
`https://github.com/HKUST-KnowComp/KGPFN`; this builder keeps an internal
lightweight implementation so local private projects can run without the
official repository's full multi-GPU dependency stack.

The current checkpoint should be treated as a prototype review-priority model:
it can rank local candidates and support transfer experiments, but it should not
be described as a fully validated SOTA KG foundation model.

## Isolation Contract

The builder must not write to:

- `data/release/`
- `data/web/`
- `web/`
- `exports/`
- `scripts/serve_web_api.py`
