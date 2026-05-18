# G-TRACE KGFM

Privacy-preserving local knowledge graph construction for gastric cancer
cascade lesion studies, with a lightweight KGFM-inspired scoring module for
human-in-the-loop review prioritization.

This repository is intended for manuscript review and reuse of the local
KGFM prototype. It contains:

- offline CLI source code under `KGFM/src/gtrace_kgfm/`
- demo inputs under `KGFM/examples/`
- model cards and selected lightweight checkpoints under `KGFM/models/`
- tests under `KGFM/tests/`

## Model Scope

The included `G-TRACE KGFM-light` checkpoints are review-prioritization models.
They rank candidate edges for curator review and do not automatically assert
biological facts.

Recommended artifacts:

- `KGFM/models/gtrace_domain_kgfm_v0_3_inductive.pt`
- `KGFM/models/gtrace_domain_kgfm_v0_3_inductive_eval.json`
- `KGFM/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial.pt`
- `KGFM/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial_eval.json`

The real public KG pretraining trial used TRRUST and Reactome with G-TRACE Gene
ID alignment. It is reported as a prototype integration result, not as a
validated strong-transfer foundation model.

## Quick Start

Install from the repository root:

```bash
python3 -m pip install -e KGFM
```

Run the G-TRACE KGFM from a full G-TRACE checkout that contains
`data/release/`, or pass `--repo-root /path/to/G-TRACE` when using this package
outside the main G-TRACE repository.

```bash
gtrace-kgfm init demo --example demo
gtrace-kgfm validate demo
gtrace-kgfm normalize demo --repo-root /path/to/G-TRACE
gtrace-kgfm candidates demo
gtrace-kgfm score demo --backend neural
gtrace-kgfm export demo
```

If PyTorch or a neural checkpoint is unavailable, the CLI can fall back to the
deterministic explainable scorer.

## Privacy

The workflow is designed for user-controlled local execution. User-provided
tables are processed in a project workspace selected by the user, while the
public G-TRACE schema and prior graph are used as reference knowledge for
normalization, context construction, and review-priority scoring.
