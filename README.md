# G-TRACE Local Builder

Privacy-preserving local knowledge graph construction for gastric cancer
cascade lesion studies, with a lightweight KGFM-inspired scoring module for
human-in-the-loop review prioritization.

This repository is intended for manuscript review and reuse of the local
builder prototype. It contains:

- offline CLI source code under `local_builder/src/gtrace_local_builder/`
- demo inputs under `local_builder/examples/`
- model cards and selected lightweight checkpoints under `local_builder/models/`
- PDF-ready manuscript schematics under `local_builder/figures/`
- tests under `local_builder/tests/`

## Model Scope

The included `G-TRACE KGFM-light` checkpoints are review-prioritization models.
They rank candidate edges for curator review and do not automatically assert
biological facts.

Recommended artifacts:

- `local_builder/models/gtrace_domain_kgfm_v0_3_inductive.pt`
- `local_builder/models/gtrace_domain_kgfm_v0_3_inductive_eval.json`
- `local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial.pt`
- `local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial_eval.json`

The real public KG pretraining trial used TRRUST and Reactome with G-TRACE Gene
ID alignment. It is reported as a prototype integration result, not as a
validated strong-transfer foundation model.

## Quick Start

Install from the repository root:

```bash
python3 -m pip install -e local_builder
```

Run the local builder from a full G-TRACE checkout that contains
`data/release/`, or pass `--repo-root /path/to/G-TRACE` when using this package
outside the main G-TRACE repository.

```bash
gtrace-local init demo --example demo
gtrace-local validate demo
gtrace-local normalize demo --repo-root /path/to/G-TRACE
gtrace-local candidates demo
gtrace-local score demo --backend neural
gtrace-local export demo
```

If PyTorch or a neural checkpoint is unavailable, the CLI can fall back to the
deterministic explainable scorer.

## Figures

PDF schematics are available in `local_builder/figures/`:

- `fig1_gtrace_overview.pdf`
- `fig2_local_builder_workflow.pdf`
- `fig3_kgfm_light_architecture.pdf`
- `figS1_training_evaluation_design.pdf`
- `figS2_local_outputs_structure.pdf`

Regenerate them with:

```bash
MPLCONFIGDIR=/tmp/matplotlib-gtrace python3 local_builder/scripts/make_article_figures.py
```

## Privacy

The workflow is designed for user-controlled local execution. User-provided
tables are processed in a project workspace selected by the user, while the
public G-TRACE schema and prior graph are used as reference knowledge for
normalization, context construction, and review-priority scoring.
