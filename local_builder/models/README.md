# Models

This folder contains lightweight model artifacts for G-TRACE Local Builder.

Recommended published artifacts:

- `gtrace_domain_kgfm_v0_3_inductive.pt`: default neural review-prioritization
  checkpoint used by `gtrace-local score --backend neural`.
- `gtrace_domain_kgfm_v0_3_inductive_eval.json`: internal evaluation metrics
  for the default checkpoint.
- `gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial.pt`:
  ID-aligned public KG pretraining trial checkpoint, included for methods
  transparency.
- `gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial_eval.json`:
  strict relation-holdout evaluation for the public KG trial.
- `gtrace_kgfm_light_v0.json`: deterministic fallback scorer used when PyTorch
  or a neural checkpoint is unavailable.

Model semantics:

- Scores are for human review prioritization.
- Scores do not automatically assert biological facts.
- The current public KG pretraining trial is a prototype and should not be
  described as a validated strong-transfer foundation model.
