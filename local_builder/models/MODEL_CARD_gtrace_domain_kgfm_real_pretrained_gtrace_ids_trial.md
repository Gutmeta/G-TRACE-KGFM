# Model Card: gtrace-domain-kgfm real public KG ID-aligned trial

## Summary

This is an offline prototype checkpoint family for G-TRACE Local Builder. It
pretrains `gtrace-domain-kgfm-v0.3` on real public biomedical KG rows from
TRRUST and Reactome after mapping public gene identifiers back to G-TRACE Gene
IDs through `data/dictionaries/gene_dictionary.tsv`.

This model family is for local review-priority experiments only. It should not
be treated as a validated biological fact generator.

## Data

Aligned public KG rows:

```text
TRRUST TF-target rows: 5,478
Reactome pathway-gene rows: 43,726
positive triples: 49,204
sampled negatives: 49,198
training rows: 98,402
```

Vocabulary extension:

```text
added entities: 2,436
total entities: 5,751
added relations: 0
total relations: 26
```

## Checkpoints

- `gtrace_domain_kgfm_real_pretrained_gtrace_ids_trial.pt`: public KG
  pretraining checkpoint.
- `gtrace_domain_kgfm_real_pretrained_gtrace_ids_finetuned_trial.pt`: standard
  G-TRACE fine-tune checkpoint.
- `gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial.pt`:
  strict relation-holdout fine-tune checkpoint.

Binary checkpoints are ignored local artifacts.

## Evaluation

Standard fine-tune:

```text
test: neural MRR=0.1015 H@10=0.2370; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0646 H@10=0.1425; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0305 H@10=0.0571; confidence MRR=0.0323 H@10=0.0685
```

Strict relation-holdout fine-tune:

```text
test: neural MRR=0.1105 H@10=0.2573; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0655 H@10=0.1545; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0267 H@10=0.0525; confidence MRR=0.0323 H@10=0.0685
```

## Interpretation

The ID-aligned public KG trial improves the ordinary test split relative to the
first unaligned trial and the confidence baseline. It still does not establish
strong transfer: entity-holdout is approximately baseline-level and strict
relation-holdout raw neural remains below the confidence baseline.

The next useful experiments are balanced multi-source pretraining, broader gene
identifier coverage, external gastric cascade benchmarks, and multi-seed
bootstrap summaries.
