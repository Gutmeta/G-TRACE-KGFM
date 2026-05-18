# Model Card: gtrace-domain-kgfm-v0.3

## Summary

`gtrace-domain-kgfm-v0.3` is the inductive-transfer branch of the G-TRACE
Domain KGFM prototype. It adds relation text encoding, support prototype
aggregation, optional relation ID dropout, and confidence-matched negatives on
top of the v0.2 pairwise checkpoint.

## Checkpoints

- `gtrace_domain_kgfm_v0_3_inductive.pt`: relation-dropout checkpoint trained
  with hybrid ranking loss and confidence-matched negatives.
- `gtrace_domain_kgfm_v0_3_inductive_nodrop.pt`: ablation without relation ID
  dropout.

Both are ignored local binary artifacts.

## Evaluation

`gtrace_domain_kgfm_v0_3_inductive.pt`:

```text
test: neural MRR=0.1168 H@10=0.2506; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0743 H@10=0.1641; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0297 H@10=0.0616; confidence MRR=0.0323 H@10=0.0685
```

`gtrace_domain_kgfm_v0_3_inductive_nodrop.pt`:

```text
test: neural MRR=0.1178 H@10=0.2596; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0748 H@10=0.1689; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0299 H@10=0.0594; confidence MRR=0.0323 H@10=0.0685
```

## Interpretation

The harder confidence-matched split lowers the confidence baseline and shows a
clearer entity-holdout gain. Raw strict relation transfer is still not above
baseline. The correct next claim is therefore: v0.3 improves the inductive
training apparatus and exposes the remaining bottleneck; true strong relation
transfer still needs real multi-source public KG pretraining and external
gastric benchmarks.
