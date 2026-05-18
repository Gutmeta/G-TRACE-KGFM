# External Gastric Cancer Benchmark Protocol

This directory contains a minimal offline protocol for evaluating G-TRACE local_builder transfer behavior on external gastric cancer evidence. It is intentionally independent from the CLI and neural training code so that benchmark construction, multi-seed aggregation, bootstrap confidence intervals, and ablations can be reviewed separately.

## Prediction TSV Schema

Every external benchmark prediction file must be a tab-separated file with exactly these required columns:

| column | meaning |
| --- | --- |
| `candidate_id` | Candidate target entity being ranked inside a query group. |
| `query_group` | Query anchor, for example `GENE:ERBB2`, `STAGE:Advanced`, or `PATHWAY:EMT`. |
| `relation_label` | Relation being evaluated, for example `gene-cell`, `gene-stage`, `pathway-stage`, or `pathway-gene`. |
| `label` | Gold label, normally `1` for positive and `0` for negative. |
| `confidence_score` | Non-neural evidence or local_builder confidence baseline score. |
| `neural_score` | Model score for the same candidate. |
| `dataset_id` | External dataset or curated benchmark identifier. |
| `source_kind` | Evidence family such as `scRNA_marker`, `TCGA_STAD_DEG`, `pathway_enrichment`, or `literature_gold`. |

Rows are ranked within `dataset_id/query_group/relation_label`. Bootstrap resampling uses this grouped query/relation unit, not individual rows.

## Building the External Gastric Benchmark

Use sources that are independent from the local_builder training triples and record source accession, processing date, and exclusion checks in the benchmark manifest.

1. scRNA marker to `gene-cell`: start from a public gastric cancer scRNA atlas, harmonize cell type labels, call or import marker genes per malignant, stromal, immune, and epithelial cluster, then create positive `gene-cell` rows. Sample negatives from expressed non-marker genes matched by expression and detection rate.

2. TCGA-STAD DEG to `gene-stage`: compute differential expression for stage, Lauren subtype, nodal status, or progression-relevant contrasts. Map significant genes to stage or phenotype nodes as positives. Sample negatives from measured genes matched by expression and gene biotype.

3. Pathway enrichment to `pathway-stage` and `pathway-gene`: run pathway enrichment on DEG modules or stage-associated marker sets. Use FDR-significant pathway-stage links and pathway member genes as positives. Sample negatives from non-enriched pathways or same-size pathway candidates.

4. Literature small gold standard: manually curate a compact set of gastric cancer facts from papers, reviews, or guidelines. Keep PMID/DOI evidence outside this TSV or in a separate manifest, freeze the candidate pool before scoring, and include hard negatives that are plausible but unsupported.

## Multi-Seed and Ablation Criteria

Recommended reporting:

- Run at least 5 seeds for the full model and each ablation.
- Report mean, standard deviation, min, max, and median for `mrr`, `hits_at_10`, and `auc_like_accuracy`.
- Report bootstrap deltas for `neural_score - confidence_score` with a fixed seed and at least 10,000 bootstrap iterations for final claims.
- Treat `mrr` as the primary ranking endpoint and `auc_like_accuracy` as the pairwise sanity endpoint.

Suggested pass criteria for a strong-transfer claim:

- Full model mean `mrr` and `auc_like_accuracy` exceed the confidence baseline on the external benchmark.
- Bootstrap 95% CI lower bound for full model `mrr` delta is greater than 0.
- Full model beats each ablation mean on primary `mrr`.
- No single seed accounts for the claimed gain; report all seed-level TSV or JSON inputs.
- Ablations include at minimum `no_pathway`, `no_pretraining`, and a relation- or label-shuffled control when feasible.

## Python Usage

```python
from gtrace_local_builder.transfer_eval import (
    aggregate_seed_metrics,
    bootstrap_metric_delta,
    evaluate_prediction_tsv,
    summarize_transfer_eval,
)

internal = aggregate_seed_metrics([
    "local_builder/models/gtrace_domain_kgfm_v0_2_eval.json",
    "local_builder/models/gtrace_domain_kgfm_v0_2_pairwise_eval.json",
])

external = evaluate_prediction_tsv(
    "local_builder/examples/external_benchmark/stad_external_predictions_seed13.tsv"
)

summary = summarize_transfer_eval(
    eval_metric_jsons=[
        "local_builder/models/gtrace_domain_kgfm_v0_2_eval.json",
        "local_builder/models/gtrace_domain_kgfm_v0_2_pairwise_eval.json",
    ],
    prediction_tsvs=[
        "local_builder/examples/external_benchmark/stad_external_predictions_seed13.tsv",
        "local_builder/examples/external_benchmark/stad_external_predictions_no_pathway_seed13.tsv",
    ],
    bootstrap_iterations=10000,
    bootstrap_seed=13,
)
```

The example TSVs in this directory are toy protocol fixtures only; replace them with frozen external benchmark predictions before using the summary for evidence.
