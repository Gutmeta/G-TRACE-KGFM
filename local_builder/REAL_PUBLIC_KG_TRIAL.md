# Real Public KG Trial

This note records the first real public biomedical KG pretraining trial for
G-TRACE Local Builder.

## Sources Tried

- TRRUST human TF-target relations
  - URL: `https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv`
  - Raw rows: 9,396
  - Mapped schema: `tf_target`
- Reactome NCBI-to-pathway mappings
  - URL: `https://reactome.org/download/current/NCBI2Reactome_All_Levels.txt`
  - Human cleaned rows: 156,329
  - Mapped schema: `pathway_gene`

Generated public pretraining data:

```text
positive triples: 165,725
sampled negatives: 165,725
training rows: 331,450
```

Vocabulary extension from `pretrain_train.tsv`:

```text
added entities: 17,393
total entities: 20,708
added relations: 0
total relations: 26
```

The first trial above kept public IDs as external entities. A second trial added
an explicit public gene identifier mapping step through
`data/dictionaries/gene_dictionary.tsv` before source TSV normalization:

```text
TRRUST mapped rows: 5,478 / 9,396
Reactome mapped human rows: 43,726 / 156,329
aligned positive triples: 49,204
aligned sampled negatives: 49,198
aligned training rows: 98,402
aligned added entities: 2,436
aligned total entities: 5,751
aligned added relations: 0
aligned total relations: 26
```

## Commands

```bash
PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-kg \
  --schema tf_target \
  --input local_builder/pretraining_data/cleaned/trrust_tf_target.cleaned.tsv \
  --output local_builder/pretraining_data/sources/trrust_tf_target_edges.tsv \
  --source-database TRRUST

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-kg \
  --schema pathway_gene \
  --input local_builder/pretraining_data/cleaned/reactome_pathway_gene.cleaned.tsv \
  --output local_builder/pretraining_data/sources/reactome_pathway_gene_edges.tsv \
  --source-database Reactome
```

G-TRACE ID-aligned mapping:

```bash
PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-gene-ids \
  --schema trrust_tf_target \
  --input local_builder/pretraining_data/cleaned/trrust_tf_target.cleaned.tsv \
  --output local_builder/pretraining_data/cleaned/trrust_tf_target.gtrace_ids.tsv

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-gene-ids \
  --schema reactome_pathway_gene \
  --input local_builder/pretraining_data/cleaned/reactome_pathway_gene.cleaned.tsv \
  --output local_builder/pretraining_data/cleaned/reactome_pathway_gene.gtrace_ids.tsv

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-kg \
  --schema tf_target \
  --input local_builder/pretraining_data/cleaned/trrust_tf_target.gtrace_ids.tsv \
  --output local_builder/pretraining_data/sources_gtrace_ids/trrust_tf_target_edges.tsv \
  --source-database TRRUST

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder map-public-kg \
  --schema pathway_gene \
  --input local_builder/pretraining_data/cleaned/reactome_pathway_gene.gtrace_ids.tsv \
  --output local_builder/pretraining_data/sources_gtrace_ids/reactome_pathway_gene_edges.tsv \
  --source-database Reactome

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder build-pretraining-data \
  --sources-dir local_builder/pretraining_data/sources_gtrace_ids \
  --output-dir local_builder/pretraining_data/normalized_gtrace_ids \
  --training-file local_builder/training_data/pretrain_train_gtrace_ids.tsv

PYTHONPATH=local_builder/src python3 -m gtrace_local_builder extend-vocab-from-triples \
  --data-dir local_builder/training_data \
  --triple-file local_builder/training_data/pretrain_train_gtrace_ids.tsv
```

Trial pretraining:

```bash
PYTHONPATH=local_builder/src local_builder/.venv/bin/python -m gtrace_local_builder train-neural \
  --data-dir local_builder/training_data \
  --train-file pretrain_train_gtrace_ids.tsv \
  --checkpoint local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_trial.pt \
  --metrics local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_trial_metrics.json \
  --epochs 2 \
  --batch-size 1024 \
  --hidden-dim 64 \
  --heads 4 \
  --pos-context 8 \
  --neg-context 16 \
  --local-limit 16 \
  --loss hybrid \
  --relation-dropout 0.2
```

Trial fine-tuning:

```bash
PYTHONPATH=local_builder/src local_builder/.venv/bin/python -m gtrace_local_builder train-neural \
  --data-dir local_builder/training_data \
  --train-file train.tsv \
  --checkpoint local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_finetuned_trial.pt \
  --init-checkpoint local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_trial.pt \
  --epochs 3 \
  --batch-size 512 \
  --hidden-dim 64 \
  --heads 4 \
  --pos-context 8 \
  --neg-context 16 \
  --local-limit 16 \
  --loss hybrid \
  --relation-dropout 0.2
```

Strict relation-holdout fine-tuning:

```bash
PYTHONPATH=local_builder/src local_builder/.venv/bin/python -m gtrace_local_builder train-neural \
  --data-dir local_builder/training_data \
  --train-file relation_holdout_train.tsv \
  --checkpoint local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_strict_relation_trial.pt \
  --init-checkpoint local_builder/models/gtrace_domain_kgfm_real_pretrained_gtrace_ids_trial.pt \
  --epochs 3 \
  --batch-size 512 \
  --hidden-dim 64 \
  --heads 4 \
  --pos-context 8 \
  --neg-context 16 \
  --local-limit 16 \
  --loss hybrid \
  --relation-dropout 0.2
```

## Result

The real public KG data path works. The unaligned trial was useful as a
pipeline check, but it did not improve transfer metrics:

```text
test: neural MRR=0.0954 H@10=0.2302; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0618 H@10=0.1317; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0260 H@10=0.0479; confidence MRR=0.0323 H@10=0.0685
```

The G-TRACE ID-aligned trial improved the ordinary test split over the
unaligned trial and confidence baseline, but did not pass the stronger transfer
criteria:

```text
non-strict fine-tune
test: neural MRR=0.1015 H@10=0.2370; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0646 H@10=0.1425; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0305 H@10=0.0571; confidence MRR=0.0323 H@10=0.0685

strict relation-holdout fine-tune
test: neural MRR=0.1105 H@10=0.2573; confidence MRR=0.0736 H@10=0.1670
entity_holdout: neural MRR=0.0655 H@10=0.1545; confidence MRR=0.0670 H@10=0.1533
relation_holdout: neural MRR=0.0267 H@10=0.0525; confidence MRR=0.0323 H@10=0.0685
```

## Interpretation

This should be treated as a successful integration test, not as a successful
strong-transfer result. The identifier alignment step helped reduce the
external-ID island problem, but it is still not enough for the target claims
that entity-holdout MRR/Hits@10 should beat baseline by 10-20%+ and strict
relation-holdout raw neural should clearly exceed confidence baseline.

The likely remaining bottlenecks are:

- Mapping is limited to genes covered by `data/dictionaries/gene_dictionary.tsv`;
  many Reactome genes remain outside the current G-TRACE disease-scope gene set.
- The trial used a deliberately lightweight context configuration.
- Public KG relation distributions are dominated by pathway-gene rows, so
  balanced source sampling is needed before final pretraining.
- Only TRRUST and Reactome were included; a stronger domain pretraining run
  should add PPI, disease-gene, cell-marker, ligand-receptor, and pathway sets.
- The current benchmark is internal; an independent gastric cascade dataset is
  still required for an external transfer claim.

Next steps:

1. Balance pretraining batches across TF-target, pathway-gene, PPI,
   disease-gene, and cell-marker sources.
2. Add HGNC/Entrez/Ensembl/UniProt mapping refresh and unmapped-gene audit.
3. Build a cached pretraining tensor dataset instead of dynamic full-KG
   tensorization.
4. Compare no-pretraining, TRRUST-only, Reactome-only, and combined pretraining
   under the external benchmark protocol.
5. Run multi-seed bootstrap summaries before any strong-transfer wording.
