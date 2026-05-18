# Public KG Pretraining Source Mapping

This directory documents the offline bridge from public biomedical KG exports to
the TSV protocol consumed by `gtrace_local_builder.pretraining`.

`public_biomed_edges.tsv` shows the final standard shape:

```text
edge_id, source_type, source_id, source_name, predicate, target_type,
target_id, target_name, disease_stage_id, cell_context, confidence_score,
evidence_source, source_database, notes
```

The mapper module is intentionally not wired into the CLI yet. The main thread
can integrate it later without changing the pretraining TSV contract.

## Offline Workflow

1. Download source databases outside G-TRACE, following each database license.
   Recommended source families are:
   - PPI: STRING, BioGRID
   - Pathway-gene membership: Reactome, MSigDB
   - TF-target regulation: DoRothEA, TRRUST
   - Disease-gene associations: Open Targets, CTD, DisGeNET
   - Cell markers: CellMarker, PanglaoDB

2. Clean each download into a local TSV before mapping:
   - keep the intended species, usually human for gastric lesion work
   - remove source-specific comments, headers, duplicate rows, and malformed IDs
   - normalize gene symbols, pathway IDs, disease IDs, and cell labels where possible
   - preserve evidence fields, scores, publication IDs, species, tissue, and source names
   - keep private or unpublished project data out of these public-pretraining files

3. Map each cleaned TSV with `gtrace_local_builder.public_kg`. The functions do
   not download anything and only read local TSV files.

```python
from pathlib import Path

from gtrace_local_builder.public_kg import (
    load_public_kg_source_config,
    map_public_kg_tsv,
)

config = load_public_kg_source_config(
    Path("local_builder/config/public_kg_sources.json")
)

summary = map_public_kg_tsv(
    Path("cleaned/string_human_ppi.tsv"),
    Path("local_builder/pretraining_data/sources/string_ppi.tsv"),
    "ppi",
    config,
    source_database="STRING",
    id_prefix="STRINGPPI",
)
print(summary)
```

Convenience wrappers are also available:

```python
from pathlib import Path
from gtrace_local_builder.public_kg import map_cell_marker_tsv

map_cell_marker_tsv(
    Path("cleaned/panglaodb_markers.tsv"),
    Path("local_builder/pretraining_data/sources/panglaodb_markers.tsv"),
    source_database="PanglaoDB",
    id_prefix="PANGMARKER",
)
```

4. Put mapped standard TSV files under
   `local_builder/pretraining_data/sources/`, then run the existing pretraining
   builder:

```bash
PYTHONPATH=local_builder/src python3 -m gtrace_local_builder build-pretraining-data \
  --sources-dir local_builder/pretraining_data/sources \
  --training-file local_builder/training_data/pretrain_train.tsv
```

## Mapper Schemas

The default schemas are also described in
`local_builder/config/public_kg_sources.json`.

- `ppi`: maps gene/protein pairs to `Gene interacts_with Gene`
- `pathway_gene`: maps pathway memberships to `Pathway involves_gene Gene`
- `tf_target`: maps TF-target rows to `Gene transcriptionally_regulates Gene`,
  with activation/repression optionally mapped to `promotes` or `inhibits`
- `disease_gene`: maps associations to `Gene associated_with DiseaseStage`,
  with explicit up/down/enriched direction preserved when supplied
- `cell_marker`: maps marker rows to `Gene marker_of Cell`, with high/low
  expression predicates preserved when supplied

Rows missing the minimum source ID, target ID, node types, or predicate are
skipped. Optional fields are left blank or filled from conservative defaults.

## Licensing and Privacy

- This repository does not redistribute STRING, BioGRID, Reactome, MSigDB,
  DoRothEA, TRRUST, Open Targets, CTD, DisGeNET, CellMarker, or PanglaoDB data.
- Check and record the license, version, and access date for each downloaded
  source before generating derived TSVs.
- The mapper is offline by design. Do not add download logic here.
- Do not upload private patient, cohort, unpublished lab, or partner data into
  public pretraining source files.
- Keep source provenance in `source_database`, `evidence_source`, and `notes`
  so downstream users can audit where each edge came from.
