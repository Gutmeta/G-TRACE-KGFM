from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .tsv import read_tsv, split_pipe, write_tsv


TRRUST_MAPPED_FIELDS = [
    "tf_gene_id",
    "tf_symbol",
    "target_gene_id",
    "target_gene_symbol",
    "mode_of_regulation",
    "publication_ids",
    "source_database",
    "confidence_score",
    "mapping_notes",
]

REACTOME_MAPPED_FIELDS = [
    "gene_id",
    "gene_symbol",
    "entrez_id",
    "pathway_id",
    "pathway_name",
    "evidence_code",
    "species",
    "source_database",
    "confidence_score",
    "mapping_notes",
]


@dataclass(frozen=True)
class GeneIdMappingSummary:
    input_path: Path
    output_path: Path
    schema: str
    input_rows: int
    written_rows: int
    skipped_rows: int
    mapped_gene_values: int
    unmapped_gene_values: int


def load_gene_dictionary(dictionary_path: Path) -> dict[str, dict[str, str]]:
    """Build an identifier index from G-TRACE gene_dictionary.tsv.

    Keys are prefixed to avoid accidental collisions between Entrez IDs,
    symbols, Ensembl IDs, and HGNC IDs.
    """
    index: dict[str, dict[str, str]] = {}
    for row in read_tsv(dictionary_path):
        canonical = {
            "gene_id": row.get("gene_id", ""),
            "hgnc_symbol": row.get("hgnc_symbol", ""),
            "entrez_id": row.get("entrez_id", ""),
            "hgnc_id": row.get("hgnc_id", ""),
            "ensembl_id": row.get("ensembl_id", ""),
            "gene_name": row.get("gene_name", ""),
        }
        for key in _identifier_keys(row):
            index.setdefault(key, canonical)
    return index


def map_trrust_tf_target_genes(
    input_path: Path,
    output_path: Path,
    dictionary_path: Path,
    keep_unmapped: bool = False,
) -> GeneIdMappingSummary:
    """Map cleaned TRRUST rows from gene symbols to G-TRACE Gene IDs."""
    index = load_gene_dictionary(dictionary_path)
    rows = read_tsv(input_path)
    mapped: list[dict[str, str]] = []
    mapped_values = 0
    unmapped_values = 0
    for row in rows:
        tf = _lookup_gene(index, row.get("tf_symbol", ""))
        target = _lookup_gene(index, row.get("target_gene_symbol", ""))
        missing = []
        if tf:
            mapped_values += 1
        else:
            unmapped_values += 1
            missing.append(f"unmapped_tf:{row.get('tf_symbol', '')}")
        if target:
            mapped_values += 1
        else:
            unmapped_values += 1
            missing.append(f"unmapped_target:{row.get('target_gene_symbol', '')}")
        if missing and not keep_unmapped:
            continue
        mapped.append(
            {
                "tf_gene_id": tf.get("gene_id", row.get("tf_symbol", "")) if tf else row.get("tf_symbol", ""),
                "tf_symbol": tf.get("hgnc_symbol", row.get("tf_symbol", "")) if tf else row.get("tf_symbol", ""),
                "target_gene_id": target.get("gene_id", row.get("target_gene_symbol", "")) if target else row.get("target_gene_symbol", ""),
                "target_gene_symbol": target.get("hgnc_symbol", row.get("target_gene_symbol", "")) if target else row.get("target_gene_symbol", ""),
                "mode_of_regulation": row.get("mode_of_regulation", ""),
                "publication_ids": row.get("publication_ids", ""),
                "source_database": row.get("source_database", "TRRUST"),
                "confidence_score": row.get("confidence_score", ""),
                "mapping_notes": ";".join(missing) if missing else "mapped_to_gtrace_gene_id",
            }
        )
    written = write_tsv(output_path, mapped, TRRUST_MAPPED_FIELDS)
    return GeneIdMappingSummary(
        input_path=Path(input_path),
        output_path=Path(output_path),
        schema="trrust_tf_target",
        input_rows=len(rows),
        written_rows=written,
        skipped_rows=len(rows) - written,
        mapped_gene_values=mapped_values,
        unmapped_gene_values=unmapped_values,
    )


def map_reactome_pathway_gene_ids(
    input_path: Path,
    output_path: Path,
    dictionary_path: Path,
    keep_unmapped: bool = False,
) -> GeneIdMappingSummary:
    """Map cleaned Reactome NCBI gene IDs to G-TRACE Gene IDs."""
    index = load_gene_dictionary(dictionary_path)
    rows = read_tsv(input_path)
    mapped: list[dict[str, str]] = []
    mapped_values = 0
    unmapped_values = 0
    for row in rows:
        gene = _lookup_gene(index, row.get("gene_id", ""), preferred=("entrez", "symbol", "ensembl", "hgnc"))
        missing = []
        if gene:
            mapped_values += 1
        else:
            unmapped_values += 1
            missing.append(f"unmapped_entrez:{row.get('gene_id', '')}")
        if missing and not keep_unmapped:
            continue
        mapped.append(
            {
                "gene_id": gene.get("gene_id", row.get("gene_id", "")) if gene else row.get("gene_id", ""),
                "gene_symbol": gene.get("hgnc_symbol", row.get("gene_id", "")) if gene else row.get("gene_id", ""),
                "entrez_id": gene.get("entrez_id", row.get("gene_id", "")) if gene else row.get("gene_id", ""),
                "pathway_id": row.get("pathway_id", ""),
                "pathway_name": row.get("pathway_name", ""),
                "evidence_code": row.get("evidence_code", ""),
                "species": row.get("species", ""),
                "source_database": row.get("source_database", "Reactome"),
                "confidence_score": row.get("confidence_score", ""),
                "mapping_notes": ";".join(missing) if missing else "mapped_to_gtrace_gene_id",
            }
        )
    written = write_tsv(output_path, mapped, REACTOME_MAPPED_FIELDS)
    return GeneIdMappingSummary(
        input_path=Path(input_path),
        output_path=Path(output_path),
        schema="reactome_pathway_gene",
        input_rows=len(rows),
        written_rows=written,
        skipped_rows=len(rows) - written,
        mapped_gene_values=mapped_values,
        unmapped_gene_values=unmapped_values,
    )


def _identifier_keys(row: dict[str, str]) -> Iterable[str]:
    if row.get("hgnc_symbol"):
        yield f"symbol:{_norm_symbol(row['hgnc_symbol'])}"
    if row.get("entrez_id"):
        yield f"entrez:{row['entrez_id'].strip()}"
    if row.get("hgnc_id"):
        yield f"hgnc:{row['hgnc_id'].strip().casefold()}"
    if row.get("ensembl_id"):
        yield f"ensembl:{row['ensembl_id'].strip().casefold()}"
    for alias in split_pipe(row.get("aliases", "")):
        if alias:
            yield f"symbol:{_norm_symbol(alias)}"


def _lookup_gene(
    index: dict[str, dict[str, str]],
    value: str,
    preferred: tuple[str, ...] = ("symbol", "entrez", "ensembl", "hgnc"),
) -> dict[str, str] | None:
    text = (value or "").strip()
    if not text:
        return None
    candidates = {
        "symbol": f"symbol:{_norm_symbol(text)}",
        "entrez": f"entrez:{text}",
        "ensembl": f"ensembl:{text.casefold()}",
        "hgnc": f"hgnc:{text.casefold()}",
    }
    for kind in preferred:
        match = index.get(candidates[kind])
        if match:
            return match
    return None


def _norm_symbol(value: str) -> str:
    return (value or "").strip().casefold()
