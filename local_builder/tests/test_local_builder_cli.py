from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gtrace_local_builder.id_mapping import map_reactome_pathway_gene_ids, map_trrust_tf_target_genes
from gtrace_local_builder.public_kg import map_public_kg_tsv
from gtrace_local_builder.transfer_eval import evaluate_prediction_tsv, relative_improvement


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "local_builder" / "src"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class LocalBuilderCliTest(unittest.TestCase):
    def run_cli(self, *args: str, workspace: Path) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        return subprocess.run(
            [sys.executable, "-m", "gtrace_local_builder", *args, "--workspace", str(workspace)],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=True,
        )

    def test_demo_pipeline_writes_only_project_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            self.run_cli("init", "demo", "--example", "demo", workspace=workspace)
            self.run_cli("validate", "demo", workspace=workspace)
            self.run_cli("normalize", "demo", workspace=workspace)
            self.run_cli("candidates", "demo", workspace=workspace)
            self.run_cli("score", "demo", workspace=workspace)
            self.run_cli("export", "demo", workspace=workspace)

            project = workspace / "demo"
            scores = read_tsv(project / "outputs" / "kgfm_scores.tsv")
            queue = read_tsv(project / "outputs" / "review_queue.tsv")
            local_edges = read_tsv(project / "outputs" / "local_release" / "gene_cell_edges.tsv")

            self.assertEqual(len(scores), 3)
            self.assertEqual(len(queue), 3)
            self.assertGreaterEqual(float(scores[0]["kgfm_score"]), float(scores[-1]["kgfm_score"]))
            self.assertTrue((project / "outputs" / "graphml" / "local_graph.graphml").exists())
            self.assertTrue((project / "outputs" / "neo4j" / "nodes.tsv").exists())
            self.assertTrue((project / "outputs" / "neo4j" / "relations.tsv").exists())
            self.assertTrue(all(row["curator_status"] == "needs_review" for row in local_edges))
            self.assertTrue(all("model_score_is_review_priority_only" in row["review_basis"] for row in queue))

    def test_training_data_export_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "training_data"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gtrace_local_builder",
                    "build-training-data",
                    "--output",
                    str(output),
                    "--max-candidates",
                    "25",
                ],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertTrue((output / "train.tsv").exists())
            self.assertTrue((output / "relation_holdout_support.tsv").exists())
            self.assertTrue((output / "relation_holdout_eval.tsv").exists())
            self.assertGreater(len(read_tsv(output / "positive_triples.tsv")), 0)
            self.assertEqual(len(read_tsv(output / "candidate_triples.tsv")), 25)

    def test_pretraining_data_export_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "pretraining"
            train_file = Path(tmp) / "pretrain_train.tsv"
            env = dict(os.environ)
            env["PYTHONPATH"] = str(SRC)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gtrace_local_builder",
                    "build-pretraining-data",
                    "--sources-dir",
                    str(REPO_ROOT / "local_builder" / "examples" / "pretraining_sources"),
                    "--output-dir",
                    str(output),
                    "--training-file",
                    str(train_file),
                ],
                cwd=REPO_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertTrue((output / "pretraining_positive_triples.tsv").exists())
            self.assertTrue((output / "pretraining_sampled_negative_triples.tsv").exists())
            self.assertTrue(train_file.exists())
            self.assertGreaterEqual(len(read_tsv(train_file)), 5)

    def test_public_kg_mapping_and_transfer_eval_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "cell_marker_source.tsv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    delimiter="\t",
                    fieldnames=["gene_symbol", "cell_name", "marker_score", "source_database"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "gene_symbol": "EPCAM",
                        "cell_name": "malignant epithelial cell",
                        "marker_score": "0.91",
                        "source_database": "demo_cell_marker",
                    }
                )
            mapped = Path(tmp) / "mapped.tsv"
            summary = map_public_kg_tsv(
                source,
                mapped,
                "cell_marker",
                source_database="demo_public_biomed",
            )
            self.assertGreater(summary.written_rows, 0)
            mapped_rows = read_tsv(mapped)
            self.assertIn("source_type", mapped_rows[0])

        external = evaluate_prediction_tsv(
            REPO_ROOT / "local_builder" / "examples" / "external_benchmark" / "stad_external_predictions_seed13.tsv",
            metrics=("mrr", "hits_at_10"),
        )
        self.assertTrue(external["validation"]["is_valid"])
        self.assertIn("neural_score", external["metrics"])
        gain = relative_improvement(
            external["metrics"]["neural_score"]["mrr"],
            external["metrics"]["confidence_score"]["mrr"],
        )
        self.assertGreater(gain["absolute_delta"], 0)

    def test_public_gene_id_mapping_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dictionary = root / "gene_dictionary.tsv"
            with dictionary.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    delimiter="\t",
                    fieldnames=[
                        "gene_id",
                        "hgnc_symbol",
                        "gene_name",
                        "aliases",
                        "entrez_id",
                        "ensembl_id",
                        "hgnc_id",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "gene_id": "G1",
                        "hgnc_symbol": "EPCAM",
                        "gene_name": "epithelial cell adhesion molecule",
                        "aliases": "TACSTD1",
                        "entrez_id": "4072",
                        "ensembl_id": "ENSG00000119888",
                        "hgnc_id": "HGNC:11529",
                    }
                )
                writer.writerow(
                    {
                        "gene_id": "G2",
                        "hgnc_symbol": "CDH1",
                        "gene_name": "cadherin 1",
                        "aliases": "",
                        "entrez_id": "999",
                        "ensembl_id": "ENSG00000039068",
                        "hgnc_id": "HGNC:1748",
                    }
                )

            trrust = root / "trrust.tsv"
            with trrust.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    delimiter="\t",
                    fieldnames=[
                        "tf_symbol",
                        "target_gene_symbol",
                        "mode_of_regulation",
                        "publication_ids",
                        "source_database",
                        "confidence_score",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "tf_symbol": "TACSTD1",
                        "target_gene_symbol": "CDH1",
                        "mode_of_regulation": "Activation",
                        "publication_ids": "PMID:1",
                        "source_database": "TRRUST",
                        "confidence_score": "0.9",
                    }
                )
            trrust_out = root / "trrust_mapped.tsv"
            trrust_summary = map_trrust_tf_target_genes(trrust, trrust_out, dictionary)
            trrust_rows = read_tsv(trrust_out)
            self.assertEqual(trrust_summary.written_rows, 1)
            self.assertEqual(trrust_rows[0]["tf_gene_id"], "G1")
            self.assertEqual(trrust_rows[0]["target_gene_id"], "G2")

            reactome = root / "reactome.tsv"
            with reactome.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    delimiter="\t",
                    fieldnames=[
                        "gene_id",
                        "pathway_id",
                        "pathway_name",
                        "evidence_code",
                        "species",
                        "source_database",
                        "confidence_score",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "gene_id": "4072",
                        "pathway_id": "R-HSA-DEMO",
                        "pathway_name": "demo pathway",
                        "evidence_code": "IEA",
                        "species": "Homo sapiens",
                        "source_database": "Reactome",
                        "confidence_score": "0.8",
                    }
                )
            reactome_out = root / "reactome_mapped.tsv"
            reactome_summary = map_reactome_pathway_gene_ids(reactome, reactome_out, dictionary)
            reactome_rows = read_tsv(reactome_out)
            self.assertEqual(reactome_summary.written_rows, 1)
            self.assertEqual(reactome_rows[0]["gene_id"], "G1")
            self.assertEqual(reactome_rows[0]["entrez_id"], "4072")


if __name__ == "__main__":
    unittest.main()
