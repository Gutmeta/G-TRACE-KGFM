from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

from .candidate_builder import build_candidates
from .exporters import export_project
from .id_mapping import map_reactome_pathway_gene_ids, map_trrust_tf_target_genes
from .normalizer import CANDIDATE_FIELDS, EDGE_FIELDS, LOCAL_NODE_FIELDS, normalize_project
from .model import score_candidates
from .neural import build_context_cache, evaluate_checkpoint, score_candidates_neural, train_neural_model
from .paths import config_path, example_inputs, model_path, project_paths, repo_root
from .pretraining import build_pretraining_data, extend_training_vocab_from_triples
from .public_kg import load_public_kg_source_config, map_public_kg_tsv
from .schema import validate_project_inputs
from .training_data import build_training_data
from .transfer_eval import summarize_transfer_eval
from .tsv import write_tsv


EVIDENCE_FIELDS = [
    "evidence_id",
    "evidence_type",
    "source_kind",
    "source_id",
    "source_name",
    "evidence_sentence",
    "species",
    "disease_stage",
    "cell_context",
    "tissue_context",
    "extraction_method",
    "confidence_score",
    "curator_status",
    "notes",
]


def load_config() -> dict[str, object]:
    with config_path().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def release_dir(repo: Path) -> Path:
    return repo / "data" / "release"


def ensure_project_dirs(project_root: Path) -> None:
    for name in ("inputs", "work", "outputs"):
        (project_root / name).mkdir(parents=True, exist_ok=True)


def write_blank_inputs(inputs: Path) -> None:
    for filename, fields in LOCAL_NODE_FIELDS.items():
        path = inputs / filename
        if not path.exists():
            write_tsv(path, [], fields)
    for filename, fields in (
        ("evidence.tsv", EVIDENCE_FIELDS),
        ("candidate_edges.tsv", CANDIDATE_FIELDS),
        ("confirmed_edges.tsv", EDGE_FIELDS + ["relation_table"]),
    ):
        path = inputs / filename
        if not path.exists():
            write_tsv(path, [], fields)


def copy_example_inputs(example: str, inputs: Path) -> None:
    source = example_inputs(example)
    if not source.exists():
        raise FileNotFoundError(f"example not found: {source}")
    inputs.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.is_file():
            shutil.copy2(item, inputs / item.name)


def cmd_init(args: argparse.Namespace) -> int:
    paths = project_paths(args.project, args.workspace)
    ensure_project_dirs(paths.root)
    if args.example:
        copy_example_inputs(args.example, paths.inputs)
    else:
        write_blank_inputs(paths.inputs)
    print(f"Initialized local builder project: {paths.root}")
    print(f"Private inputs directory: {paths.inputs}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    paths = project_paths(args.project, args.workspace)
    result = validate_project_inputs(paths.inputs)
    for message in result.messages:
        print(message)
    return 0 if result.ok else 1


def cmd_normalize(args: argparse.Namespace) -> int:
    cfg = load_config()
    paths = project_paths(args.project, args.workspace)
    repo = repo_root(args.repo_root)
    summary = normalize_project(paths.inputs, paths.work, release_dir(repo))
    print(f"Normalized local project using schema {cfg['schema_version']}")
    print(f"Node rows: {summary.node_rows}")
    print(f"Candidate rows: {summary.candidate_rows}")
    print(f"Confirmed support rows: {summary.confirmed_rows}")
    print(f"Work directory: {paths.work}")
    return 0


def cmd_candidates(args: argparse.Namespace) -> int:
    paths = project_paths(args.project, args.workspace)
    summary = build_candidates(paths.work)
    print(f"Prepared scoring candidates: {summary.rows}")
    print(f"Source: {summary.source}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    cfg = load_config()
    paths = project_paths(args.project, args.workspace)
    repo = repo_root(args.repo_root)
    backend = args.backend
    checkpoint = Path(args.checkpoint) if args.checkpoint else model_path("models/gtrace_domain_kgfm_v0_3_inductive.pt")
    if backend in {"auto", "neural"} and checkpoint.exists():
        try:
            rows = score_candidates_neural(
                release_dir=release_dir(repo),
                work_dir=paths.work,
                output_dir=paths.outputs,
                checkpoint=checkpoint,
                scored_at=dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
                device=args.device,
            )
            print(f"Scored candidates with neural backend: {rows}")
            print(f"Wrote: {paths.outputs / 'kgfm_scores.tsv'}")
            return 0
        except RuntimeError as exc:
            if backend == "neural":
                raise
            print(f"Neural backend unavailable, falling back to explainable scorer: {exc}")
    elif backend == "neural":
        raise FileNotFoundError(f"Neural checkpoint not found: {checkpoint}")

    model_rel = str(cfg.get("model_path", "models/gtrace_kgfm_light_v0.json"))
    summary = score_candidates(
        release_dir=release_dir(repo),
        work_dir=paths.work,
        output_dir=paths.outputs,
        model_path=model_path(model_rel),
        hops=int(cfg.get("local_context_hops", 3)),
        scored_at=dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
    )
    print(f"Scored candidates: {summary.rows}")
    print(f"Wrote: {summary.output}")
    return 0


def cmd_build_training_data(args: argparse.Namespace) -> int:
    repo = repo_root(args.repo_root)
    output = Path(args.output).resolve()
    summary = build_training_data(
        repo_root=repo,
        output_dir=output,
        seed=args.seed,
        negatives_per_positive=args.negatives_per_positive,
        confidence_matched_per_positive=args.confidence_matched_per_positive,
        max_candidates=args.max_candidates,
    )
    print(f"Built training data: {summary.output_dir}")
    print(f"Positive triples: {summary.positives}")
    print(f"Hard negatives: {summary.hard_negatives}")
    print(f"Sampled negatives: {summary.sampled_negatives}")
    print(f"Confidence-matched negatives: {summary.confidence_matched_negatives}")
    print(f"Unlabeled candidates: {summary.candidates}")
    print(f"Train/valid/test: {summary.train_rows}/{summary.valid_rows}/{summary.test_rows}")
    print(f"Entity holdout eval rows: {summary.entity_holdout_rows}")
    print(f"Relation holdout eval rows: {summary.relation_holdout_eval_rows}")
    return 0


def cmd_train_neural(args: argparse.Namespace) -> int:
    summary = train_neural_model(
        data_dir=Path(args.data_dir).resolve(),
        checkpoint=Path(args.checkpoint).resolve(),
        metrics_path=Path(args.metrics).resolve(),
        epochs=args.epochs,
        batch_size=args.batch_size,
        hidden_dim=args.hidden_dim,
        heads=args.heads,
        lr=args.learning_rate,
        seed=args.seed,
        device=args.device,
        train_file=args.train_file,
        valid_file=args.valid_file,
        pos_context=args.pos_context,
        neg_context=args.neg_context,
        local_limit=args.local_limit,
        cache_dir=Path(args.cache_dir).resolve() if args.cache_dir else None,
        loss_type=args.loss,
        ranking_margin=args.ranking_margin,
        init_checkpoint=Path(args.init_checkpoint).resolve() if args.init_checkpoint else None,
        relation_dropout=args.relation_dropout,
    )
    print(f"Trained neural checkpoint: {summary.checkpoint}")
    print(f"Metrics: {summary.metrics_path}")
    print(f"Rows train/valid: {summary.train_rows}/{summary.valid_rows}")
    print(f"Epochs: {summary.epochs}; final_loss={summary.final_loss:.4f}")
    return 0


def cmd_build_context_cache(args: argparse.Namespace) -> int:
    split_files = [item.strip() for item in args.splits.split(",") if item.strip()] if args.splits else None
    summary = build_context_cache(
        data_dir=Path(args.data_dir).resolve(),
        output_dir=Path(args.output).resolve(),
        train_file=args.train_file,
        valid_file=args.valid_file,
        split_files=split_files,
        shard_size=args.shard_size,
        hidden_dim=args.hidden_dim,
        pos_context=args.pos_context,
        neg_context=args.neg_context,
        local_limit=args.local_limit,
        overwrite=args.overwrite,
    )
    print(f"Built context tensor cache: {summary.output_dir}")
    print(f"Shard size: {summary.shard_size}")
    for split, stats in summary.splits.items():
        print(f"{split}: rows={stats['rows']} shards={stats['shards']}")
    return 0


def cmd_build_pretraining_data(args: argparse.Namespace) -> int:
    include_gtrace_train = Path(args.include_gtrace_train).resolve() if args.include_gtrace_train else None
    summary = build_pretraining_data(
        sources_dir=Path(args.sources_dir).resolve(),
        output_dir=Path(args.output_dir).resolve(),
        training_file=Path(args.training_file).resolve(),
        seed=args.seed,
        negatives_per_positive=args.negatives_per_positive,
        include_gtrace_train=include_gtrace_train,
    )
    print(f"Built public biomedical pretraining data: {summary.output_dir}")
    print(f"Training file: {summary.training_file}")
    print(f"Positive triples: {summary.positives}")
    print(f"Sampled negatives: {summary.sampled_negatives}")
    print(f"Training rows: {summary.training_rows}")
    return 0


def cmd_extend_vocab_from_triples(args: argparse.Namespace) -> int:
    summary = extend_training_vocab_from_triples(
        data_dir=Path(args.data_dir).resolve(),
        triple_file=Path(args.triple_file).resolve(),
    )
    print(f"Extended entity vocabulary: {summary.entity_vocabulary}")
    print(f"Extended relation vocabulary: {summary.relation_vocabulary}")
    print(f"Added entities: {summary.added_entities}; total entities: {summary.total_entities}")
    print(f"Added relations: {summary.added_relations}; total relations: {summary.total_relations}")
    return 0


def cmd_map_public_kg(args: argparse.Namespace) -> int:
    schema_config = load_public_kg_source_config(Path(args.config).resolve()) if args.config else None
    summary = map_public_kg_tsv(
        input_path=Path(args.input).resolve(),
        output_path=Path(args.output).resolve(),
        schema=args.schema,
        schema_config=schema_config,
        source_database=args.source_database,
        id_prefix=args.id_prefix,
    )
    print(f"Mapped public KG TSV: {summary.output_path}")
    print(f"Schema: {summary.schema}")
    print(f"Rows input/written/skipped: {summary.input_rows}/{summary.written_rows}/{summary.skipped_rows}")
    return 0


def cmd_map_public_gene_ids(args: argparse.Namespace) -> int:
    dictionary = Path(args.dictionary).resolve()
    if args.schema == "trrust_tf_target":
        summary = map_trrust_tf_target_genes(
            input_path=Path(args.input).resolve(),
            output_path=Path(args.output).resolve(),
            dictionary_path=dictionary,
            keep_unmapped=args.keep_unmapped,
        )
    elif args.schema == "reactome_pathway_gene":
        summary = map_reactome_pathway_gene_ids(
            input_path=Path(args.input).resolve(),
            output_path=Path(args.output).resolve(),
            dictionary_path=dictionary,
            keep_unmapped=args.keep_unmapped,
        )
    else:
        raise ValueError(f"unsupported public gene ID mapping schema: {args.schema}")
    print(f"Mapped public gene IDs: {summary.output_path}")
    print(f"Schema: {summary.schema}")
    print(f"Rows input/written/skipped: {summary.input_rows}/{summary.written_rows}/{summary.skipped_rows}")
    print(f"Mapped gene values: {summary.mapped_gene_values}")
    print(f"Unmapped gene values: {summary.unmapped_gene_values}")
    return 0


def _split_cli_list(values: list[str] | None) -> list[str]:
    items: list[str] = []
    for value in values or []:
        items.extend(item.strip() for item in value.split(",") if item.strip())
    return items


def cmd_summarize_transfer_eval(args: argparse.Namespace) -> int:
    eval_jsons = _split_cli_list(args.eval_json)
    prediction_tsvs = _split_cli_list(args.prediction_tsv)
    summary = summarize_transfer_eval(
        eval_metric_jsons=eval_jsons or None,
        prediction_tsvs=prediction_tsvs or None,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(f"Wrote transfer evaluation summary: {output}")
    else:
        print(text, end="")
    return 0


def cmd_evaluate_neural(args: argparse.Namespace) -> int:
    summary = evaluate_checkpoint(
        data_dir=Path(args.data_dir).resolve(),
        checkpoint=Path(args.checkpoint).resolve(),
        metrics_path=Path(args.metrics).resolve(),
        batch_size=args.batch_size,
        device=args.device,
    )
    print(f"Wrote neural evaluation metrics: {summary.metrics_path}")
    print(f"Relation holdout strict: {summary.metrics.get('relation_holdout_is_strict')}")
    for split, metrics in summary.metrics.get("splits", {}).items():
        neural = metrics["neural"]
        calibrated = metrics["domain_calibrated"]
        baseline = metrics["confidence_baseline"]
        print(
            f"{split}: neural MRR={neural['mrr']:.4f} H@10={neural['hits_at_10']:.4f}; "
            f"domain MRR={calibrated['mrr']:.4f} H@10={calibrated['hits_at_10']:.4f}; "
            f"confidence MRR={baseline['mrr']:.4f} H@10={baseline['hits_at_10']:.4f}"
        )
    print(f"Raw transfer gate passed: {summary.metrics.get('raw_transfer_gate_passed', summary.metrics.get('transfer_gate_passed'))}")
    print(f"Baseline guard gate passed: {summary.metrics.get('baseline_guard_gate_passed')}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    cfg = load_config()
    thresholds = dict(cfg.get("score_thresholds", {}))
    paths = project_paths(args.project, args.workspace)
    summary = export_project(paths.work, paths.outputs, thresholds)
    print(f"Exported local scored edges: {summary.local_edges}")
    print(f"Review queue rows: {summary.review_rows}")
    print(f"Local release: {summary.local_release}")
    print(f"GraphML: {summary.graphml}")
    print(f"Neo4j import files: {summary.neo4j}")
    return 0


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("project", help="Local project name under local_builder/projects by default.")
    parser.add_argument(
        "--workspace",
        help="Optional alternate projects workspace. Defaults to local_builder/projects.",
    )
    parser.add_argument(
        "--repo-root",
        help="Optional G-TRACE repository root. Defaults to the parent of local_builder.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gtrace-local",
        description="Offline local builder for G-TRACE-compatible private knowledge graphs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Create a local private project workspace.")
    add_common_args(init_parser)
    init_parser.add_argument("--example", help="Copy an example input set, e.g. demo.")
    init_parser.set_defaults(func=cmd_init)

    validate_parser = subparsers.add_parser("validate", help="Validate local input TSV files.")
    add_common_args(validate_parser)
    validate_parser.set_defaults(func=cmd_validate)

    normalize_parser = subparsers.add_parser("normalize", help="Normalize local inputs against G-TRACE prior nodes.")
    add_common_args(normalize_parser)
    normalize_parser.set_defaults(func=cmd_normalize)

    candidates_parser = subparsers.add_parser("candidates", help="Prepare normalized candidates for scoring.")
    add_common_args(candidates_parser)
    candidates_parser.set_defaults(func=cmd_candidates)

    score_parser = subparsers.add_parser("score", help="Score candidates with the local KGFM scorer.")
    add_common_args(score_parser)
    score_parser.add_argument("--backend", choices=["auto", "explainable", "neural"], default="auto")
    score_parser.add_argument(
        "--checkpoint",
        help="Neural checkpoint path. Defaults to local_builder/models/gtrace_domain_kgfm_v0_3_inductive.pt.",
    )
    score_parser.add_argument("--device", default="cpu", help="PyTorch device for neural backend.")
    score_parser.set_defaults(func=cmd_score)

    export_parser = subparsers.add_parser("export", help="Export review queue, local release, GraphML, and Neo4j TSVs.")
    add_common_args(export_parser)
    export_parser.set_defaults(func=cmd_export)

    data_parser = subparsers.add_parser("build-training-data", help="Export G-TRACE triples, negatives, and holdout splits.")
    data_parser.add_argument("--repo-root", help="Optional G-TRACE repository root. Defaults to the parent of local_builder.")
    data_parser.add_argument("--output", default="local_builder/training_data")
    data_parser.add_argument("--seed", type=int, default=13)
    data_parser.add_argument("--negatives-per-positive", type=int, default=1)
    data_parser.add_argument(
        "--confidence-matched-per-positive",
        type=int,
        default=1,
        help="Typed corruptions that preserve the positive confidence score, forcing neural context beyond confidence.",
    )
    data_parser.add_argument("--max-candidates", type=int, default=0, help="0 means export all unlabeled candidates.")
    data_parser.set_defaults(func=cmd_build_training_data)

    train_parser = subparsers.add_parser("train-neural", help="Train the PyTorch KGPFN-light checkpoint.")
    train_parser.add_argument("--data-dir", default="local_builder/training_data")
    train_parser.add_argument("--checkpoint", default="local_builder/models/gtrace_domain_kgfm_v0_3_inductive.pt")
    train_parser.add_argument("--metrics", default="local_builder/models/gtrace_domain_kgfm_v0_3_inductive_metrics.json")
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--batch-size", type=int, default=128)
    train_parser.add_argument("--hidden-dim", type=int, default=64)
    train_parser.add_argument("--heads", type=int, default=4)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=13)
    train_parser.add_argument("--device", default="cpu")
    train_parser.add_argument(
        "--train-file",
        default="train.tsv",
        help="Training split under --data-dir. Use relation_holdout_train.tsv for strict relation transfer.",
    )
    train_parser.add_argument("--valid-file", default="valid.tsv", help="Validation split under --data-dir.")
    train_parser.add_argument("--pos-context", type=int, default=20)
    train_parser.add_argument("--neg-context", type=int, default=60)
    train_parser.add_argument("--local-limit", type=int, default=24)
    train_parser.add_argument("--cache-dir", help="Optional context tensor cache directory from build-context-cache.")
    train_parser.add_argument("--loss", choices=["bce", "pairwise", "hybrid"], default="bce")
    train_parser.add_argument("--ranking-margin", type=float, default=1.0)
    train_parser.add_argument("--init-checkpoint", help="Optional checkpoint to warm-start from before training.")
    train_parser.add_argument(
        "--relation-dropout",
        type=float,
        default=0.0,
        help="Drop relation ID embeddings during training so relation text/support context carries transfer signal.",
    )
    train_parser.set_defaults(func=cmd_train_neural)

    cache_parser = subparsers.add_parser("build-context-cache", help="Precompute neural context tensor shards.")
    cache_parser.add_argument("--data-dir", default="local_builder/training_data")
    cache_parser.add_argument("--output", default="local_builder/training_data/context_cache_v0_3")
    cache_parser.add_argument(
        "--splits",
        help="Comma-separated split TSV files. Defaults to train, valid, test, entity-holdout, relation-holdout.",
    )
    cache_parser.add_argument("--train-file", default="train.tsv")
    cache_parser.add_argument("--valid-file", default="valid.tsv")
    cache_parser.add_argument("--shard-size", type=int, default=512)
    cache_parser.add_argument("--hidden-dim", type=int, default=64)
    cache_parser.add_argument("--pos-context", type=int, default=20)
    cache_parser.add_argument("--neg-context", type=int, default=60)
    cache_parser.add_argument("--local-limit", type=int, default=24)
    cache_parser.add_argument("--overwrite", action="store_true")
    cache_parser.set_defaults(func=cmd_build_context_cache)

    pretrain_parser = subparsers.add_parser("build-pretraining-data", help="Normalize local public biomedical KG TSVs.")
    pretrain_parser.add_argument("--sources-dir", default="local_builder/pretraining_data/sources")
    pretrain_parser.add_argument("--output-dir", default="local_builder/pretraining_data/normalized")
    pretrain_parser.add_argument("--training-file", default="local_builder/training_data/pretrain_train.tsv")
    pretrain_parser.add_argument("--seed", type=int, default=13)
    pretrain_parser.add_argument("--negatives-per-positive", type=int, default=1)
    pretrain_parser.add_argument(
        "--include-gtrace-train",
        help="Optional existing train TSV to append, e.g. local_builder/training_data/train.tsv.",
    )
    pretrain_parser.set_defaults(func=cmd_build_pretraining_data)

    vocab_parser = subparsers.add_parser("extend-vocab-from-triples", help="Extend training vocab files from a triple TSV.")
    vocab_parser.add_argument("--data-dir", default="local_builder/training_data")
    vocab_parser.add_argument("--triple-file", default="local_builder/training_data/pretrain_train.tsv")
    vocab_parser.set_defaults(func=cmd_extend_vocab_from_triples)

    map_parser = subparsers.add_parser("map-public-kg", help="Map a cleaned public KG TSV into pretraining source TSV.")
    map_parser.add_argument("--input", required=True)
    map_parser.add_argument("--output", required=True)
    map_parser.add_argument("--schema", required=True, choices=["ppi", "pathway_gene", "tf_target", "disease_gene", "cell_marker"])
    map_parser.add_argument("--config", default="local_builder/config/public_kg_sources.json")
    map_parser.add_argument("--source-database", help="Override source_database in mapped rows.")
    map_parser.add_argument("--id-prefix", help="Override generated edge_id prefix.")
    map_parser.set_defaults(func=cmd_map_public_kg)

    id_map_parser = subparsers.add_parser(
        "map-public-gene-ids",
        help="Map cleaned public KG gene identifiers to G-TRACE Gene IDs before public KG mapping.",
    )
    id_map_parser.add_argument("--schema", required=True, choices=["trrust_tf_target", "reactome_pathway_gene"])
    id_map_parser.add_argument("--input", required=True)
    id_map_parser.add_argument("--output", required=True)
    id_map_parser.add_argument("--dictionary", default="data/dictionaries/gene_dictionary.tsv")
    id_map_parser.add_argument("--keep-unmapped", action="store_true")
    id_map_parser.set_defaults(func=cmd_map_public_gene_ids)

    transfer_parser = subparsers.add_parser("summarize-transfer-eval", help="Summarize eval JSONs and external benchmark TSVs.")
    transfer_parser.add_argument("--eval-json", action="append", help="Eval JSON path. Repeat or comma-separate.")
    transfer_parser.add_argument("--prediction-tsv", action="append", help="External prediction TSV path. Repeat or comma-separate.")
    transfer_parser.add_argument("--output", help="Optional JSON output path.")
    transfer_parser.add_argument("--bootstrap-iterations", type=int, default=1000)
    transfer_parser.add_argument("--bootstrap-seed", type=int, default=13)
    transfer_parser.set_defaults(func=cmd_summarize_transfer_eval)

    eval_parser = subparsers.add_parser("evaluate-neural", help="Evaluate a trained KGPFN-light checkpoint.")
    eval_parser.add_argument("--data-dir", default="local_builder/training_data")
    eval_parser.add_argument("--checkpoint", default="local_builder/models/gtrace_domain_kgfm_v0_3_inductive.pt")
    eval_parser.add_argument("--metrics", default="local_builder/models/gtrace_domain_kgfm_v0_3_inductive_eval.json")
    eval_parser.add_argument("--batch-size", type=int, default=128)
    eval_parser.add_argument("--device", default="cpu")
    eval_parser.set_defaults(func=cmd_evaluate_neural)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
