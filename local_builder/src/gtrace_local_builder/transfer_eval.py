from __future__ import annotations

import csv
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_METRICS = ("mrr", "hits_at_10", "auc_like_accuracy")
DEFAULT_GROUP_COLUMNS = ("dataset_id", "query_group", "relation_label")
EXTERNAL_BENCHMARK_COLUMNS = (
    "candidate_id",
    "query_group",
    "relation_label",
    "label",
    "confidence_score",
    "neural_score",
    "dataset_id",
    "source_kind",
)


def relative_improvement(
    candidate: float | int | None,
    baseline: float | int | None,
    *,
    higher_is_better: bool = True,
    denominator_floor: float = 1e-12,
) -> dict[str, float | None]:
    """Return absolute and relative improvement for two scalar metrics."""
    candidate_value = _to_float(candidate)
    baseline_value = _to_float(baseline)
    if candidate_value is None or baseline_value is None:
        return {
            "baseline": baseline_value,
            "candidate": candidate_value,
            "absolute_delta": None,
            "relative_delta": None,
            "relative_percent": None,
        }

    absolute_delta = candidate_value - baseline_value
    if not higher_is_better:
        absolute_delta = -absolute_delta
    relative_delta = None
    if abs(baseline_value) >= denominator_floor:
        relative_delta = absolute_delta / abs(baseline_value)
    return {
        "baseline": baseline_value,
        "candidate": candidate_value,
        "absolute_delta": absolute_delta,
        "relative_delta": relative_delta,
        "relative_percent": None if relative_delta is None else 100.0 * relative_delta,
    }


def aggregate_seed_metrics(
    eval_results: Sequence[str | Path | Mapping[str, Any]] | str | Path | Mapping[str, Any],
    *,
    baseline_scorer: str = "confidence_baseline",
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    """Aggregate one or more neural eval JSON payloads across seeds/runs."""
    inputs = _as_list(eval_results)
    records: list[dict[str, Any]] = []
    row_records: list[dict[str, Any]] = []
    sources: list[str] = []

    source_counts: dict[str, int] = defaultdict(int)
    for item in inputs:
        payload, source = _load_eval_payload(item)
        source_counts[source] += 1
        if source_counts[source] > 1:
            source = f"{source}#{source_counts[source]}"
        sources.append(source)
        run_id = _run_id_from_payload(payload, source)
        seed = payload.get("seed", payload.get("random_seed"))
        model_version = payload.get("model_version")
        splits = payload.get("splits", {})
        if not isinstance(splits, Mapping):
            continue
        for split_name, split_payload in splits.items():
            if not isinstance(split_payload, Mapping):
                continue
            for scorer, scorer_payload in split_payload.items():
                if not isinstance(scorer_payload, Mapping):
                    continue
                rows = _to_float(scorer_payload.get("rows"))
                if rows is not None:
                    row_records.append(
                        {
                            "source": source,
                            "run_id": run_id,
                            "seed": seed,
                            "model_version": model_version,
                            "split": split_name,
                            "scorer": scorer,
                            "value": rows,
                        }
                    )
                for metric in metrics:
                    value = _to_float(scorer_payload.get(_normalize_metric_name(metric)))
                    if value is None:
                        continue
                    records.append(
                        {
                            "source": source,
                            "run_id": run_id,
                            "seed": seed,
                            "model_version": model_version,
                            "split": split_name,
                            "scorer": scorer,
                            "metric": _normalize_metric_name(metric),
                            "value": value,
                        }
                    )

    metric_summary: dict[str, dict[str, dict[str, Any]]] = {}
    values_by_key: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for record in records:
        values_by_key[(record["split"], record["scorer"], record["metric"])].append(record["value"])
    for (split, scorer, metric), values in sorted(values_by_key.items()):
        metric_summary.setdefault(split, {}).setdefault(scorer, {})[metric] = _summary_stats(values)

    rows_by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for record in row_records:
        rows_by_key[(record["split"], record["scorer"])].append(record["value"])
    row_summary: dict[str, dict[str, Any]] = {}
    for (split, scorer), values in sorted(rows_by_key.items()):
        row_summary.setdefault(split, {})[scorer] = _summary_stats(values)

    improvements: dict[str, dict[str, dict[str, Any]]] = {}
    by_run: dict[tuple[str, str, str, str], float] = {}
    for record in records:
        by_run[(record["run_id"], record["split"], record["scorer"], record["metric"])] = record["value"]
    scorers_by_split = {
        split: sorted(scorer_payload)
        for split, scorer_payload in metric_summary.items()
        if isinstance(scorer_payload, Mapping)
    }
    for split, scorers in scorers_by_split.items():
        for scorer in scorers:
            if scorer == baseline_scorer:
                continue
            comparison_key = f"{scorer}_vs_{baseline_scorer}"
            for metric in [_normalize_metric_name(metric) for metric in metrics]:
                candidate_values = values_by_key.get((split, scorer, metric), [])
                baseline_values = values_by_key.get((split, baseline_scorer, metric), [])
                if not candidate_values or not baseline_values:
                    continue
                deltas: list[float] = []
                relative_deltas: list[float] = []
                for run_id in {record["run_id"] for record in records}:
                    candidate_value = by_run.get((run_id, split, scorer, metric))
                    baseline_value = by_run.get((run_id, split, baseline_scorer, metric))
                    if candidate_value is None or baseline_value is None:
                        continue
                    deltas.append(candidate_value - baseline_value)
                    if abs(baseline_value) >= 1e-12:
                        relative_deltas.append((candidate_value - baseline_value) / abs(baseline_value))
                improvements.setdefault(split, {}).setdefault(comparison_key, {})[metric] = {
                    "mean_relative_improvement": relative_improvement(
                        statistics.fmean(candidate_values),
                        statistics.fmean(baseline_values),
                    ),
                    "paired_absolute_delta": _summary_stats(deltas),
                    "paired_relative_delta": _summary_stats(relative_deltas),
                }

    return {
        "input_count": len(inputs),
        "sources": sources,
        "run_count": len({record["run_id"] for record in records}),
        "metrics": metric_summary,
        "rows": row_summary,
        "relative_improvement": improvements,
    }


def bootstrap_metric_delta(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "mrr",
    candidate_score: str = "neural_score",
    baseline_score: str = "confidence_score",
    label_column: str = "label",
    group_columns: Sequence[str] = DEFAULT_GROUP_COLUMNS,
    n_boot: int = 1000,
    seed: int = 13,
    ci: float = 0.95,
    return_distribution: bool = False,
) -> dict[str, Any]:
    """Bootstrap candidate-baseline metric delta by query/relation groups."""
    metric_name = _normalize_metric_name(metric)
    groups = list(_group_rows(rows, group_columns).values())
    observed_candidate = _compute_grouped_metric(groups, metric_name, candidate_score, label_column)
    observed_baseline = _compute_grouped_metric(groups, metric_name, baseline_score, label_column)
    observed_delta = _subtract_optional(observed_candidate, observed_baseline)

    if not groups or n_boot <= 0:
        return {
            "metric": metric_name,
            "candidate_score": candidate_score,
            "baseline_score": baseline_score,
            "group_columns": list(group_columns),
            "n_groups": len(groups),
            "n_boot": 0,
            "seed": seed,
            "ci": ci,
            "observed_candidate": observed_candidate,
            "observed_baseline": observed_baseline,
            "observed_delta": observed_delta,
            "ci_lower": None,
            "ci_upper": None,
            "p_delta_gt_0": None,
        }

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(n_boot):
        sampled_groups = [groups[rng.randrange(len(groups))] for _ in range(len(groups))]
        candidate_value = _compute_grouped_metric(sampled_groups, metric_name, candidate_score, label_column)
        baseline_value = _compute_grouped_metric(sampled_groups, metric_name, baseline_score, label_column)
        delta = _subtract_optional(candidate_value, baseline_value)
        if delta is not None and math.isfinite(delta):
            deltas.append(delta)

    alpha = max(0.0, min(1.0, 1.0 - ci))
    sorted_deltas = sorted(deltas)
    result: dict[str, Any] = {
        "metric": metric_name,
        "candidate_score": candidate_score,
        "baseline_score": baseline_score,
        "group_columns": list(group_columns),
        "n_groups": len(groups),
        "n_boot": len(sorted_deltas),
        "seed": seed,
        "ci": ci,
        "observed_candidate": observed_candidate,
        "observed_baseline": observed_baseline,
        "observed_delta": observed_delta,
        "relative_improvement": relative_improvement(observed_candidate, observed_baseline),
        "ci_lower": _quantile(sorted_deltas, alpha / 2.0),
        "ci_upper": _quantile(sorted_deltas, 1.0 - alpha / 2.0),
        "p_delta_gt_0": None if not sorted_deltas else sum(delta > 0 for delta in sorted_deltas) / len(sorted_deltas),
        "p_delta_lt_0": None if not sorted_deltas else sum(delta < 0 for delta in sorted_deltas) / len(sorted_deltas),
    }
    if return_distribution:
        result["distribution"] = sorted_deltas
    return result


def read_prediction_tsv(path: str | Path) -> list[dict[str, str]]:
    """Read an external benchmark prediction TSV."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def evaluate_prediction_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    score_columns: Sequence[str] = ("confidence_score", "neural_score"),
    label_column: str = "label",
    group_columns: Sequence[str] = DEFAULT_GROUP_COLUMNS,
    metrics: Sequence[str] = DEFAULT_METRICS,
    baseline_score: str = "confidence_score",
    candidate_score: str = "neural_score",
) -> dict[str, Any]:
    """Compute ranking metrics for external benchmark prediction rows."""
    groups = _group_rows(rows, group_columns)
    normalized_metrics = [_normalize_metric_name(metric) for metric in metrics]
    score_metrics: dict[str, dict[str, Any]] = {}
    for score_column in score_columns:
        score_metrics[score_column] = _compute_metrics_for_score(
            list(groups.values()),
            score_column,
            label_column,
            normalized_metrics,
        )

    improvements: dict[str, Any] = {}
    if baseline_score in score_metrics and candidate_score in score_metrics:
        comparison_key = f"{candidate_score}_vs_{baseline_score}"
        for metric in normalized_metrics:
            improvements.setdefault(comparison_key, {})[metric] = relative_improvement(
                score_metrics[candidate_score].get(metric),
                score_metrics[baseline_score].get(metric),
            )

    return {
        "rows": len(rows),
        "group_count": len(groups),
        "group_columns": list(group_columns),
        "dataset_ids": sorted({str(row.get("dataset_id", "")) for row in rows if row.get("dataset_id", "")}),
        "source_kinds": sorted({str(row.get("source_kind", "")) for row in rows if row.get("source_kind", "")}),
        "metrics": score_metrics,
        "relative_improvement": improvements,
        "validation": validate_prediction_rows(rows),
    }


def evaluate_prediction_tsv(
    path: str | Path,
    *,
    score_columns: Sequence[str] = ("confidence_score", "neural_score"),
    label_column: str = "label",
    group_columns: Sequence[str] = DEFAULT_GROUP_COLUMNS,
    metrics: Sequence[str] = DEFAULT_METRICS,
    baseline_score: str = "confidence_score",
    candidate_score: str = "neural_score",
) -> dict[str, Any]:
    """Read and evaluate one external benchmark prediction TSV."""
    rows = read_prediction_tsv(path)
    summary = evaluate_prediction_rows(
        rows,
        score_columns=score_columns,
        label_column=label_column,
        group_columns=group_columns,
        metrics=metrics,
        baseline_score=baseline_score,
        candidate_score=candidate_score,
    )
    summary["source"] = str(path)
    return summary


def summarize_transfer_eval(
    *,
    eval_metric_jsons: Sequence[str | Path | Mapping[str, Any]] | str | Path | Mapping[str, Any] | None = None,
    prediction_tsvs: Sequence[str | Path] | str | Path | None = None,
    metrics: Sequence[str] = DEFAULT_METRICS,
    baseline_scorer: str = "confidence_baseline",
    baseline_score: str = "confidence_score",
    candidate_score: str = "neural_score",
    bootstrap_iterations: int = 1000,
    bootstrap_seed: int = 13,
    bootstrap_ci: float = 0.95,
) -> dict[str, Any]:
    """Summarize internal eval JSONs and external benchmark TSV predictions."""
    normalized_metrics = [_normalize_metric_name(metric) for metric in metrics]
    summary: dict[str, Any] = {
        "metrics": normalized_metrics,
        "eval_json": None,
        "external_benchmarks": [],
        "external_aggregate": None,
    }

    if eval_metric_jsons is not None:
        summary["eval_json"] = aggregate_seed_metrics(
            eval_metric_jsons,
            baseline_scorer=baseline_scorer,
            metrics=normalized_metrics,
        )

    benchmark_summaries: list[dict[str, Any]] = []
    for path in _as_list(prediction_tsvs):
        benchmark = evaluate_prediction_tsv(
            path,
            metrics=normalized_metrics,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
        )
        rows = read_prediction_tsv(path)
        benchmark["bootstrap"] = {
            metric: bootstrap_metric_delta(
                rows,
                metric=metric,
                candidate_score=candidate_score,
                baseline_score=baseline_score,
                n_boot=bootstrap_iterations,
                seed=bootstrap_seed,
                ci=bootstrap_ci,
            )
            for metric in normalized_metrics
        }
        benchmark_summaries.append(benchmark)

    summary["external_benchmarks"] = benchmark_summaries
    if benchmark_summaries:
        summary["external_aggregate"] = aggregate_external_benchmark_summaries(
            benchmark_summaries,
            baseline_score=baseline_score,
            candidate_score=candidate_score,
            metrics=normalized_metrics,
        )
    return summary


def aggregate_external_benchmark_summaries(
    benchmark_summaries: Sequence[Mapping[str, Any]],
    *,
    baseline_score: str = "confidence_score",
    candidate_score: str = "neural_score",
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> dict[str, Any]:
    """Aggregate evaluated external TSV summaries across files/seeds/ablations."""
    normalized_metrics = [_normalize_metric_name(metric) for metric in metrics]
    metric_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for summary in benchmark_summaries:
        metric_payload = summary.get("metrics", {})
        if not isinstance(metric_payload, Mapping):
            continue
        for score_column, score_payload in metric_payload.items():
            if not isinstance(score_payload, Mapping):
                continue
            for metric in normalized_metrics:
                value = _to_float(score_payload.get(metric))
                if value is not None:
                    metric_values[(str(score_column), metric)].append(value)

    metrics_summary: dict[str, dict[str, Any]] = {}
    for (score_column, metric), values in sorted(metric_values.items()):
        metrics_summary.setdefault(score_column, {})[metric] = _summary_stats(values)

    improvement_summary: dict[str, Any] = {}
    comparison_key = f"{candidate_score}_vs_{baseline_score}"
    for metric in normalized_metrics:
        candidate_values = metric_values.get((candidate_score, metric), [])
        baseline_values = metric_values.get((baseline_score, metric), [])
        if candidate_values and baseline_values:
            paired_deltas = [
                candidate_value - baseline_value
                for candidate_value, baseline_value in zip(candidate_values, baseline_values)
            ]
            improvement_summary[metric] = {
                "mean_relative_improvement": relative_improvement(
                    statistics.fmean(candidate_values),
                    statistics.fmean(baseline_values),
                ),
                "paired_absolute_delta": _summary_stats(paired_deltas),
            }

    return {
        "benchmark_count": len(benchmark_summaries),
        "metrics": metrics_summary,
        "relative_improvement": {comparison_key: improvement_summary},
    }


def validate_prediction_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate required external benchmark TSV columns and basic values."""
    missing_columns: set[str] = set()
    invalid_label_rows = 0
    invalid_score_rows = 0
    for row in rows:
        for column in EXTERNAL_BENCHMARK_COLUMNS:
            if column not in row:
                missing_columns.add(column)
        if row and _label_value(row.get("label")) is None:
            invalid_label_rows += 1
        for score_column in ("confidence_score", "neural_score"):
            if row and _to_float(row.get(score_column)) is None:
                invalid_score_rows += 1
    return {
        "required_columns": list(EXTERNAL_BENCHMARK_COLUMNS),
        "missing_columns": sorted(missing_columns),
        "invalid_label_rows": invalid_label_rows,
        "invalid_score_rows": invalid_score_rows,
        "is_valid": not missing_columns and invalid_label_rows == 0 and invalid_score_rows == 0,
    }


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (str, Path, Mapping)):
        return [value]
    return list(value)


def _load_eval_payload(item: str | Path | Mapping[str, Any]) -> tuple[Mapping[str, Any], str]:
    if isinstance(item, Mapping):
        return item, str(item.get("source", item.get("model_version", "<mapping>")))
    path = Path(item)
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle), str(path)


def _run_id_from_payload(payload: Mapping[str, Any], source: str) -> str:
    for key in ("run_id", "seed", "random_seed", "model_version"):
        value = payload.get(key)
        if value not in (None, ""):
            return f"{key}:{value}:{Path(source).stem}"
    return Path(source).stem


def _compute_metrics_for_score(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    score_column: str,
    label_column: str,
    metrics: Sequence[str],
) -> dict[str, Any]:
    metric_values = {
        metric: _compute_grouped_metric(groups, metric, score_column, label_column)
        for metric in metrics
    }
    positive_rows = sum(1 for group in groups for row in group if _is_positive(row.get(label_column)))
    total_rows = sum(len(group) for group in groups)
    metric_values.update(
        {
            "rows": total_rows,
            "groups": len(groups),
            "positive_rows": positive_rows,
            "negative_rows": total_rows - positive_rows,
        }
    )
    return metric_values


def _compute_grouped_metric(
    groups: Sequence[Sequence[Mapping[str, Any]]],
    metric: str,
    score_column: str,
    label_column: str,
) -> float | None:
    metric_name = _normalize_metric_name(metric)
    if metric_name == "mrr":
        values = [_reciprocal_rank(group, score_column, label_column) for group in groups]
        return statistics.fmean(values) if values else None
    if metric_name.startswith("hits_at_"):
        cutoff = _safe_int(metric_name.removeprefix("hits_at_"), 10)
        values = [_hit_at_k(group, score_column, label_column, cutoff) for group in groups]
        return statistics.fmean(values) if values else None
    if metric_name == "auc_like_accuracy":
        correct = 0.0
        pairs = 0
        for group in groups:
            group_correct, group_pairs = _pairwise_auc_counts(group, score_column, label_column)
            correct += group_correct
            pairs += group_pairs
        return None if pairs == 0 else correct / pairs
    raise ValueError(f"Unsupported metric: {metric}")


def _group_rows(
    rows: Sequence[Mapping[str, Any]],
    group_columns: Sequence[str],
) -> dict[tuple[str, ...], list[Mapping[str, Any]]]:
    groups: dict[tuple[str, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(column, "")) for column in group_columns)
        groups[key].append(row)
    return dict(groups)


def _ranked_rows(
    group: Sequence[Mapping[str, Any]],
    score_column: str,
) -> list[Mapping[str, Any]]:
    return sorted(
        group,
        key=lambda row: (
            -(_to_float(row.get(score_column), default=0.0) or 0.0),
            str(row.get("candidate_id", "")),
        ),
    )


def _reciprocal_rank(
    group: Sequence[Mapping[str, Any]],
    score_column: str,
    label_column: str,
) -> float:
    for rank, row in enumerate(_ranked_rows(group, score_column), start=1):
        if _is_positive(row.get(label_column)):
            return 1.0 / rank
    return 0.0


def _hit_at_k(
    group: Sequence[Mapping[str, Any]],
    score_column: str,
    label_column: str,
    cutoff: int,
) -> float:
    if cutoff <= 0:
        return 0.0
    for row in _ranked_rows(group, score_column)[:cutoff]:
        if _is_positive(row.get(label_column)):
            return 1.0
    return 0.0


def _pairwise_auc_counts(
    group: Sequence[Mapping[str, Any]],
    score_column: str,
    label_column: str,
) -> tuple[float, int]:
    positive_scores = [
        _to_float(row.get(score_column), default=0.0) or 0.0
        for row in group
        if _is_positive(row.get(label_column))
    ]
    negative_scores = [
        _to_float(row.get(score_column), default=0.0) or 0.0
        for row in group
        if not _is_positive(row.get(label_column))
    ]
    correct = 0.0
    pairs = 0
    for positive_score in positive_scores:
        for negative_score in negative_scores:
            if positive_score > negative_score:
                correct += 1.0
            elif positive_score == negative_score:
                correct += 0.5
            pairs += 1
    return correct, pairs


def _normalize_metric_name(metric: str) -> str:
    metric_name = str(metric).strip().lower().replace("@", "_at_")
    metric_name = metric_name.replace("-", "_")
    return metric_name


def _label_value(value: Any) -> float | None:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "yes", "y", "positive", "pos"}:
            return 1.0
        if normalized in {"false", "no", "n", "negative", "neg"}:
            return 0.0
    return _to_float(value)


def _is_positive(value: Any) -> bool:
    label = _label_value(value)
    return bool(label is not None and label > 0.0)


def _to_float(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _subtract_optional(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _summary_stats(values: Sequence[float]) -> dict[str, float | int | None]:
    clean_values = [value for value in values if value is not None and math.isfinite(value)]
    if not clean_values:
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
        }
    return {
        "n": len(clean_values),
        "mean": statistics.fmean(clean_values),
        "median": statistics.median(clean_values),
        "std": 0.0 if len(clean_values) == 1 else statistics.stdev(clean_values),
        "min": min(clean_values),
        "max": max(clean_values),
    }


def _quantile(sorted_values: Sequence[float], q: float) -> float | None:
    if not sorted_values:
        return None
    q = max(0.0, min(1.0, q))
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[int(position)]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight
