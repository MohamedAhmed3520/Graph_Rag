from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_COMPARABLE_METRICS = {
    "faithfulness": ("faithfulness", "faithfulness"),
    "answer_relevancy": ("answer_relevancy", "answer_relevancy"),
    "context_precision": ("context_precision", "contextual_precision"),
    "context_recall": ("context_recall", "contextual_recall"),
}


def _result_map(results: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {
        int(row["sample_index"]): row
        for row in results
        if isinstance(row.get("sample_index"), int)
    }


def _add_average(
    totals: dict[str, list[float]], name: str, result: Any
) -> None:
    if isinstance(result, dict):
        if result.get("status") == "scored" and isinstance(
            result.get("score"), (int, float)
        ):
            totals[name].append(float(result["score"]))
        elif result.get("status") == "scored":
            for key in ("precision", "recall", "f1"):
                value = result.get(key)
                if isinstance(value, (int, float)):
                    totals[f"{name}.{key}"].append(float(value))
        for key, value in result.items():
            if isinstance(value, (dict,)):
                _add_average(totals, f"{name}.{key}", value)


def _averages(results: list[dict[str, Any]], field: str) -> dict[str, float]:
    totals: dict[str, list[float]] = defaultdict(list)
    for row in results:
        metrics = row.get(field, {})
        if not isinstance(metrics, dict):
            continue
        for name, result in metrics.items():
            _add_average(totals, name, result)
    return {
        name: sum(scores) / len(scores)
        for name, scores in sorted(totals.items())
        if scores
    }


def _comparison(
    ragas_results: list[dict[str, Any]],
    deepeval_results: list[dict[str, Any]],
    graph_results: list[dict[str, Any]],
) -> dict[str, Any]:
    ragas_by_index = _result_map(ragas_results)
    deepeval_by_index = _result_map(deepeval_results)
    comparisons: dict[str, Any] = {}
    for comparable, (ragas_name, deepeval_name) in _COMPARABLE_METRICS.items():
        pairs = []
        for index in sorted(ragas_by_index.keys() & deepeval_by_index.keys()):
            ragas_metric = ragas_by_index[index].get("metrics", {}).get(ragas_name, {})
            deepeval_metric = deepeval_by_index[index].get("metrics", {}).get(
                deepeval_name, {}
            )
            if (
                ragas_metric.get("status") == "scored"
                and ragas_metric.get("reference_mode") != "generated_answer"
                and deepeval_metric.get("status") == "scored"
                and isinstance(ragas_metric.get("score"), (int, float))
                and isinstance(deepeval_metric.get("score"), (int, float))
            ):
                pairs.append(
                    {
                        "sample_index": index,
                        "ragas_score": float(ragas_metric["score"]),
                        "deepeval_score": float(deepeval_metric["score"]),
                        "absolute_difference": abs(
                            float(ragas_metric["score"])
                            - float(deepeval_metric["score"])
                        ),
                    }
                )
        if pairs:
            comparisons[comparable] = {
                "matched_samples": len(pairs),
                "mean_absolute_difference": sum(
                    pair["absolute_difference"] for pair in pairs
                )
                / len(pairs),
                "per_sample": pairs,
                "note": (
                    "Independent judges; scores are comparable constructs, "
                    "not interchangeable."
                ),
            }

    graph_by_index = _result_map(graph_results)
    graph_pairs = []
    for index, row in sorted(graph_by_index.items()):
        metric = row.get("metrics", {}).get("graph_context_relevancy", {})
        ragas_metric = metric.get("ragas", {})
        deepeval_metric = metric.get("deepeval", {})
        if (
            ragas_metric.get("status") == "scored"
            and deepeval_metric.get("status") == "scored"
        ):
            ragas_score = float(ragas_metric["score"])
            deepeval_score = float(deepeval_metric["score"])
            graph_pairs.append(
                {
                    "sample_index": index,
                    "ragas_score": ragas_score,
                    "deepeval_score": deepeval_score,
                    "absolute_difference": abs(ragas_score - deepeval_score),
                }
            )
    if graph_pairs:
        comparisons["graph_context_relevancy"] = {
            "matched_samples": len(graph_pairs),
            "mean_absolute_difference": sum(
                pair["absolute_difference"] for pair in graph_pairs
            )
            / len(graph_pairs),
            "per_sample": graph_pairs,
            "note": "Independent context-relevance judges on graph-only evidence.",
        }
    return comparisons


def build_report(
    samples: list[dict[str, Any]],
    *,
    ragas_results: list[dict[str, Any]] | None = None,
    deepeval_results: list[dict[str, Any]] | None = None,
    graph_results: list[dict[str, Any]] | None = None,
    failed_samples: list[dict[str, Any]] | None = None,
    execution_time_seconds: float = 0.0,
    evaluation_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ragas_results = ragas_results or []
    deepeval_results = deepeval_results or []
    graph_results = graph_results or []
    ragas_by_index = _result_map(ragas_results)
    deepeval_by_index = _result_map(deepeval_results)
    graph_by_index = _result_map(graph_results)
    rows: list[dict[str, Any]] = []

    for index, sample in enumerate(samples):
        sample_index = int(sample.get("_evaluation_index", index))
        ragas = ragas_by_index.get(sample_index, {})
        deepeval = deepeval_by_index.get(sample_index, {})
        graph = graph_by_index.get(sample_index, {})
        errors = list(sample.get("retrieval_errors", []))
        for backend in (ragas, deepeval):
            errors.extend(backend.get("errors", []))
        rows.append(
            {
                "sample_index": sample_index,
                "question": sample.get("question", ""),
                "answer": sample.get("answer", ""),
                "reference_answer": sample.get("reference_answer", ""),
                "query_type": sample.get("query_type", ""),
                "metadata": sample.get("metadata", {}),
                "status": "partial_failure" if errors else "completed",
                "errors": errors,
                "ragas": ragas.get("metrics", {}),
                "deepeval": deepeval.get("metrics", {}),
                "graph_metrics": graph.get("metrics", graph),
            }
        )

    failures = list(failed_samples or [])
    failures.extend(row for row in rows if row["errors"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "execution_time_seconds": float(execution_time_seconds),
        "evaluation_config": evaluation_config or {},
        "summary": {
            "sample_count": len(samples) + len(failed_samples or []),
            "completed_sample_count": sum(
                row["status"] == "completed" for row in rows
            ),
            "failed_sample_count": len(failures),
            "averages": {
                "ragas": _averages(ragas_results, "metrics"),
                "deepeval": _averages(deepeval_results, "metrics"),
                "graph": _averages(graph_results, "metrics"),
            },
            "ragas_deepeval_comparison": _comparison(
                ragas_results, deepeval_results, graph_results
            ),
        },
        "samples": rows,
        "failed_samples": failures,
    }


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(item, name))
    elif isinstance(value, list):
        flattened[prefix] = json.dumps(value, ensure_ascii=False)
    else:
        flattened[prefix] = value
    return flattened


def save_reports(
    report: dict[str, Any],
    json_path: str | Path,
    csv_path: str | Path,
) -> tuple[Path, Path]:
    json_target = Path(json_path)
    csv_target = Path(csv_path)
    json_target.parent.mkdir(parents=True, exist_ok=True)
    csv_target.parent.mkdir(parents=True, exist_ok=True)
    json_target.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report_details = {
        "execution_time_seconds": report.get("execution_time_seconds"),
        "evaluation_config": report.get("evaluation_config", {}),
    }
    rows = [
        _flatten({"record_type": "sample", **report_details, **sample})
        for sample in report.get("samples", [])
        if isinstance(sample, dict)
    ]
    rows.extend(
        _flatten(
            {
                "record_type": "failed_sample",
                **report_details,
                "status": "failed",
                **sample,
            }
        )
        for sample in report.get("failed_samples", [])
        if isinstance(sample, dict)
    )
    rows.append(
        _flatten(
            {
                "record_type": "summary",
                **report_details,
                "summary": report.get("summary", {}),
            }
        )
    )
    headers = sorted({key for row in rows for key in row})
    with csv_target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        if headers:
            writer.writeheader()
            writer.writerows(rows)
    return json_target, csv_target
