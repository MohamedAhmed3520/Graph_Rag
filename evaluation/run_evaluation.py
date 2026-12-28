from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.config import EvaluationConfig
from evaluation.dataset import load_dataset
from evaluation.graph_metrics import evaluate_graph_metrics
from evaluation.reporting import build_report, save_reports
from evaluation.utils import as_text

logger = logging.getLogger(__name__)


async def _run_graph_rag(
    samples: list[dict[str, Any]], max_concurrency: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ready = [
        (index, sample)
        for index, sample in enumerate(samples)
        if as_text(sample.get("question"))
    ]
    failed = [
        {
            "sample_index": index,
            "question": sample.get("question", ""),
            "error": "question is empty",
        }
        for index, sample in enumerate(samples)
        if not as_text(sample.get("question"))
    ]
    if not ready:
        return [], failed

    from neo4j.connection import get_neo4j_client
    from workflows.graph_rag_workflow import build_workflow

    from evaluation.adapters import merge_sample_output

    workflow = build_workflow(get_neo4j_client())
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run_one(
        index: int, sample: dict[str, Any]
    ) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None]:
        question = as_text(sample.get("question"))
        if not question:
            return (
                index,
                None,
                {
                    "sample_index": index,
                    "question": sample.get("question", ""),
                    "error": "question is empty",
                },
            )
        try:
            async with semaphore:
                output = await workflow.ainvoke({"user_question": question})
            merged = merge_sample_output(sample, output)
            merged["_evaluation_index"] = index
            return index, merged, None
        except Exception as exc:
            logger.exception("Graph RAG execution failed for sample %s", index)
            return (
                index,
                None,
                {
                    "sample_index": index,
                    "question": question,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

    outcomes = await asyncio.gather(
        *(run_one(index, sample) for index, sample in ready)
    )
    successful = [sample for _, sample, _ in outcomes if sample is not None]
    failed.extend(failure for _, _, failure in outcomes if failure is not None)
    return successful, failed


def _merge_graph_results(
    samples: list[dict[str, Any]],
    ragas_results: list[dict[str, Any]],
    deepeval_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ragas_by_index = {
        row["sample_index"]: row
        for row in ragas_results
        if isinstance(row.get("sample_index"), int)
    }
    deepeval_by_index = {
        row["sample_index"]: row
        for row in deepeval_results
        if isinstance(row.get("sample_index"), int)
    }
    merged: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        sample_index = int(sample.get("_evaluation_index", index))
        metrics = evaluate_graph_metrics(sample)
        ragas_graph = ragas_by_index.get(sample_index, {}).get("graph_metrics", {})
        deepeval_graph = deepeval_by_index.get(sample_index, {}).get(
            "graph_metrics", {}
        )
        graph_context_scores = {
            backend: graph.get("graph_context_relevancy")
            for backend, graph in (
                ("ragas", ragas_graph),
                ("deepeval", deepeval_graph),
            )
            if graph.get("graph_context_relevancy", {}).get("status")
            in {"scored", "error"}
        }
        if graph_context_scores:
            metrics["graph_context_relevancy"] = graph_context_scores

        deepeval_multi_hop = deepeval_graph.get("multi_hop_reasoning")
        if deepeval_multi_hop and deepeval_multi_hop.get("status") != "pending":
            metrics["multi_hop_reasoning"] = deepeval_multi_hop
        elif metrics["multi_hop_reasoning"].get("status") == "pending":
            metrics["multi_hop_reasoning"] = {
                "status": "skipped",
                "reason": "multi-hop judge was not enabled",
            }
        groundedness: dict[str, Any] = {}
        for backend, graph in (
            ("ragas", ragas_graph),
            ("deepeval", deepeval_graph),
        ):
            result = graph.get("answer_groundedness")
            if result and result.get("status") == "scored":
                groundedness[backend] = result
        if groundedness:
            metrics["answer_groundedness"] = groundedness
        merged.append({"sample_index": sample_index, "metrics": metrics})
    return merged


async def run_evaluation_async(
    dataset_path: str | Path = "data/evaluation/dataset.json",
    *,
    backend: str = "both",
    output_dir: str | Path = "data/evaluation/results",
    max_concurrency: int = 2,
) -> dict[str, Any]:
    if backend not in {"ragas", "deepeval", "both"}:
        raise ValueError("backend must be 'ragas', 'deepeval', or 'both'")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    config = EvaluationConfig(backend=backend, max_concurrency=max_concurrency)
    started = time.perf_counter()
    samples, failed_samples = await _run_graph_rag(
        load_dataset(dataset_path), max_concurrency
    )

    ragas_results: list[dict[str, Any]] = []
    deepeval_results: list[dict[str, Any]] = []
    if backend in {"ragas", "both"} and samples:
        from evaluation.ragas_evaluator import RagasEvaluator

        ragas_results = await RagasEvaluator(
            max_concurrency=max_concurrency
        ).evaluate_async(samples)
    if backend in {"deepeval", "both"} and samples:
        from evaluation.deepeval_evaluator import DeepEvalEvaluator

        deepeval_results = await DeepEvalEvaluator(
            thresholds=config.deepeval_thresholds,
            max_concurrency=max_concurrency,
        ).evaluate_async(samples)

    graph_results = _merge_graph_results(
        samples, ragas_results, deepeval_results
    )
    report = build_report(
        samples,
        ragas_results=ragas_results,
        deepeval_results=deepeval_results,
        graph_results=graph_results,
        failed_samples=failed_samples,
        execution_time_seconds=time.perf_counter() - started,
        evaluation_config={
            "backend": config.backend,
            "dataset_path": str(dataset_path),
            "max_concurrency": config.max_concurrency,
            "deepeval_thresholds": config.deepeval_thresholds,
            "model": {
                "chat": _setting_value("openrouter_model"),
                "embeddings": _setting_value("embedding_model"),
            },
            "versions": {
                "ragas": _package_version("ragas"),
                "deepeval": _package_version("deepeval"),
            },
        },
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path(output_dir)
    json_path = directory / f"evaluation_{timestamp}.json"
    csv_path = directory / f"evaluation_{timestamp}.csv"
    report["report_paths"] = {"json": str(json_path), "csv": str(csv_path)}
    save_reports(report, json_path, csv_path)
    return report


def _package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _setting_value(name: str) -> str | None:
    from config.settings import get_settings

    return getattr(get_settings(), name, None)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Graph RAG workflow with RAGAs and/or DeepEval."
    )
    parser.add_argument(
        "--backend", choices=("ragas", "deepeval", "both"), default="both"
    )
    parser.add_argument(
        "--dataset", default="data/evaluation/dataset.json"
    )
    parser.add_argument(
        "--output-dir", default="data/evaluation/results"
    )
    parser.add_argument("--max-concurrency", type=int, default=2)
    args = parser.parse_args()

    report = asyncio.run(
        run_evaluation_async(
            args.dataset,
            backend=args.backend,
            output_dir=args.output_dir,
            max_concurrency=args.max_concurrency,
        )
    )
    print(report["report_paths"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
