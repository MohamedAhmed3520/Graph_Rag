from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from evaluation.adapters import (
    graph_output_to_graph_contexts,
    to_ragas_dataset,
    to_ragas_record,
)
from evaluation.graph_metrics import evaluate_graph_metrics
from evaluation.utils import as_text, metric_result, run_sync

logger = logging.getLogger(__name__)

RAGAS_METRICS = (
    "context_precision",
    "context_recall",
    "context_entity_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "noise_sensitivity",
)


def _build_ragas_metrics() -> dict[str, Any]:
    from openai import AsyncOpenAI
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextEntityRecall,
        ContextPrecision,
        ContextPrecisionWithoutReference,
        ContextRecall,
        ContextRelevance,
        Faithfulness,
        NoiseSensitivity,
    )

    from config.settings import get_settings

    settings = get_settings()
    if not settings.openrouter_api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is required for RAGAs LLM evaluation"
        )

    client = AsyncOpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
    llm = llm_factory(settings.openrouter_model, client=client, provider="openai")
    embeddings = embedding_factory(
        "openai", model=settings.embedding_model, client=client
    )
    return {
        "context_precision": ContextPrecision(llm=llm),
        "context_precision_without_reference": ContextPrecisionWithoutReference(
            llm=llm
        ),
        "graph_context_relevancy": ContextRelevance(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "context_entity_recall": ContextEntityRecall(llm=llm),
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "answer_correctness": AnswerCorrectness(
            llm=llm, embeddings=embeddings
        ),
        "noise_sensitivity": NoiseSensitivity(llm=llm),
    }


class RagasEvaluator:
    def __init__(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        max_concurrency: int = 2,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._metrics = dict(metrics) if metrics is not None else None
        self.max_concurrency = max_concurrency

    async def evaluate_async(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        metric_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        metrics = self._metrics or _build_ragas_metrics()
        if self._metrics is None:
            ragas_dataset = to_ragas_dataset(list(samples))
            ragas_records = [sample.to_dict() for sample in ragas_dataset.samples]
        else:
            ragas_records = [to_ragas_record(sample) for sample in samples]
        selected = tuple(
            metric_names
            or (
                (name for name in RAGAS_METRICS if name in metrics)
                if self._metrics is not None
                else RAGAS_METRICS
            )
        )
        unknown = set(selected) - set(metrics)
        if unknown:
            raise ValueError(
                f"Unsupported or unavailable RAGAs metrics: {sorted(unknown)}"
            )

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def evaluate_sample(
            index: int, sample: Mapping[str, Any]
        ) -> dict[str, Any]:
            ragas_sample = ragas_records[index]
            question = as_text(ragas_sample.get("user_input"))
            answer = as_text(ragas_sample.get("response"))
            contexts = ragas_sample.get("retrieved_contexts") or []
            reference = as_text(ragas_sample.get("reference"))
            metric_args: dict[str, dict[str, Any]] = {
                "context_precision": {
                    "user_input": question,
                    "reference": reference,
                    "retrieved_contexts": contexts,
                },
                "context_precision_without_reference": {
                    "user_input": question,
                    "response": answer,
                    "retrieved_contexts": contexts,
                },
                "context_recall": {
                    "user_input": question,
                    "reference": reference,
                    "retrieved_contexts": contexts,
                },
                "context_entity_recall": {
                    "reference": reference,
                    "retrieved_contexts": contexts,
                },
                "faithfulness": {
                    "user_input": question,
                    "response": answer,
                    "retrieved_contexts": contexts,
                },
                "answer_relevancy": {"user_input": question, "response": answer},
                "answer_correctness": {
                    "user_input": question,
                    "response": answer,
                    "reference": as_text(sample.get("reference_answer")),
                },
                "noise_sensitivity": {
                    "user_input": question,
                    "response": answer,
                    "reference": reference,
                    "retrieved_contexts": contexts,
                },
            }
            needs_reference = {
                "context_precision",
                "context_recall",
                "context_entity_recall",
                "noise_sensitivity",
            }
            needs_context = {
                "context_precision",
                "context_recall",
                "context_entity_recall",
                "faithfulness",
                "noise_sensitivity",
            }
            metric_results: dict[str, Any] = {}
            for name in selected:
                if not question:
                    metric_results[name] = metric_result(
                        "skipped", reason="question is empty"
                    )
                    continue
                if (
                    name in needs_reference
                    and name != "context_precision"
                    and not reference
                ):
                    metric_results[name] = metric_result(
                        "skipped",
                        reason="reference_answer or reference_contexts required",
                    )
                    continue
                if name == "answer_correctness" and not as_text(
                    sample.get("reference_answer")
                ):
                    metric_results[name] = metric_result(
                        "skipped", reason="reference_answer required"
                    )
                    continue
                if name in needs_context and not contexts:
                    metric_results[name] = metric_result(
                        "skipped", reason="retrieved contexts are empty"
                    )
                    continue
                if name in {
                    "faithfulness",
                    "answer_relevancy",
                    "answer_correctness",
                    "noise_sensitivity",
                    "context_precision_without_reference",
                } and not answer:
                    metric_results[name] = metric_result(
                        "skipped", reason="generated answer is empty"
                    )
                    continue
                metric_name = name
                metric_arguments = metric_args[name]
                if name == "context_precision" and not reference:
                    if not answer:
                        metric_results[name] = metric_result(
                            "skipped",
                            reason="answer required when no reference is provided",
                        )
                        continue
                    reference_free_metric = metrics.get(
                        "context_precision_without_reference"
                    )
                    if reference_free_metric is None:
                        metric_results[name] = metric_result(
                            "skipped",
                            reason="reference-free context precision is unavailable",
                        )
                        continue
                    metric_name = "context_precision_without_reference"
                    metric_arguments = metric_args[metric_name]

                try:
                    async with semaphore:
                        score = await metrics[metric_name].ascore(**metric_arguments)
                    value = getattr(score, "value", score)
                    reason = getattr(score, "reason", None)
                    metric_results[name] = metric_result(
                        "scored",
                        score=float(value),
                        reason=reason,
                    )
                    if name == "context_precision" and metric_name != name:
                        metric_results[name]["reference_mode"] = "generated_answer"
                except Exception as exc:
                    logger.exception(
                        "RAGAs metric %s failed for sample %s", name, index
                    )
                    metric_results[name] = metric_result(
                        "error", error=f"{type(exc).__name__}: {exc}"
                    )

            graph_results = evaluate_graph_metrics(sample)
            graph_contexts = graph_output_to_graph_contexts(sample)
            if (
                question
                and graph_contexts
                and "graph_context_relevancy" in metrics
            ):
                try:
                    async with semaphore:
                        graph_score = await metrics["graph_context_relevancy"].ascore(
                            user_input=question,
                            retrieved_contexts=graph_contexts,
                        )
                    graph_results["graph_context_relevancy"] = metric_result(
                        "scored",
                        score=float(getattr(graph_score, "value", graph_score)),
                        reason=getattr(graph_score, "reason", None),
                    )
                    graph_results["graph_context_relevancy"][
                        "source"
                    ] = "ragas.context_relevance"
                except Exception as exc:
                    logger.exception(
                        "RAGAs graph context relevancy failed for sample %s", index
                    )
                    graph_results["graph_context_relevancy"] = metric_result(
                        "error", error=f"{type(exc).__name__}: {exc}"
                    )
            elif graph_contexts:
                graph_results["graph_context_relevancy"] = metric_result(
                    "skipped", reason="RAGAs context-relevance metric unavailable"
                )
            faithfulness = metric_results.get("faithfulness")
            if faithfulness and faithfulness.get("status") == "scored":
                graph_results["answer_groundedness"] = {
                    **faithfulness,
                    "source": "ragas.faithfulness",
                }
            return {
                "sample_index": sample.get("_evaluation_index", index),
                "question": question,
                "metrics": metric_results,
                "graph_metrics": graph_results,
                "errors": [
                    f"{name}: {result['error']}"
                    for name, result in (
                        list(metric_results.items()) + list(graph_results.items())
                    )
                    if result.get("status") == "error"
                ],
            }

        return await asyncio.gather(
            *(evaluate_sample(index, sample) for index, sample in enumerate(samples))
        )

    def evaluate(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        metric_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        return run_sync(
            self.evaluate_async(samples, metric_names=metric_names)
        )
