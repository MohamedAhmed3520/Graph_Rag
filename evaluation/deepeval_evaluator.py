from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from deepeval.models import DeepEvalBaseLLM

from evaluation.adapters import graph_output_to_contexts, graph_output_to_graph_contexts
from evaluation.config import DEFAULT_DEEPEVAL_THRESHOLDS
from evaluation.graph_metrics import (
    evaluate_graph_metrics,
    has_multi_hop_evidence,
    has_multi_hop_ground_truth,
)
from evaluation.utils import as_list, as_text, metric_result, normalize_text, run_sync

logger = logging.getLogger(__name__)

DEEPEVAL_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "contextual_relevancy",
    "contextual_precision",
    "contextual_recall",
    "hallucination",
)


class LangChainDeepEvalLLM(DeepEvalBaseLLM):
    def __init__(self, chat_model: Any, model_name: str) -> None:
        self._chat_model = chat_model
        super().__init__(model=model_name)

    def load_model(self) -> Any:
        return self._chat_model

    def generate(self, prompt: str) -> str:
        response = self.model.invoke(prompt)
        return _response_text(response)

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return _response_text(response)

    def get_model_name(self) -> str:
        return self.name


def _configured_model() -> Any:
    from config.settings import get_settings
    from llm import get_llm

    return LangChainDeepEvalLLM(
        get_llm(),
        get_settings().openrouter_model,
    )


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = [
            block["text"]
            for block in content
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        return "\n".join(text_parts)
    return str(content)


def _build_metric_factories() -> dict[str, Callable[..., Any]]:
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
        GEval,
        HallucinationMetric,
    )
    from deepeval.test_case import SingleTurnParams

    def multi_hop_factory(
        *,
        model: Any,
        threshold: float,
        async_mode: bool,
        **_: Any,
    ) -> Any:
        return GEval(
            name="Multi-hop Graph Reasoning",
            criteria=(
                "Evaluate whether the answer correctly synthesizes the verified "
                "expected graph relationships to answer the question. Require "
                "each reasoning hop to be supported by the retrieved graph "
                "evidence, and penalize unsupported intermediate entities, "
                "relationships, or conclusions."
            ),
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
                SingleTurnParams.RETRIEVAL_CONTEXT,
            ],
            model=model,
            threshold=threshold,
            async_mode=async_mode,
        )

    return {
        "faithfulness": FaithfulnessMetric,
        "answer_relevancy": AnswerRelevancyMetric,
        "contextual_relevancy": ContextualRelevancyMetric,
        "contextual_precision": ContextualPrecisionMetric,
        "contextual_recall": ContextualRecallMetric,
        "hallucination": HallucinationMetric,
        "graph_context_relevancy": ContextualRelevancyMetric,
        "multi_hop_reasoning": multi_hop_factory,
    }


def _test_case(
    sample: Mapping[str, Any],
    *,
    contexts: list[str] | None = None,
    expected_output: str | None = None,
) -> Any:
    from deepeval.test_case import LLMTestCase

    retrieval_context = (
        contexts if contexts is not None else graph_output_to_contexts(sample)
    )
    reference = expected_output
    if reference is None:
        reference = as_text(sample.get("reference_answer"))
    if not reference:
        reference = "\n\n".join(
            text
            for value in as_list(sample.get("reference_contexts"))
            if (text := as_text(value))
        )
    return LLMTestCase(
        input=as_text(sample.get("question")),
        actual_output=as_text(sample.get("answer")),
        expected_output=reference or None,
        context=retrieval_context or None,
        retrieval_context=retrieval_context or None,
        metadata=dict(sample.get("metadata", {}))
        if isinstance(sample.get("metadata"), Mapping)
        else None,
    )


class DeepEvalEvaluator:
    def __init__(
        self,
        *,
        metric_factories: Mapping[str, Callable[..., Any]] | None = None,
        model: Any | None = None,
        thresholds: Mapping[str, float] | None = None,
        max_concurrency: int = 2,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._metric_factories = (
            dict(metric_factories) if metric_factories is not None else None
        )
        self._model = model
        self.thresholds = dict(DEFAULT_DEEPEVAL_THRESHOLDS)
        if thresholds:
            self.thresholds.update(thresholds)
        self.max_concurrency = max_concurrency

    async def evaluate_async(
        self,
        samples: Sequence[Mapping[str, Any]],
        *,
        metric_names: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        factories = self._metric_factories or _build_metric_factories()
        selected = tuple(
            metric_names
            or (
                factories.keys()
                if self._metric_factories is not None
                else DEEPEVAL_METRICS
            )
        )
        unknown = set(selected) - set(factories)
        if unknown:
            raise ValueError(
                f"Unsupported or unavailable DeepEval metrics: {sorted(unknown)}"
            )
        model = self._model if self._model is not None else _configured_model()
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def measure(
            name: str, sample: Mapping[str, Any], test_case: Any
        ) -> dict[str, Any]:
            factory = factories.get(name)
            if factory is None:
                return metric_result(
                    "skipped", reason=f"{name} metric is unavailable"
                )
            threshold = self.thresholds.get(name, 0.5)
            try:
                metric = factory(
                    model=model,
                    threshold=threshold,
                    include_reason=True,
                    async_mode=True,
                )
                async with semaphore:
                    score = await metric.a_measure(test_case)
                reason = getattr(metric, "reason", None)
                successful = getattr(metric, "is_successful", None)
                passed = successful() if callable(successful) else None
                return metric_result(
                    "scored",
                    score=float(score),
                    reason=reason,
                    threshold=threshold,
                    passed=passed,
                )
            except Exception as exc:
                logger.exception(
                    "DeepEval metric %s failed for question %r",
                    name,
                    sample.get("question"),
                )
                return metric_result(
                    "error",
                    error=f"{type(exc).__name__}: {exc}",
                    threshold=threshold,
                )

        async def evaluate_sample(
            index: int, sample: Mapping[str, Any]
        ) -> dict[str, Any]:
            question = as_text(sample.get("question"))
            answer = as_text(sample.get("answer"))
            contexts = graph_output_to_contexts(sample)
            reference = as_text(sample.get("reference_answer"))
            if not reference:
                reference = "\n\n".join(
                    text
                    for value in as_list(sample.get("reference_contexts"))
                    if (text := as_text(value))
                )
            metric_results: dict[str, Any] = {}
            for name in selected:
                if not question:
                    metric_results[name] = metric_result(
                        "skipped", reason="question is empty"
                    )
                elif (
                    name in {"faithfulness", "answer_relevancy", "hallucination"}
                    and not answer
                ):
                    metric_results[name] = metric_result(
                        "skipped", reason="generated answer is empty"
                    )
                elif name in {
                    "faithfulness",
                    "contextual_relevancy",
                    "contextual_precision",
                    "contextual_recall",
                    "hallucination",
                } and not contexts:
                    metric_results[name] = metric_result(
                        "skipped", reason="retrieved contexts are empty"
                    )
                elif (
                    name in {"contextual_precision", "contextual_recall"}
                    and not reference
                ):
                    metric_results[name] = metric_result(
                        "skipped",
                        reason="reference_answer or reference_contexts required",
                    )

            runnable = [
                name for name in selected if name not in metric_results
            ]
            test_case = _test_case(sample)
            measured = await asyncio.gather(
                *(measure(name, sample, test_case) for name in runnable)
            )
            metric_results.update(zip(runnable, measured))

            graph_metrics = evaluate_graph_metrics(sample)
            graph_contexts = graph_output_to_graph_contexts(sample)
            if graph_contexts:
                if (
                    [normalize_text(value) for value in graph_contexts]
                    == [
                        normalize_text(value)
                        for value in graph_output_to_contexts(sample)
                    ]
                    and "contextual_relevancy" in metric_results
                ):
                    graph_metrics["graph_context_relevancy"] = {
                        **metric_results["contextual_relevancy"],
                        "source": "deepeval.contextual_relevancy",
                    }
                elif "graph_context_relevancy" in factories:
                    graph_case = _test_case(sample, contexts=graph_contexts)
                    graph_metrics["graph_context_relevancy"] = await measure(
                        "graph_context_relevancy", sample, graph_case
                    )
                else:
                    graph_metrics["graph_context_relevancy"] = metric_result(
                        "skipped", reason="graph-context relevance judge unavailable"
                    )

            faithfulness = metric_results.get("faithfulness")
            if faithfulness is not None:
                graph_metrics["answer_groundedness"] = {
                    **faithfulness,
                    "source": "deepeval.faithfulness",
                }

            if has_multi_hop_ground_truth(sample):
                if not has_multi_hop_evidence(sample):
                    graph_metrics["multi_hop_reasoning"] = metric_result(
                        "skipped",
                        reason=(
                            "retrieval output does not include intermediate "
                            "path nodes"
                        ),
                    )
                elif not graph_contexts:
                    graph_metrics["multi_hop_reasoning"] = metric_result(
                        "skipped", reason="no graph retrieval contexts"
                    )
                elif "multi_hop_reasoning" not in factories:
                    graph_metrics["multi_hop_reasoning"] = metric_result(
                        "skipped", reason="multi-hop reasoning judge unavailable"
                    )
                else:
                    relationships = [
                        as_text(value)
                        if isinstance(value, str)
                        else str(dict(value))
                        for value in as_list(sample.get("expected_relationships"))
                    ]
                    expected_output = (
                        f"Reference answer: {reference}\n"
                        "Expected graph relationships: "
                        + "; ".join(relationships)
                    )
                    graph_case = _test_case(
                        sample,
                        contexts=graph_contexts,
                        expected_output=expected_output,
                    )
                    graph_metrics["multi_hop_reasoning"] = await measure(
                        "multi_hop_reasoning", sample, graph_case
                    )

            return {
                "sample_index": sample.get("_evaluation_index", index),
                "question": question,
                "metrics": metric_results,
                "graph_metrics": graph_metrics,
                "errors": [
                    f"{name}: {result['error']}"
                    for name, result in (
                        list(metric_results.items()) + list(graph_metrics.items())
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
