import asyncio
from types import SimpleNamespace

from evaluation.ragas_evaluator import RagasEvaluator


class StubMetric:
    def __init__(self, *, value=0.8, error=None):
        self.value = value
        self.error = error
        self.calls = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise RuntimeError(self.error)
        return SimpleNamespace(value=self.value, reason="stub reason")


def test_ragas_maps_context_and_marks_missing_reference_and_empty_context():
    faithfulness = StubMetric(value=0.9)
    relevancy = StubMetric(value=0.7)
    evaluator = RagasEvaluator(
        metrics={
            "faithfulness": faithfulness,
            "answer_relevancy": relevancy,
            "context_precision": StubMetric(),
        }
    )

    results = asyncio.run(
        evaluator.evaluate_async(
            [{"question": "Q?", "answer": "A", "contexts": []}]
        )
    )

    metrics = results[0]["metrics"]
    assert metrics["faithfulness"]["status"] == "skipped"
    assert metrics["context_precision"]["status"] == "skipped"
    assert metrics["answer_relevancy"]["score"] == 0.7
    assert relevancy.calls[0]["user_input"] == "Q?"


def test_ragas_evaluates_batch_and_reports_metric_api_failures():
    precision = StubMetric(error="provider unavailable")
    evaluator = RagasEvaluator(metrics={"context_precision": precision})
    samples = [
        {
            "question": "Q1",
            "answer": "A1",
            "reference_answer": "R1",
            "contexts": ["C1"],
        },
        {
            "question": "Q2",
            "answer": "A2",
            "reference_answer": "R2",
            "contexts": ["C2"],
        },
    ]

    results = asyncio.run(evaluator.evaluate_async(samples))

    assert len(results) == 2
    assert all(
        row["metrics"]["context_precision"]["status"] == "error"
        for row in results
    )
    assert "provider unavailable" in results[0]["metrics"]["context_precision"]["error"]


def test_ragas_context_precision_uses_reference_free_collection_when_needed():
    reference_free = StubMetric(value=0.6)
    evaluator = RagasEvaluator(
        metrics={
            "context_precision": StubMetric(),
            "context_precision_without_reference": reference_free,
        }
    )

    result = asyncio.run(
        evaluator.evaluate_async(
            [{"question": "Q", "answer": "A", "contexts": ["Evidence"]}]
        )
    )[0]["metrics"]["context_precision"]

    assert result["score"] == 0.6
    assert result["reference_mode"] == "generated_answer"
    assert reference_free.calls[0]["response"] == "A"


def test_ragas_graph_context_relevancy_uses_graph_evidence_only():
    graph_relevance = StubMetric(value=0.85)
    evaluator = RagasEvaluator(
        metrics={
            "answer_relevancy": StubMetric(),
            "graph_context_relevancy": graph_relevance,
        }
    )

    result = asyncio.run(
        evaluator.evaluate_async(
            [
                {
                    "question": "What is related?",
                    "answer": "Answer",
                    "vector_results": [{"text": "Vector-only information."}],
                    "graph_results": [
                        {
                            "entity": "A",
                            "related_entity": "B",
                            "relationships": ["RELATED_TO"],
                        }
                    ],
                }
            ]
        )
    )[0]

    graph_metric = result["graph_metrics"]["graph_context_relevancy"]
    assert graph_metric["score"] == 0.85
    assert "A -[RELATED_TO]- B" in graph_relevance.calls[0][
        "retrieved_contexts"
    ][0]
