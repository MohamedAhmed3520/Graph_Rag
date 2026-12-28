import asyncio

from evaluation.deepeval_evaluator import DeepEvalEvaluator, LangChainDeepEvalLLM


class StubMetric:
    def __init__(self, **kwargs):
        self.threshold = kwargs["threshold"]
        self.reason = "judged"

    async def a_measure(self, test_case):
        assert test_case.input
        return 0.75

    def is_successful(self):
        return True


class FailingMetric(StubMetric):
    async def a_measure(self, test_case):
        raise RuntimeError("judge unavailable")


class StubChatModel:
    def invoke(self, prompt):
        return type("Response", (), {"content": "sync reply"})()

    async def ainvoke(self, prompt):
        return type("Response", (), {
            "content": [{"type": "text", "text": "async reply"}]
        })()


def test_deepeval_model_adapter_reuses_chat_model_sync_and_async():
    adapter = LangChainDeepEvalLLM(StubChatModel(), "configured-model")

    assert adapter.generate("prompt") == "sync reply"
    assert asyncio.run(adapter.a_generate("prompt")) == "async reply"
    assert adapter.get_model_name() == "configured-model"


def test_deepeval_uses_test_case_contexts_and_thresholds():
    evaluator = DeepEvalEvaluator(
        metric_factories={
            "faithfulness": StubMetric,
            "contextual_precision": StubMetric,
        },
        model=object(),
        thresholds={"faithfulness": 0.8},
    )
    sample = {
        "question": "Question?",
        "answer": "Answer",
        "reference_answer": "Reference",
        "contexts": ["Retrieved evidence"],
    }

    result = asyncio.run(evaluator.evaluate_async([sample]))[0]

    assert result["metrics"]["faithfulness"]["score"] == 0.75
    assert result["metrics"]["faithfulness"]["threshold"] == 0.8
    assert result["metrics"]["faithfulness"]["passed"] is True
    assert result["metrics"]["contextual_precision"]["status"] == "scored"


def test_deepeval_skips_unsupported_metrics_and_records_api_errors():
    evaluator = DeepEvalEvaluator(
        metric_factories={
            "faithfulness": FailingMetric,
            "contextual_precision": StubMetric,
        },
        model=object(),
    )

    result = asyncio.run(
        evaluator.evaluate_async(
            [{"question": "Question?", "answer": "Answer", "contexts": []}]
        )
    )[0]

    assert result["metrics"]["faithfulness"]["status"] == "skipped"
    assert result["metrics"]["contextual_precision"]["status"] == "skipped"

    with_context = asyncio.run(
        evaluator.evaluate_async(
            [
                {
                    "question": "Question?",
                    "answer": "Answer",
                    "contexts": ["Evidence"],
                }
            ],
            metric_names=["faithfulness"],
        )
    )[0]
    assert with_context["metrics"]["faithfulness"]["status"] == "error"
    assert "judge unavailable" in with_context["metrics"]["faithfulness"]["error"]


def test_deepeval_graph_judges_use_graph_context_and_verified_multi_hop_data():
    evaluator = DeepEvalEvaluator(
        metric_factories={
            "graph_context_relevancy": StubMetric,
            "multi_hop_reasoning": StubMetric,
        },
        model=object(),
    )
    sample = {
        "question": "How is A connected to C?",
        "answer": "A links to C through B.",
        "reference_answer": "A funds B, and B supports C.",
        "query_type": "multi_hop",
        "expected_relationships": [
            {"subject": "A", "predicate": "FUNDS", "object": "B"},
            {"subject": "B", "predicate": "SUPPORTS", "object": "C"},
        ],
        "graph_results": [
            {
                "entity": "A",
                "related_entity": "C",
                "relationships": ["FUNDS", "SUPPORTS"],
                "path_entities": ["A", "B", "C"],
            }
        ],
    }

    result = asyncio.run(evaluator.evaluate_async([sample]))[0]

    assert result["graph_metrics"]["graph_context_relevancy"]["score"] == 0.75
    assert result["graph_metrics"]["multi_hop_reasoning"]["score"] == 0.75
