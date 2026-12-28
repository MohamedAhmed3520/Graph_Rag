from dataclasses import dataclass, field


DEFAULT_DEEPEVAL_THRESHOLDS = {
    "faithfulness": 0.5,
    "answer_relevancy": 0.5,
    "contextual_relevancy": 0.5,
    "contextual_precision": 0.5,
    "contextual_recall": 0.5,
    "hallucination": 0.5,
    "graph_context_relevancy": 0.5,
    "multi_hop_reasoning": 0.5,
}


@dataclass(frozen=True)
class EvaluationConfig:
    backend: str = "both"
    max_concurrency: int = 2
    deepeval_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_DEEPEVAL_THRESHOLDS)
    )
