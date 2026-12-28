from evaluation.metrics import token_recall


def evaluate_generation(cases: list[dict], answers: list[str]) -> list[dict]:
    if len(cases) != len(answers):
        raise ValueError("cases and answers must have the same length")
    return [
        {
            "question": case.get("question", ""),
            "answer_recall": token_recall(
                case.get("reference_answer") or case.get("expected_answer", ""),
                answer,
            ),
        }
        for case, answer in zip(cases, answers)
    ]
