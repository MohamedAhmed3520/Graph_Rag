from evaluation.metrics import source_hit, token_recall


def evaluate_case(case: dict, output: dict) -> dict[str, float | str | None]:
    answer = output.get("final_answer") or output.get("answer", "")
    reference = case.get("reference_answer") or case.get("expected_answer", "")
    sources = output.get("sources", [])
    return {
        "question": case.get("question", ""),
        "answer_recall": token_recall(reference, answer),
        "source_hit": source_hit(case.get("expected_sources", []), sources),
    }


def summarize(results: list[dict]) -> dict[str, float]:
    if not results:
        return {}
    summary = {}
    for key in ("answer_recall", "source_hit"):
        scores = [
            float(row[key])
            for row in results
            if isinstance(row.get(key), (int, float))
        ]
        if scores:
            summary[key] = sum(scores) / len(scores)
    return summary
