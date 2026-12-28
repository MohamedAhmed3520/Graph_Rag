def evaluate_graph(
    expected_entities: set[str], actual_entities: set[str]
) -> dict[str, float]:
    if not expected_entities:
        return {}
    intersection = expected_entities & actual_entities
    precision = len(intersection) / len(actual_entities) if actual_entities else 0.0
    return {
        "entity_precision": precision,
        "entity_recall": len(intersection) / len(expected_entities),
    }
