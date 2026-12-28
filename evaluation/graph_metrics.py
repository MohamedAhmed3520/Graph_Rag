from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from evaluation.adapters import graph_output_to_contexts, graph_output_to_graph_contexts
from evaluation.utils import as_list, as_text, metric_result, normalize_text


def _expected_entities(sample: Mapping[str, Any]) -> set[str]:
    return {
        normalize_text(as_text(value))
        for value in as_list(sample.get("expected_entities"))
        if as_text(value)
    }


def _actual_entities(sample: Mapping[str, Any]) -> set[str]:
    names = {
        normalize_text(as_text(value))
        for value in as_list(sample.get("retrieved_entities"))
        if as_text(value)
    }
    for row in as_list(sample.get("graph_results")):
        if not isinstance(row, Mapping):
            continue
        for key in ("entity", "related_entity"):
            name = as_text(row.get(key))
            if name:
                names.add(normalize_text(name))
    return names


def _relationship_key(value: Any) -> tuple[str, ...] | None:
    if isinstance(value, str):
        predicate = normalize_text(value)
        return ("predicate", predicate) if predicate else None
    if not isinstance(value, Mapping):
        return None

    predicate_value = next(
        (
            value[key]
            for key in ("predicate", "relationship", "relation", "type")
            if value.get(key)
        ),
        None,
    )
    predicate = normalize_text(as_text(predicate_value))
    if not predicate:
        return None
    source = as_text(
        value.get("subject") or value.get("source") or value.get("entity")
    )
    target = as_text(
        value.get("object") or value.get("target") or value.get("related_entity")
    )
    if source and target:
        endpoints = sorted((normalize_text(source), normalize_text(target)))
        return ("edge", predicate, *endpoints)
    return ("predicate", predicate)


def _actual_relationships(
    sample: Mapping[str, Any], expected: set[tuple[str, ...]]
) -> set[tuple[str, ...]]:
    expected_kinds = {value[0] for value in expected}
    relationships: set[tuple[str, ...]] = set()
    for row in as_list(sample.get("graph_results")):
        if not isinstance(row, Mapping):
            continue
        labels = [
            as_text(label)
            for label in as_list(row.get("relationships"))
            if as_text(label)
        ]
        for label in labels:
            if "predicate" in expected_kinds:
                relationships.add(("predicate", normalize_text(label)))
        if len(labels) == 1:
            edge = _relationship_key(
                {
                    "predicate": labels[0],
                    "subject": row.get("entity"),
                    "object": row.get("related_entity"),
                }
            )
            if edge and "edge" in expected_kinds:
                relationships.add(edge)
    return relationships


def _retrieval_quality(
    expected: set[Any], actual: set[Any], missing_reason: str
) -> dict[str, Any]:
    if not expected:
        return metric_result("skipped", reason=missing_reason)
    true_positives = len(expected & actual)
    precision = true_positives / len(actual) if actual else 0.0
    recall = true_positives / len(expected)
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "status": "scored",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "matched": true_positives,
        "expected": len(expected),
        "retrieved": len(actual),
    }


def has_multi_hop_ground_truth(sample: Mapping[str, Any]) -> bool:
    query_type = normalize_text(as_text(sample.get("query_type"))).replace("-", "_")
    is_multi_hop = query_type in {"multi_hop", "multihop", "multi hop"}
    has_reference = bool(as_text(sample.get("reference_answer")))
    has_expected_relationships = any(
        _relationship_key(value)
        for value in as_list(sample.get("expected_relationships"))
    )
    return is_multi_hop and has_reference and has_expected_relationships


def has_multi_hop_evidence(sample: Mapping[str, Any]) -> bool:
    for row in as_list(sample.get("graph_results")):
        if not isinstance(row, Mapping):
            continue
        nodes = [
            as_text(value)
            for value in as_list(row.get("path_entities") or row.get("path_nodes"))
        ]
        relationships = [
            as_text(value) for value in as_list(row.get("relationships"))
        ]
        if not all(nodes) or not all(relationships):
            continue
        if len(nodes) >= 3 and len(relationships) >= 2:
            return True
    return False


def evaluate_graph_metrics(sample: Mapping[str, Any]) -> dict[str, Any]:
    expected_entities = _expected_entities(sample)
    expected_relationships = {
        key
        for value in as_list(sample.get("expected_relationships"))
        if (key := _relationship_key(value)) is not None
    }

    graph_results = dict(sample)
    graph_contexts = graph_output_to_graph_contexts(sample)
    if graph_contexts and not graph_results.get("graph_contexts"):
        graph_results["graph_contexts"] = graph_contexts

    expected_contexts = {
        normalize_text(as_text(value))
        for value in as_list(sample.get("reference_contexts"))
        if as_text(value)
    }
    retrieved_contexts = graph_output_to_contexts(graph_results)
    if expected_contexts:
        retrieved = [normalize_text(context) for context in retrieved_contexts]
        covered = sum(
            any(expected in context for context in retrieved)
            for expected in expected_contexts
        )
        evidence_coverage = metric_result(
            "scored", score=covered / len(expected_contexts)
        )
    else:
        evidence_coverage = metric_result(
            "skipped", reason="reference_contexts were not provided"
        )

    return {
        "entity_retrieval_quality": _retrieval_quality(
            expected_entities,
            _actual_entities(sample),
            "expected_entities were not provided",
        ),
        "relationship_retrieval_quality": _retrieval_quality(
            expected_relationships,
            _actual_relationships(sample, expected_relationships),
            "expected_relationships were not provided",
        ),
        "evidence_coverage": evidence_coverage,
        "multi_hop_reasoning": (
            metric_result(
                "pending",
                reason=(
                    "eligible for judge evaluation with verified "
                    "multi-hop references"
                ),
            )
            if has_multi_hop_ground_truth(sample) and has_multi_hop_evidence(sample)
            else metric_result(
                "skipped",
                reason=(
                    "requires query_type='multi_hop', reference_answer, "
                    "expected_relationships, and explicit intermediate path nodes"
                ),
            )
        ),
        "graph_context_relevancy": metric_result(
            "pending",
            reason="requires an LLM judge and non-empty graph contexts",
        )
        if graph_output_to_graph_contexts(sample)
        else metric_result("skipped", reason="no graph retrieval contexts"),
        "answer_groundedness": metric_result(
            "pending",
            reason="derived from the available faithfulness judge score",
        )
        if as_text(sample.get("answer"))
        else metric_result("skipped", reason="no generated answer"),
    }
