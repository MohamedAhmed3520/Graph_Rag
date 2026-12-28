from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from evaluation.utils import as_list, as_text, normalize_text


def _source_label(item: Mapping[str, Any]) -> str:
    values = [
        str(item[key])
        for key in ("filename", "source", "document_id", "chunk_id", "page")
        if item.get(key) is not None
    ]
    return f" [{', '.join(values)}]" if values else ""


def _graph_fact(item: Mapping[str, Any]) -> str:
    entity = as_text(item.get("entity"))
    related_entity = as_text(item.get("related_entity"))
    relationships = [as_text(value) for value in as_list(item.get("relationships"))]
    relationships = [value for value in relationships if value]
    path_entities = [
        as_text(value)
        for value in as_list(item.get("path_entities") or item.get("path_nodes"))
        if as_text(value)
    ]
    if (
        len(path_entities) >= 3
        and len(relationships) == len(path_entities) - 1
    ):
        path = path_entities[0]
        for relationship, node in zip(relationships, path_entities[1:]):
            path += f" -[{relationship}]- {node}"
        return f"Graph path: {path}."
    if entity and related_entity and relationships:
        path = " -> ".join(relationships)
        return f"Graph relationship: {entity} -[{path}]- {related_entity}."
    if entity and related_entity:
        return f"Graph relation: {entity} is connected to {related_entity}."
    if entity:
        return f"Graph entity: {entity}."
    return ""


def graph_output_to_graph_contexts(output: Mapping[str, Any]) -> list[str]:
    contexts: list[str] = []
    seen: set[str] = set()
    for row in as_list(output.get("graph_results")):
        if not isinstance(row, Mapping):
            continue
        fact = _graph_fact(row)
        evidence = as_text(row.get("text"))
        sections = [part for part in (fact, evidence) if part]
        if not sections:
            continue
        context = f"{' '.join(sections)}{_source_label(row)}".strip()
        key = normalize_text(context)
        if key and key not in seen:
            seen.add(key)
            contexts.append(context)
    if not contexts:
        for item in as_list(output.get("graph_contexts")):
            context = as_text(item)
            if context:
                key = normalize_text(context)
                if key not in seen:
                    seen.add(key)
                    contexts.append(context)
    return contexts


def graph_output_to_contexts(output: Mapping[str, Any]) -> list[str]:
    """Convert vector and graph retrieval rows into evidence-preserving strings."""
    contexts: list[str] = []
    seen: set[str] = set()

    for row in as_list(output.get("vector_results")):
        if not isinstance(row, Mapping):
            continue
        evidence = as_text(row.get("text"))
        if evidence:
            context = f"{evidence}{_source_label(row)}"
            key = normalize_text(context)
            if key not in seen:
                seen.add(key)
                contexts.append(context)

    for context in graph_output_to_graph_contexts(output):
        key = normalize_text(context)
        if key not in seen:
            seen.add(key)
            contexts.append(context)

    if not contexts:
        for item in as_list(output.get("contexts")):
            context = as_text(item)
            if context:
                key = normalize_text(context)
                if key not in seen:
                    seen.add(key)
                    contexts.append(context)

    if not contexts:
        combined = as_text(output.get("combined_context"))
        if combined:
            contexts = [part.strip() for part in combined.split("\n\n") if part.strip()]
    return contexts


def adapt_graph_output(output: Mapping[str, Any]) -> dict[str, Any]:
    graph_results = [
        dict(row)
        for row in as_list(output.get("graph_results"))
        if isinstance(row, Mapping)
    ]
    return {
        "answer": as_text(output.get("final_answer") or output.get("answer")),
        "contexts": graph_output_to_contexts(output),
        "graph_contexts": graph_output_to_graph_contexts(output),
        "vector_results": [
            dict(row)
            for row in as_list(output.get("vector_results"))
            if isinstance(row, Mapping)
        ],
        "graph_results": graph_results,
        "sources": as_list(output.get("sources")),
        "retrieval_errors": as_list(output.get("errors")),
        "retrieved_entities": as_list(output.get("retrieved_entities")),
    }


def merge_sample_output(
    sample: Mapping[str, Any], output: Mapping[str, Any]
) -> dict[str, Any]:
    merged = dict(sample)
    adapted = adapt_graph_output(output)
    merged["answer"] = adapted["answer"] or as_text(sample.get("answer"))
    if adapted["contexts"]:
        merged["contexts"] = adapted["contexts"]
    merged["graph_contexts"] = adapted["graph_contexts"]
    merged["vector_results"] = adapted["vector_results"]
    merged["graph_results"] = adapted["graph_results"]
    merged["sources"] = adapted["sources"]
    merged["retrieval_errors"] = adapted["retrieval_errors"]
    merged["retrieved_entities"] = adapted["retrieved_entities"]
    return merged


def to_ragas_record(sample: Mapping[str, Any]) -> dict[str, Any]:
    reference = as_text(sample.get("reference_answer"))
    if not reference:
        reference = "\n\n".join(
            text
            for value in as_list(sample.get("reference_contexts"))
            if (text := as_text(value))
        )
    return {
        "user_input": as_text(sample.get("question")),
        "response": as_text(sample.get("answer")),
        "retrieved_contexts": graph_output_to_contexts(sample),
        "reference": reference or None,
        "reference_contexts": [
            text
            for value in as_list(sample.get("reference_contexts"))
            if (text := as_text(value))
        ]
        or None,
    }


def to_ragas_dataset(samples: list[Mapping[str, Any]]) -> Any:
    from ragas import EvaluationDataset

    return EvaluationDataset.from_list(
        [to_ragas_record(sample) for sample in samples]
    )
