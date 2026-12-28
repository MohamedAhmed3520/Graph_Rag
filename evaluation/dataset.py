from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_LIST_FIELDS = (
    "contexts",
    "reference_contexts",
    "expected_entities",
    "expected_relationships",
    "expected_sources",
)
_OPTIONAL_TEXT_FIELDS = ("answer", "reference_answer", "query_type")


def _as_list(value: Any, *, field: str, location: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        return [value] if value.strip() else []
    raise ValueError(f"{location}.{field} must be a list or string")


def _validate_sample(sample: Any, *, location: str) -> dict[str, Any]:
    if not isinstance(sample, Mapping):
        raise ValueError(f"{location} must be a JSON object")
    normalized = dict(sample)
    question = normalized.get("question")
    if not isinstance(question, str):
        raise ValueError(f"{location}.question must be a string")

    for field in _OPTIONAL_TEXT_FIELDS:
        value = normalized.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{location}.{field} must be a string or null")

    legacy_reference = normalized.get("expected_answer")
    if legacy_reference is not None and not isinstance(legacy_reference, str):
        raise ValueError(f"{location}.expected_answer must be a string or null")
    if not normalized.get("reference_answer"):
        if isinstance(legacy_reference, str):
            normalized["reference_answer"] = legacy_reference
        else:
            normalized["reference_answer"] = ""

    for field in _LIST_FIELDS:
        normalized[field] = _as_list(
            normalized.get(field), field=field, location=location
        )

    metadata = normalized.get("metadata", {})
    if metadata is None:
        metadata = {}
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{location}.metadata must be a JSON object")
    normalized["metadata"] = dict(metadata)
    normalized.setdefault("answer", "")
    normalized.setdefault("query_type", "")
    return normalized


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load and normalize a JSON array or JSONL evaluation dataset."""
    dataset_path = Path(path)
    text = dataset_path.read_text(encoding="utf-8-sig")
    if dataset_path.suffix.casefold() == ".jsonl":
        samples: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {dataset_path}:{line_number}: {exc.msg}"
                ) from exc
        return [
            _validate_sample(sample, location=f"{dataset_path}:{index}")
            for index, sample in enumerate(samples, start=1)
        ]

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON dataset {dataset_path}: {exc.msg}") from exc
    if not isinstance(data, list):
        raise ValueError("Evaluation JSON dataset must be a list")
    return [
        _validate_sample(sample, location=f"{dataset_path}[{index}]")
        for index, sample in enumerate(data)
    ]
