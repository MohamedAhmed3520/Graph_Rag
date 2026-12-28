from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any


logger = logging.getLogger(__name__)


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().casefold()


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        for key in ("text", "page_content", "content", "name"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return ""


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (str, Mapping)):
        return [value]
    if isinstance(value, Sequence):
        return list(value)
    return []


def metric_result(
    status: str,
    *,
    score: float | None = None,
    reason: str | None = None,
    error: str | None = None,
    threshold: float | None = None,
    passed: bool | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"status": status}
    if score is not None:
        result["score"] = float(score)
    if reason:
        result["reason"] = reason
    if error:
        result["error"] = error
    if threshold is not None:
        result["threshold"] = threshold
    if passed is not None:
        result["passed"] = passed
    return result


def run_sync(coroutine: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    raise RuntimeError(
        "A synchronous evaluation cannot run inside an active event loop; "
        "use evaluate_async instead."
    )
