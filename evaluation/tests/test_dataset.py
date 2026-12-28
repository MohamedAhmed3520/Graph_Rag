import json

import pytest

from evaluation.dataset import load_dataset


def test_load_json_and_legacy_reference(tmp_path):
    path = tmp_path / "samples.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "Who?",
                    "expected_answer": "A person",
                    "expected_entities": ["Person A"],
                }
            ]
        ),
        encoding="utf-8",
    )

    sample = load_dataset(path)[0]

    assert sample["reference_answer"] == "A person"
    assert sample["contexts"] == []
    assert sample["expected_entities"] == ["Person A"]
    assert sample["metadata"] == {}


def test_load_jsonl_and_reject_invalid_rows(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text(
        '{"question":"First"}\n\n{"question":"Second"}\n', encoding="utf-8"
    )
    assert [row["question"] for row in load_dataset(path)] == ["First", "Second"]

    path.write_text('{"answer":"missing question"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.question must be a string"):
        load_dataset(path)


def test_load_dataset_reports_invalid_jsonl_line(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text('{"question":"First"}\nnot json\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"samples.jsonl:2"):
        load_dataset(path)
