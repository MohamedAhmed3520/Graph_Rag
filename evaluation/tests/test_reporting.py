import csv
import json

from evaluation.reporting import build_report, save_reports


def test_report_averages_metrics_compares_only_common_concepts_and_writes_json_csv(
    tmp_path,
):
    sample = {"question": "Q", "answer": "A"}
    ragas = [
        {
            "sample_index": 0,
            "metrics": {
                "faithfulness": {"status": "scored", "score": 0.8},
                "noise_sensitivity": {"status": "scored", "score": 0.2},
            },
        }
    ]
    deepeval = [
        {
            "sample_index": 0,
            "metrics": {
                "faithfulness": {"status": "scored", "score": 0.6},
                "hallucination": {"status": "scored", "score": 0.4},
            },
        }
    ]
    report = build_report(
        [sample],
        ragas_results=ragas,
        deepeval_results=deepeval,
        failed_samples=[
            {
                "sample_index": 1,
                "question": "Broken question",
                "error": "workflow unavailable",
            }
        ],
        graph_results=[
            {
                "sample_index": 0,
                "metrics": {
                    "entity_retrieval_quality": {
                        "status": "scored",
                        "precision": 1.0,
                        "recall": 0.5,
                        "f1": 2 / 3,
                    },
                    "graph_context_relevancy": {
                        "ragas": {"status": "scored", "score": 0.8},
                        "deepeval": {"status": "scored", "score": 0.7},
                    },
                },
            }
        ],
    )

    assert report["summary"]["averages"]["ragas"]["faithfulness"] == 0.8
    assert report["summary"]["averages"]["graph"][
        "entity_retrieval_quality.recall"
    ] == 0.5
    assert "faithfulness" in report["summary"]["ragas_deepeval_comparison"]
    assert (
        "graph_context_relevancy"
        in report["summary"]["ragas_deepeval_comparison"]
    )
    assert "hallucination" not in report["summary"]["ragas_deepeval_comparison"]

    json_path, csv_path = save_reports(
        report, tmp_path / "report.json", tmp_path / "report.csv"
    )
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["samples"][0]["question"] == "Q"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["ragas.faithfulness.score"] == "0.8"
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert any(
        row["record_type"] == "failed_sample"
        and row["error"] == "workflow unavailable"
        for row in rows
    )
