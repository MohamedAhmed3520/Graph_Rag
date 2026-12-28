from evaluation.graph_metrics import (
    evaluate_graph_metrics,
    has_multi_hop_ground_truth,
)


def test_graph_retrieval_quality_and_evidence_coverage_use_supplied_references():
    sample = {
        "expected_entities": ["Ada", "Engine"],
        "expected_relationships": [
            {"subject": "Ada", "predicate": "DESIGNED", "object": "Engine"}
        ],
        "reference_contexts": ["Engine notes."],
        "contexts": ["Engine notes."],
        "graph_results": [
            {
                "entity": "Ada",
                "related_entity": "Engine",
                "relationships": ["DESIGNED"],
                "text": "Engine notes.",
            }
        ],
    }

    results = evaluate_graph_metrics(sample)

    assert results["entity_retrieval_quality"]["recall"] == 1.0
    assert results["relationship_retrieval_quality"]["precision"] == 1.0
    assert results["relationship_retrieval_quality"]["recall"] == 1.0
    assert results["evidence_coverage"]["score"] == 1.0


def test_graph_metrics_skip_absent_ground_truth():
    results = evaluate_graph_metrics({"question": "Who?"})

    assert results["entity_retrieval_quality"]["status"] == "skipped"
    assert results["relationship_retrieval_quality"]["status"] == "skipped"
    assert results["evidence_coverage"]["status"] == "skipped"
    assert not has_multi_hop_ground_truth({"query_type": "multi_hop"})


def test_multi_hop_requires_verified_relationships_and_reference():
    sample = {
        "query_type": "multi_hop",
        "reference_answer": "Verified answer",
        "expected_relationships": ["WORKS_WITH"],
    }

    assert has_multi_hop_ground_truth(sample)
    sample["graph_results"] = [
        {
            "path_entities": ["A", "B", "C"],
            "relationships": ["FUNDS", "SUPPORTS"],
        }
    ]
    assert evaluate_graph_metrics(sample)["multi_hop_reasoning"]["status"] == "pending"


def test_multi_hop_is_not_scored_without_intermediate_path_nodes():
    sample = {
        "query_type": "multi_hop",
        "reference_answer": "Verified answer",
        "expected_relationships": ["FUNDS", "SUPPORTS"],
        "graph_results": [
            {
                "entity": "A",
                "related_entity": "C",
                "relationships": ["FUNDS", "SUPPORTS"],
            }
        ],
    }

    result = evaluate_graph_metrics(sample)["multi_hop_reasoning"]

    assert result["status"] == "skipped"
    assert "intermediate path nodes" in result["reason"]
