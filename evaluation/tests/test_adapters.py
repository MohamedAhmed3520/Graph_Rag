from evaluation.adapters import (
    graph_output_to_contexts,
    graph_output_to_graph_contexts,
    merge_sample_output,
    to_ragas_record,
)


def test_graph_context_conversion_preserves_relationships_and_evidence():
    output = {
        "vector_results": [
            {"text": "Ada wrote notes.", "chunk_id": "chunk-1", "filename": "a.pdf"}
        ],
        "graph_results": [
            {
                "entity": "Ada",
                "related_entity": "Analytical Engine",
                "relationships": ["DESIGNED"],
                "text": "The engine was designed in 1837.",
                "chunk_id": "chunk-2",
            }
        ],
    }

    contexts = graph_output_to_contexts(output)
    graph_contexts = graph_output_to_graph_contexts(output)

    assert len(contexts) == 2
    assert "Ada -[DESIGNED]- Analytical Engine" in contexts[1]
    assert "designed in 1837" in contexts[1]
    assert len(graph_contexts) == 1


def test_adapter_falls_back_to_combined_context_and_uses_final_answer():
    sample = {"question": "What happened?", "reference_answer": "Ground truth"}
    merged = merge_sample_output(
        sample,
        {
            "final_answer": "Answer",
            "combined_context": "Evidence one.\n\nEvidence two.",
            "sources": [{"filename": "source.pdf"}],
        },
    )

    assert merged["answer"] == "Answer"
    assert merged["contexts"] == ["Evidence one.", "Evidence two."]
    assert merged["reference_answer"] == "Ground truth"


def test_ragas_record_uses_collection_schema_and_keeps_graph_context():
    record = to_ragas_record(
        {
            "question": "Question?",
            "answer": "Answer",
            "reference_contexts": ["Reference evidence"],
            "graph_results": [
                {
                    "entity": "A",
                    "related_entity": "B",
                    "relationships": ["KNOWS"],
                }
            ],
        }
    )

    assert record["user_input"] == "Question?"
    assert record["response"] == "Answer"
    assert "A -[KNOWS]- B" in record["retrieved_contexts"][0]
    assert record["reference"] == "Reference evidence"
    assert record["reference_contexts"] == ["Reference evidence"]
