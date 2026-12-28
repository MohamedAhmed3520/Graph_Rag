# Graph RAG Evaluation

This package evaluates the existing workflow in `workflows/graph_rag_workflow.py`.
It preserves vector evidence, graph entities, relationship paths, source
metadata, and workflow errors when mapping retrieval results to evaluator
contexts. It does not create a second retrieval or generation architecture.

## Run

From the project root, after installing `requirements.txt` and configuring the
same OpenRouter settings used by the application:

```powershell
python -m evaluation.run_evaluation --backend ragas
python -m evaluation.run_evaluation --backend deepeval
python -m evaluation.run_evaluation --backend both
```

The CLI runs the Graph RAG workflow for each non-empty question and saves
timestamped JSON and CSV reports in `data/evaluation/results/`. Existing
datasets and reports are not overwritten. `--dataset`, `--output-dir`, and
`--max-concurrency` can override the defaults.

Evaluators are also usable against precomputed samples:

```python
import asyncio

from evaluation.ragas_evaluator import RagasEvaluator

results = asyncio.run(RagasEvaluator().evaluate_async(samples))
```

## Dataset fields

Both `.json` arrays and `.jsonl` records are supported. `question` is required.
Optional fields are `answer`, `contexts`, `reference_answer`,
`reference_contexts`, `expected_entities`, `expected_relationships`,
`query_type`, `metadata`, and `expected_sources`. The legacy `expected_answer`
field is normalized to `reference_answer`. The workflow answer and retrieved
contexts replace their corresponding input values when present.

`expected_entities`, `expected_relationships`, and reference contexts must be
manually verified. Entity/relationship retrieval scores are omitted as skipped
when expected graph data is absent. Evidence coverage requires
`reference_contexts`; it uses exact normalized containment and is intentionally
conservative. Multi-hop reasoning requires `query_type: "multi_hop"`, a
reference answer, expected relationships, and explicit intermediate path
nodes. The current Neo4j query does not expose intermediate path nodes, so
multi-hop judge scores are skipped for its current output shape rather than
inferred from relationship labels alone.

## Metrics

RAGAs 0.4 collection metrics: context precision (with a reference, or compared
to the generated answer when one is absent), context recall, context entity
recall, faithfulness, answer relevancy, answer correctness, and noise
sensitivity. RAGAs ContextRelevance evaluates graph-only contexts.
Context recall, entity recall, answer correctness, and noise sensitivity
require reference data. Context precision without reference uses RAGAs'
reference-free variant. Empty evidence produces a `skipped` metric.

DeepEval metrics: faithfulness, answer relevancy, contextual relevancy,
contextual precision, contextual recall, and hallucination. The evaluation
model adapts the project's configured LangChain chat model rather than selecting
an independent provider. Thresholds and judge reasoning are retained per
sample. RAGAs ContextRelevance and DeepEval contextual relevancy evaluate graph
contexts alone; when they are identical to all contexts, DeepEval reuses its
existing contextual-relevancy result.
Multi-hop graph reasoning uses DeepEval GEval only when its expected graph
relationships, reference answer, and retrieved intermediate path nodes are
supplied.

Graph entity and relationship metrics report precision, recall, and F1
separately. Answer groundedness is the evaluator-specific faithfulness result.
RAGAs and DeepEval results stay independent; faithfulness, answer relevancy,
context precision, context recall, and graph-context relevancy are compared
only when both scores exist. No aggregate score combines unlike metrics.

## Tests

```powershell
python -m pytest evaluation\tests -q
```

The unit tests mock judge calls and do not need API credentials or Neo4j.
Running the CLI does require a working Neo4j driver and the configured model
provider.

RAGAs 0.4.4's dependency chain includes `scikit-network`; its source build
failed under Python 3.14 in this environment. The complete RAGAs dependency
install and API initialization were verified under Python 3.13. Use Python
3.13 for RAGAs until compatible Python 3.14 wheels are available.
