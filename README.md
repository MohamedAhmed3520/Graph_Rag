# GraphRAG

A modular GraphRAG application using Streamlit, Neo4j, OpenRouter GPT-4o-mini, embeddings, and LangGraph. The application keeps ingestion, retrieval, orchestration, and evaluation independently testable.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit] --> WF[LangGraph workflow]
    WF --> V[Vector retrieval]
    WF --> G[Entity and graph retrieval]
    V --> C[Combined evidence]
    G --> C
    C --> L[OpenRouter GPT-4o-mini]
    L --> A[Answer and traced sources]
    I[Files] --> P[Ingestion pipeline]
    P --> N[Neo4j Documents Chunks Entities]
```

## Prerequisites

- Python 3.13+
- A local Neo4j 5.x instance running without Docker
- An OpenRouter API key

Neo4j must be reachable at the URI in `.env`, commonly `neo4j://localhost:7687`.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `OPENROUTER_API_KEY` and `NEO4J_PASSWORD` in `.env`. The default model is `openai/gpt-4o-mini-2024-07-18`, and the default OpenRouter base URL is `https://openrouter.ai/api/v1`. Embeddings use the configured OpenAI-compatible embedding model through the same OpenRouter endpoint.

Run the app:

```powershell
streamlit run app.py
```

## How it works

1. Upload PDF, TXT, Markdown, or DOCX files.
2. The pipeline validates the upload, selects a LangChain loader (`PyPDFLoader`, `TextLoader` for TXT/Markdown, or `Docx2txtLoader`), and returns LangChain `Document` objects with merged metadata.
3. `RecursiveCharacterTextSplitter` creates metadata-preserving chunks before embedding, structured extraction, and Neo4j `MERGE` writes.
4. The workflow analyzes each question, performs vector and entity/graph retrieval, combines deduplicated evidence, and generates an answer only when evidence exists.
5. Every source includes document, chunk, and page metadata when available.

The graph model is:

- `Document -[:HAS_CHUNK]-> Chunk`
- `Chunk -[:MENTIONS]-> Entity`
- `Entity -[:RELATED_TO]-> Entity`

The `chunk_embedding` vector index is initialized by the application for 1536-dimensional `text-embedding-3-small` vectors.

## Configuration

See `.env.example` for all settings. Important values are `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, and `GRAPH_DEPTH`. Secrets are never logged and `.env` is ignored by Git.

## Evaluation

The evaluation package runs RAGAs and DeepEval against the existing Graph RAG
workflow without changing its retrieval architecture. Install their dependencies
with `pip install -r requirements.txt`. Evaluation uses the configured
`OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_MODEL`, and
`EMBEDDING_MODEL`; no evaluation key is hardcoded or required in `.env`.

Add manually verified samples to `data/evaluation/dataset.json` (JSON array) or
a `.jsonl` file. Each row requires a `question`; optional fields include
`answer`, `contexts`, `reference_answer`, `reference_contexts`,
`expected_entities`, `expected_relationships`, `query_type`, and `metadata`.
Legacy `expected_answer` is accepted as an alias for `reference_answer`.
Ground-truth fields are never inferred. Metrics requiring absent references or
evidence are marked `skipped`, not assigned a fabricated score.

Example sample:

```json
{
  "question": "How are the two projects connected?",
  "reference_answer": "Project A funded Project B.",
  "reference_contexts": ["Project A funded Project B in 2024."],
  "expected_entities": ["Project A", "Project B"],
  "expected_relationships": [
    {"subject": "Project A", "predicate": "FUNDED", "object": "Project B"}
  ],
  "query_type": "multi_hop",
  "metadata": {"split": "validation"}
}
```

Run either evaluator independently, or both using the same Graph RAG outputs:

```powershell
python -m evaluation.run_evaluation --backend ragas
python -m evaluation.run_evaluation --backend deepeval
python -m evaluation.run_evaluation --backend both
```

Use `--dataset path\to\dataset.jsonl`, `--output-dir path\to\results`, and
`--max-concurrency 2` to select inputs, report location, and API concurrency.
Reports are timestamped JSON and CSV files under
`data/evaluation/results/`; existing datasets and reports are not overwritten.

RAGAs evaluates context precision, context recall, context entity recall,
faithfulness, answer relevancy, answer correctness, and noise sensitivity.
Reference-dependent metrics are skipped without the required reference;
context-dependent metrics are skipped when retrieval returns no evidence.
DeepEval independently evaluates faithfulness, answer relevancy, contextual
relevancy, contextual precision/recall, and hallucination with the existing
OpenRouter-backed chat model as its judge.

Graph metrics score retrieved entity and relationship precision/recall only
when their corresponding expected values are supplied. Evidence coverage
requires `reference_contexts`; multi-hop judge scoring requires
`query_type: "multi_hop"`, a `reference_answer`, `expected_relationships`, and
explicit intermediate path nodes. The current Neo4j retriever returns path
relationship labels and endpoints, but not intermediate nodes, so multi-hop
judge scores are skipped until that data is available.
Graph-context relevancy uses RAGAs ContextRelevance and DeepEval's contextual
relevancy judge on graph evidence alone. Answer groundedness is reported as
each evaluator's faithfulness result, not combined into a separate score.
Reports keep metric families separate and compare only common RAGAs/DeepEval
constructs.

The evaluators and graph metrics can also be imported independently for
precomputed outputs. For example:

```python
import asyncio

from evaluation.deepeval_evaluator import DeepEvalEvaluator

results = asyncio.run(DeepEvalEvaluator().evaluate_async(samples))
```

## Tests

```powershell
pytest -q
```

The unit suite does not require a live Neo4j instance or API call. Live integration checks should be run separately after configuring `.env`.

Run the isolated evaluation tests with
`python -m pytest evaluation\tests -q`; external judge calls are mocked.

## Troubleshooting

- `OPENROUTER_API_KEY is required`: set the key in `.env` and restart Streamlit.
- `NEO4J_PASSWORD is required`: set the local Neo4j password and verify the URI.
- Empty or unsupported uploads are rejected by the loader.
- If one retrieval backend fails, the workflow retains the other backend's evidence and exposes the failure in its trace.
- Without retrieved evidence, the answer is an explicit insufficiency response rather than a generated guess.

No Docker, Kubernetes, cloud deployment, or external tracking service is required.
