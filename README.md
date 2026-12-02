# Multi-Agent Text-to-SQL System

A multi-agent Text-to-SQL system with retrieval-augmented
generation, independent SQL validation, iterative correction,
and comparative benchmark evaluation.

## 1. Project Objective

The system converts natural language questions into executable
SQLite queries using coordinated specialized agents.

The architecture supports English and Turkish questions
and is designed to operate across different database schemas.

## 2. Architecture

User Question
    |
    v
Orchestrator Agent
    |
    v
Schema Agent / RAG
    |
    v
Planner Agent
    |
    v
SQL Generator Agent
    |
    v
Rule-Based and Semantic Validator
    |
    +-- Accept --> Answer Agent
    |
    +-- Revise SQL --> SQL Generator
    |
    +-- Retrieve More --> Schema Agent
    |
    +-- Replan --> Orchestrator
    |
    +-- Uncertain / Retry Limit --> Failure

The agents communicate through a shared workflow state.

## 3. Technologies

- Python
- LangGraph
- Groq API
- openai/gpt-oss-120b
- SQLite
- SQLGlot
- Sentence Transformers
- FastAPI
- Streamlit
- Pytest
- NumPy

## 4. Installation

Tested Python version: 3.15.2

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install the tested dependencies:

    python -m pip install -r requirements-lock.txt

Create a local .env file and configure:

    GROQ_API_KEY=your_api_key
    GROQ_MODEL=openai/gpt-oss-120b

Never include real API keys in shared project files.

## 5. Backend API

Start the FastAPI server:

    python -m uvicorn backend.api:app --port 8000

API endpoints:

- GET /health
- GET /schema
- POST /query

Interactive API documentation:

    http://localhost:8000/docs

## 6. Streamlit Interface

In a separate terminal:

    source .venv/bin/activate
    python -m streamlit run frontend/app.py

The interface provides:

- Natural language question input
- Generated SQL
- Query results
- Agent workflow information
- Validation decisions
- Performance metrics
- Raw API response
- CSV export

## 7. SQL Security

The system implements:

- Read-only SQLite connections
- Single-statement SQL validation
- Restricted SQL operations
- Restricted SQL functions
- SQLite authorizer checks
- Query execution time limits
- Row and result size limits

The current production security implementation supports
SELECT and UNION at the root level.

INTERSECT and EXCEPT are supported by the independent Turkish
reference evaluator, but are not fully supported by the
production agent execution pipeline.

## 8. Retrieval-Augmented Generation

Schema retrieval includes:

- Dense semantic retrieval
- BM25 lexical retrieval
- Reciprocal rank fusion
- Hybrid retrieval and reranking
- Foreign key relationship expansion
- Database-specific descriptions
- Business rule context
- Schema context compression
- Adaptive retrieval budgets

Database schemas are indexed independently.

## 9. Benchmark Methods

Four methods are compared using the same configured LLM:

1. Basic LLM
2. RAG + LLM
3. Single ReAct Agent
4. Multi-Agent System

The benchmark records SQL outputs, execution accuracy,
token usage, latency, errors, and available workflow details.

Reference SQL and reference results are used only for
evaluation, not as inputs to the generation agents.

## 10. BIRD Benchmark

Dataset: BIRD Mini-Dev SQLite

Original dataset: 500 questions
Final sampled dataset: 250 questions
Databases: 11
Sampling seed: 42
Planned experiments: 1,000

Three development pilot questions were excluded and
replaced with questions from matching sampling strata.

All 250 final reference SQL queries were verified.

Dry run:

    python -m evaluation.bird_runner --dry-run

Run or resume:

    python -m evaluation.bird_runner \
        --token-budget 150000 \
        --pause 65 \
        --output evaluation/results/bird_final_v1

The BIRD-style execution comparison uses exact set
equality of result rows.

This implementation is not an exact reproduction of
the complete official BIRD evaluation pipeline.

## 11. TURSpider Benchmark

Dataset: TURSpider

Original development dataset: 1,034 rows
Prepared rows after exact deduplication: 1,025
Sample size: 50 questions
Sample databases: 16
Sampling seed: 42
Planned experiments: 200

All 50 reference SQL queries were independently verified.

Dry run:

    python -m turkish_benchmark.runner --dry-run

Run or resume:

    python -m turkish_benchmark.runner \
        --token-budget 150000 \
        --pause 65 \
        --output evaluation/results/turspider_v1

TURSpider-style execution comparison uses ordered,
exact result row equality and preserves duplicates.

The official evaluator's Turkish identifier normalization
is not reproduced in the current implementation.

## 12. Testing

Run the complete automated test suite:

    python -m pytest tests -q

Check installed dependencies:

    python -m pip check

Recorded test status on December 2, 2026:

- 891 automated tests passed.
- 250 BIRD reference queries verified.
- 50 TURSpider reference queries verified.
- BIRD source integrity check passed.

Reference verification does not represent model accuracy.

## 13. Experimental Status

As of December 2, 2026:

| Benchmark | Planned | Completed |
|-----------|---------|-----------|
| BIRD | 1000 | 3 |
| TURSpider | 200 | 0 |

The live benchmark was interrupted by Groq rate limits.

The remaining experiments must be completed before reporting
final academic execution accuracy.

Development pilots must not be combined with final results.

## 14. Reproducibility and Checkpoints

The benchmark stores:

- Experiment manifests
- Source code hashes
- Dataset hashes
- Database hashes where configured
- JSONL checkpoints
- Experiment results
- Summary statistics

Completed cases are skipped when a compatible experiment
is resumed.

Rate-limited and incomplete cases remain pending.

Token budgets are soft session limits, not guaranteed
provider-side usage limits.

## 15. Known Limitations

- Live academic experiments are incomplete.
- API limits affect the experiment completion process.
- LLM output is not guaranteed to be deterministic.
- Some valid compound SQL queries are rejected by the
  production security layer.
- Context compression can omit relevant retrieval documents.
- Semantic validation can make incorrect decisions.
- Benchmark protocols differ from the complete official
  evaluation implementations.
- Browser-based CSV download requires final verification.
- The Turkish benchmark live generation and resume path
  has not yet been verified through a complete API run.

## 16. Dataset Sources

BIRD Mini-Dev:

https://github.com/bird-bench/mini_dev

TURSpider:

https://github.com/alibugra/TURSpider

Kanburoglu, A. B., and Boray Tek, F. (2024).
TURSpider: A Turkish Text-to-SQL Dataset and LLM-Based Study.
IEEE Access, 12, 169379-169387.
https://doi.org/10.1109/ACCESS.2024.3498841

Dataset redistribution requires separate license verification.
External benchmark databases should be obtained from their
original sources rather than included in a public delivery.

