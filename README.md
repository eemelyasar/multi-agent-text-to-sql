# Text-to-SQL — V3 Revision

## Latest revision status

- Offline regression tests: 1004/1004 passed.
- New regression tests: 22.
- Two legacy NULL tests updated with backups.
- Dependency check: passed.
- Independent SQLite acceptance test: passed.

## V3 improvements

- Literal-list IN filter validation.
- Filter values are compared without depending on list order.
- Invalid filters and OR bypass attempts are rejected by
  the planned-filter validation tests.
- NULL-containing results use deterministic rendering.
- SQL NULL and numeric zero are preserved separately.
- NULL answer previews are limited to 20 rows.
- Duplicate result column names are preserved.

## Current limitations

- IN subqueries and NOT IN are outside this revision.
- V3 live model validation is pending.
- Live observation-driven ReAct evidence is pending.
- V3 academic benchmark performance has not been measured.

## Academic benchmark status — frozen V2

- TURSpider: 15/200
- BIRD: 1/1000

The experiments are incomplete due to API rate limits.
Existing V2 results must not be attributed to V3.
Offline test success is not benchmark execution accuracy.

The README content below describes earlier V2 work.
Version-specific results must be interpreted accordingly.

---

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

    LLM_INVALID_RESPONSE_RECOVERY=1 python -m uvicorn backend.api:app --port 8000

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

    python -m evaluation.revision_benchmark --dataset bird --phase final --dry-run

Run or resume:

    python -m evaluation.revision_benchmark --dataset bird --phase final --token-budget 100000 --pause 65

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

    python -m evaluation.revision_benchmark --dataset turspider --phase final --dry-run

Run or resume:

    python -m evaluation.revision_benchmark --dataset turspider --phase final --token-budget 100000 --pause 65

TURSpider-style execution comparison uses ordered,
exact result row equality and preserves duplicates.

The official evaluator's Turkish identifier normalization
is not reproduced in the current implementation.

## 12. Testing

Run the complete automated test suite:

    python -m pytest tests -q

Check installed dependencies:

    python -m pip check

Recorded test status on December 6, 2026:

- 982 automated tests passed.
- 250 BIRD reference queries verified.
- 50 TURSpider reference queries verified.
- BIRD source integrity check passed.

Reference verification does not represent model accuracy.

## 13. Experimental Status

Updated: December 6, 2026.

### Current frozen V2 final evaluation

| Dataset | Planned | Completed | Pending |
|---|---:|---:|---:|
| TURSpider | 200 | 15 | 185 |
| BIRD | 1000 | 1 | 999 |
| Total | 1200 | 16 | 1184 |

Known token consumption: 61,704.
Calls with missing usage measurements: 12.

Academic evaluation remains partial due to API
rate limits and connection errors.

### Historical experiments

Earlier pilot and final experiments belong to
previous experimental source versions.

- BIRD pilot: 8 completed.
- TURSpider pilot: 4 completed.
- Earlier TURSpider final: 25 completed.

These historical records are excluded from
the current frozen V2 final evaluation.

Partial results do not establish method superiority.

Current working results are stored under:

- runs/turspider_final/
- runs/bird_final/

Shareable aggregate reports are stored under
revision_reports/.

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
- Browser CSV export was verified with NULL, zero and Turkish characters. Natural-language answers may incorrectly describe NULL as zero.
- The TURSpider pilot completed successfully. The final benchmark remains incomplete.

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



## 17. Reconstructing external benchmark datasets

Run all commands from the project root.

External benchmark databases and raw question files
are not included in the delivery archive.

### BIRD Mini-Dev

Official repository:
https://github.com/bird-bench/mini_dev

Question source:
https://huggingface.co/datasets/birdsql/bird_mini_dev

Pinned question revision:

    5b256b5a9c17478f06ed6912612e9a14d17065c8

Obtain mini_dev_complete.zip through the official
distribution and place it at:

    data/benchmarks/bird/raw/mini_dev_complete.zip

The question source can be downloaded automatically
using the pinned Hugging Face revision:

    python -m evaluation.prepare_bird

Alternatively, supply the original pinned question file:

    python -m evaluation.prepare_bird --local-source path/to/mini_dev_sqlite.jsonl

Then reconstruct the final sample and schema dictionary:

    python -m evaluation.prepare_bird_final
    python -m evaluation.bird_dictionary
    python -m evaluation.revision_benchmark --dataset bird --phase final --dry-run

The final sample must match the original recorded SHA256.
The three development pilot questions remain excluded.

### TURSpider

Official repository:
https://github.com/alibugra/TURSpider

Recorded revision:

    49bb962d60bac1718e33113fb8ca4a7824e53bb2

Obtain the repository at:

    data/benchmarks/turkish/official

Required files:

    official/data/dev.csv
    official/database/database_part1.zip
    official/database/database_part2.zip

Keep the repository's Git metadata for revision verification.

The dev.csv file is tab-separated.

Preparation:

    python -m turkish_benchmark.prepare_sources
    python -m turkish_benchmark.prepare
    python -m evaluation.revision_benchmark --dataset turspider --phase final --dry-run

The source preparation step extracts SQLite databases
and generates data/benchmarks/turkish/manifest.json.

The existing deterministic sample selection is preserved.

The reference evaluator supports read-only SELECT,
UNION, INTERSECT and EXCEPT.

External data redistribution requires permission.
The dataset preparation scripts do not grant such permission.

### Experiment versioning

Previous experiment checkpoints belong to the original
architecture. Revised code must use separate experiment
output directories and manifests.

Reference validation is not model execution accuracy.


## Multi-Agent ReAct revision

The default Multi-Agent workflow now contains an
application-managed ReAct generation stage.

Available tools:

- search_schema
- get_table_info
- execute_candidate
- finish

The per-question budget is eight model action steps
and five candidate tool executions.

Independent Validator executions are separate from
the candidate tool execution budget.

Candidate execution uses the existing read-only
SQL executor and SQL security policy.

A successful candidate execution is not equivalent
to semantic acceptance.

The independent Validator remains responsible for
acceptance, correction, retrieval and replanning.

The classic SQL generator remains available through
the explicit react_enabled=False workflow option.

ReAct is enabled by default in production.

The HTTP query response includes:

- tool_trace
- tool_steps
- tool_executions

The Streamlit Agent Workflow tab displays the tool
execution trace, observations and Validator decisions.

Benchmark records preserve the same tool history.

Public traces do not include raw SQL result samples.

### SQL correctness regression

Controlled SQLite fixtures cover:

- All-order counts.
- Unrequested status filters.
- Top-N sorting and limits.
- Date boundary conditions.
- Customers without orders.
- Invalid column references.
- JOIN relationships and aggregation.
- Incorrect aggregation functions.
- Empty query results.
- Row multiplication caused by JOIN operations.

The explicit unfiltered count guard is limited to
specific direct all-orders count questions.

General semantic filtering and aggregation correctness
still require independent semantic validation.

### SQL coverage

The production SQL security policy permits
SELECT and UNION root statements.

#### BIRD

Questions: 250

- Select: 248
- Union: 2

#### TURSpider

Questions: 50

- Intersect: 4
- Select: 45
- Union: 1



Reference queries using INTERSECT or EXCEPT may
exceed the current production root statement scope.

Equivalent supported SELECT formulations may
still solve those questions.

The independent TURSpider reference executor has
a broader read-only compound query scope.

This difference must be disclosed in academic
benchmark interpretation.

### Validation evidence

Automated tests verify controlled application
behavior. They do not establish live model accuracy.

Controlled token accounting is not a measurement
of actual Groq provider token consumption.

Browser CSV download was manually verified. This is separate from Streamlit automated tests.

Historical academic records remain separate from
the current frozen V2 final experiments.


## Revision V2 academic experiments

The revised benchmark entry point is:

    python -m evaluation.revision_benchmark

Pilot runs:

    python -m evaluation.revision_benchmark --dataset bird --phase pilot
    python -m evaluation.revision_benchmark --dataset turspider --phase pilot

Final runs:

    python -m evaluation.revision_benchmark --dataset turspider --phase final --token-budget 150000
    python -m evaluation.revision_benchmark --dataset bird --phase final --token-budget 150000

Resume the current frozen V2 final experiments using their compatible manifests and local checkpoints. Historical checkpoints must remain separate.

Completed question-method pairs are skipped.
Experiment manifests reject incompatible configuration
or source changes.

Pilot records and final records are stored separately.

BIRD uses set-based execution comparison and strict
result comparison.

TURSpider uses ordered exact-row comparison.
These implementations are adapted local evaluation
protocols, not claims of official leaderboard scores.

Multi-Agent cost includes its natural-language Answer
Agent. The other methods primarily generate and
execute SQL, so the workload difference must be
considered in cost comparisons.

API failures are recorded separately from completed
SQL accuracy outcomes.

Incomplete experiment accuracy is partial.
Final accuracy is not reported before completion.

The session token budget is checked between cases.
It is not a hard provider-side token limit.

Known usage excludes unavailable provider usage.
All attempted usage and completed-case usage are
reported separately.

The default pause between cases is 65 seconds.


## Final delivery acceptance

The December 6, 2026 delivery revision includes:

- 982 passing automated tests in a clean environment.
- 300 successfully verified reference SQL queries.
- 16 passing controlled ReAct tests.
- Successful dependency verification.
- Live FastAPI and Streamlit operation.
- Turkish customer count query.
- Multi-table JOIN and discounted spending query.
- Negative numeric filter support.
- Empty-result handling.
- Monthly grouping and chronological sorting.
- STRFTIME, DATE and restricted DATETIME filter support.
- Browser CSV download with Turkish characters.
- ReAct tool history visualization.
- Bounded invalid-response recovery for live use.

The optional environment variable
LLM_INVALID_RESPONSE_RECOVERY=1 enables one additional
recovery attempt when the provider returns invalid or empty
content. Rate-limit handling remains separate.

Provider recovery is not guaranteed.

### Remaining limitations

- The academic final evaluation is incomplete.
- Current V2 final experiments use compatible frozen
  source manifests. Historical experiments remain separate.
- Live observation-driven ReAct decision changes have
  not been independently demonstrated.
- Browser CSV NULL and zero export was verified.
- Natural-language answers may incorrectly represent
  NULL values as zero.
- Planned IN filters may be rejected by the validator.
- The completed-orders discounted total was independently
  calculated as 88,150 and matched the live SQL result.
- Natural-language explanations remain model-dependent.
- SQL validation is not a formal proof of semantic correctness.
- External datasets require separate acquisition and
  redistribution permission.

### Delivery contents

This distribution contains application source code,
automated tests, the demo SQLite database, preparation
scripts, selected experiment metadata and aggregate reports.

API keys, virtual environments, external databases,
raw benchmark questions, raw checkpoints, runtime logs,
and embedding caches are excluded.

Academic benchmark reconstruction requires obtaining
the original dataset sources separately.

Existing experiment checkpoints remain in the local
research working directory.

