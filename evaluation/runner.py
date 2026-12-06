from backend.agents.react_generator import (
    MAX_TOOL_STEPS,
    MAX_SQL_EXECUTIONS,
)

import argparse
import csv
import hashlib
import json
import os

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep

from backend.config import settings
from backend.db import get_database_path
from backend.llm_errors import LLMError
from backend.sql_executor import execute_sql

from evaluation.methods import METHODS, run_method
from evaluation.comparator import (
    compare_results,
    exact_match,
)


ROOT = Path(__file__).resolve().parent

DEFAULT_DATASET = ROOT / "local_questions.json"

DEFAULT_RESULTS = ROOT / "results" / "local"


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def file_hash(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def load_questions(path):

    questions = json.loads(
        Path(path).read_text()
    )

    if not isinstance(questions, list):

        raise ValueError(
            "Dataset must be a JSON list."
        )

    seen = set()

    for item in questions:

        for field in (
            "id",
            "question",
            "reference_sql",
        ):

            if not isinstance(
                item.get(field), str
            ) or not item[field].strip():

                raise ValueError(
                    f"Missing or invalid field: {field}"
                )

        if item["id"] in seen:

            raise ValueError(
                f"Duplicate question: {item['id']}"
            )

        seen.add(item["id"])

    return questions


def atomic_json_write(path, payload):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            default=str,
        ) + "\n"
    )

    os.replace(temporary, path)


def append_record(path, record):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                default=str,
            ) + "\n"
        )

        file.flush()
        os.fsync(file.fileno())


def load_records(path):

    path = Path(path)

    if not path.exists():

        return []

    records = []

    with path.open(
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                records.append(
                    json.loads(line)
                )

    return records


def record_key(record):

    return (
        record["question_id"],
        record["method"],
    )


def completed_records(records):

    completed = {}

    for record in records:

        if record.get("status") == "completed":

            completed[record_key(record)] = record

    return completed


def create_manifest(dataset):

    database = get_database_path()

    source_files = sorted(
        list(
            Path("backend").rglob("*.py")
        ) + list(
            Path("evaluation").rglob("*.py")
        )
    )

    return {
        "dataset": str(
            Path(dataset).resolve()
        ),
        "dataset_sha256": file_hash(dataset),
        "database": str(database.resolve()),
        "database_sha256": file_hash(database),
        "model": settings.groq_model,
        "embedding_model": settings.embedding_model,
        "temperature": 0.0,
        "max_sql_attempts": (
            settings.max_agent_iterations
        ),
        "single_react_action_budget": 8,

        "multi_agent_react_enabled": True,
        "multi_agent_tool_step_budget": (
            MAX_TOOL_STEPS
        ),
        "multi_agent_tool_execution_budget": (
            MAX_SQL_EXECUTIONS
        ),
        "query_timeout_seconds": (
            settings.query_timeout_seconds
        ),

        "rate_limit_retries": (
            settings.llm_rate_limit_retries
        ),
        "rate_limit_wait_seconds": (
            settings.llm_rate_limit_wait_seconds
        ),
        "rate_limit_max_wait_seconds": (
            settings.llm_rate_limit_max_wait_seconds
        ),
        "source_hashes": {
            str(path): file_hash(path)
            for path in source_files
        },
    }


def validate_manifest(output, manifest):

    path = output / "manifest.json"

    if path.exists():

        previous = json.loads(
            path.read_text()
        )

        if previous != manifest:

            raise ValueError(
                "Experiment configuration changed. "
                "Use a new output directory."
            )

    else:

        atomic_json_write(
            path,
            manifest,
        )


def run_case(question, method):

    started = perf_counter()

    record = {
        "timestamp": utc_now(),
        "question_id": question["id"],
        "question": question["question"],
        "method": method,
        "language": question.get(
            "language", "unknown"
        ),
        "category": question.get(
            "category", "unknown"
        ),
        "model": settings.groq_model,
        "reference_sql": question["reference_sql"],
        "ordered": question.get("ordered", False),
        "candidate_sql": None,
        "execution_success": False,
        "execution_accuracy": False,
        "normalized_exact_match": False,
        "method_success": False,
        "attempts": 0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "llm_calls": 0,
        "failed_calls": 0,
        "usage_missing_calls": 0,
        "duration_seconds": 0.0,
        "method_duration_seconds": 0.0,
        "error_type": None,
        "error": None,
        "retryable": False,
        "status": "completed",
    }

    metrics = {}

    # Reference results are never given to the method.

    try:

        reference = execute_sql(
            question["reference_sql"],
            benchmark=True,
        )

        if not reference.get("success"):

            raise ValueError(
                "Reference SQL execution failed."
            )

        if reference.get("truncated"):

            raise ValueError(
                "Reference SQL result was truncated."
            )

    except Exception as error:

        record["status"] = "reference_error"

        record["error_type"] = type(error).__name__

        record["error"] = str(error)[:1000]

        return record

    try:

        result = run_method(
            method,
            question["question"],
        )

        metrics = result.get("metrics") or {}

        sql = result.get("sql")

        record["candidate_sql"] = sql

        record["attempts"] = result.get(
            "attempts", 0
        )

        record["method_success"] = (
            result.get("success") is True
        )

        record["sql_history"] = result.get(
            "sql_history", []
        )

        # REVISION_V2_BENCHMARK_TRACE

        record["agent_history"] = result.get(
            "agent_history", []
        )

        record["tool_trace"] = result.get(
            "tool_trace", []
        )

        record["tool_steps"] = result.get(
            "tool_steps", 0
        )

        record["tool_executions"] = result.get(
            "tool_executions", 0
        )

        record["stop_reason"] = result.get(
            "stop_reason"
        )


        record["decision_history"] = result.get(
            "decision_history", []
        )

        record["error_history"] = result.get(
            "error_history", []
        )

        candidate = result.get(
            "query_result", {}
        )

        # Measure actual execution separately
        # from agent acceptance.

        if sql:

            record["normalized_exact_match"] = (
                exact_match(
                    sql,
                    question["reference_sql"],
                )
            )

            if not candidate.get("success"):

                try:

                    candidate = execute_sql(
                        sql,
                        benchmark=True,
                    )

                except Exception:

                    candidate = {
                        "success": False
                    }

        record["execution_success"] = (
            candidate.get("success") is True
        )

        record["execution_accuracy"] = (
            record["method_success"]
            and compare_results(
                candidate,
                reference,
                ordered=record["ordered"],
            )
        )

        if not record["method_success"]:

            record["error_type"] = (
                "METHOD_FAILURE"
            )

            record["error"] = result.get(
                "error"
            )

        elif not record["execution_accuracy"]:

            record["error_type"] = (
                "RESULT_MISMATCH"
            )

        record["reference_result"] = reference

        record["candidate_result"] = candidate

    except LLMError as error:

        metrics = getattr(
            error,
            "workflow_metrics",
            {},
        )

        record["error_type"] = error.code

        record["error"] = str(error)

        record["retryable"] = error.retryable

        if error.retryable:

            record["status"] = "deferred"

        else:

            record["status"] = "blocked"

    except Exception as error:

        metrics = getattr(
            error,
            "workflow_metrics",
            {},
        ) or metrics

        record["status"] = "internal_error"

        record["error_type"] = type(error).__name__

        record["error"] = str(error)[:1000]

    for field in (
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "llm_calls",
        "failed_calls",
        "usage_missing_calls",
    ):

        record[field] = metrics.get(
            field, 0
        )

    record["metrics"] = metrics

    record["method_duration_seconds"] = (
        metrics.get(
            "total_duration_seconds", 0
        )
    )

    record["duration_seconds"] = round(
        perf_counter() - started,
        6,
    )

    return record


def summarize(records):

    completed = list(
        completed_records(records).values()
    )

    groups = defaultdict(list)

    for record in completed:

        groups[record["method"]].append(
            record
        )

    summary = []

    for method in METHODS:

        group = groups.get(method, [])

        count = len(group)

        if not count:

            continue

        successful = sum(
            bool(row["execution_success"])
            for row in group
        )

        correct = sum(
            bool(row["execution_accuracy"])
            for row in group
        )

        exact = sum(
            bool(
                row["normalized_exact_match"]
            )
            for row in group
        )

        total_tokens = sum(
            row["total_tokens"]
            for row in group
        )

        summary.append({
            "method": method,
            "questions": count,
            "execution_success_count": successful,
            "correct_count": correct,
            "execution_success_pct": round(
                successful / count * 100, 4
            ),
            "execution_accuracy_pct": round(
                correct / count * 100, 4
            ),
            "normalized_exact_match_pct": round(
                exact / count * 100, 4
            ),
            "total_tokens": total_tokens,
            "average_tokens": round(
                total_tokens / count, 2
            ),
            "average_duration_seconds": round(
                sum(
                    row["method_duration_seconds"]
                    for row in group
                ) / count,
                6,
            ),
            "total_llm_calls": sum(
                row["llm_calls"]
                for row in group
            ),
            "missing_usage_calls": sum(
                row["usage_missing_calls"]
                for row in group
            ),
        })

    return summary


def write_csv(path, records):

    if not records:

        return

    fields = list(dict.fromkeys(
        key
        for record in records
        for key in record
    ))

    with Path(path).open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for record in records:

            row = {}

            for key, value in record.items():

                if isinstance(
                    value, (dict, list)
                ):

                    value = json.dumps(
                        value,
                        ensure_ascii=False,
                        default=str,
                    )

                if isinstance(value, str):

                    if value.lstrip().startswith(
                        ("=", "+", "-", "@")
                    ):

                        value = "'" + value

                row[key] = value

            writer.writerow(row)


def export_results(output, records):

    summary = summarize(records)

    atomic_json_write(
        output / "results.json",
        records,
    )

    atomic_json_write(
        output / "summary.json",
        summary,
    )

    write_csv(
        output / "results.csv",
        records,
    )

    write_csv(
        output / "summary.csv",
        summary,
    )

    print("\n========== BENCHMARK SUMMARY ==========")

    for item in summary:

        print(
            f"{item['method']:15s} | "
            f"N={item['questions']:3d} | "
            f"EX={item['execution_accuracy_pct']:6.2f}% | "
            f"Tokens={item['average_tokens']:9.2f}"
        )

    print("\nOutput directory:", output)


def run_experiment(
    dataset,
    output,
    methods,
    limit=None,
    token_budget=50000,
    pause_seconds=65,
):

    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    validate_manifest(
        output,
        create_manifest(dataset),
    )

    questions = load_questions(dataset)

    if limit is not None:

        questions = questions[:limit]

    checkpoint = output / "checkpoint.jsonl"

    records = load_records(checkpoint)

    completed = completed_records(records)

    session_tokens = 0

    pending = [
        (question, method)
        for question in questions
        for method in methods
        if (
            question["id"], method
        ) not in completed
    ]

    print("\n========== BENCHMARK CONFIG ==========")
    print("Model:", settings.groq_model)
    print("Questions:", len(questions))
    print("Methods:", ", ".join(methods))
    print("Pending cases:", len(pending))
    print("Session token budget:", token_budget)
    print("Pause seconds:", pause_seconds)

    try:

        for index, (question, method) in enumerate(
            pending,
            start=1,
        ):

            if session_tokens >= token_budget:

                print(
                    "\nSession token budget reached."
                )

                break

            print(
                f"\n[{index}/{len(pending)}] "
                f"{question['id']} | {method}",
                flush=True,
            )

            record = run_case(
                question,
                method,
            )

            append_record(
                checkpoint,
                record,
            )

            records.append(record)

            session_tokens += record[
                "total_tokens"
            ]

            print(
                "Status:", record["status"],
                "| Correct:", record["execution_accuracy"],
                "| Tokens:", record["total_tokens"],
                "| Session tokens:", session_tokens,
                flush=True,
            )

            if record["status"] != "completed":

                print(
                    "Experiment paused:",
                    record["error_type"],
                )

                break

            if (
                index < len(pending)
                and session_tokens < token_budget
                and pause_seconds > 0
            ):

                sleep(pause_seconds)

    except KeyboardInterrupt:

        print(
            "\nExperiment interrupted. "
            "Completed cases were saved."
        )

    finally:

        export_results(
            output,
            records,
        )

    return records


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULTS,
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
    )

    parser.add_argument(
        "--limit",
        type=int,
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=50000,
    )

    parser.add_argument(
        "--pause",
        type=float,
        default=65,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:

        parser.error("--limit must be positive")

    if args.token_budget < 1:

        parser.error("--token-budget must be positive")

    if args.pause < 0:

        parser.error("--pause cannot be negative")

    if args.dry_run:

        questions = load_questions(
            args.dataset
        )

        if args.limit is not None:

            questions = questions[:args.limit]

        print("\n========== DRY RUN ==========")
        print("Model:", settings.groq_model)
        print("Questions:", len(questions))
        print("Methods:", args.methods)
        print(
            "Planned experiments:",
            len(questions) * len(args.methods),
        )

        for question in questions:

            result = execute_sql(
                question["reference_sql"],
                benchmark=True,
            )

            assert result["success"] is True

            assert not result.get("truncated")

            print(
                question["id"],
                "REFERENCE OK",
                result.get("row_count"),
            )

        print("\nDRY RUN: PASSED")

        return

    run_experiment(
        dataset=args.dataset,
        output=args.output,
        methods=args.methods,
        limit=args.limit,
        token_budget=args.token_budget,
        pause_seconds=args.pause,
    )


if __name__ == "__main__":

    main()
