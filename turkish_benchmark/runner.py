import argparse
import json
import sqlite3
import time

from pathlib import Path
from contextlib import closing
from unittest.mock import patch

import sqlglot

from sqlglot import exp

from backend.config import settings

from evaluation import runner

from evaluation.database_context import use_database


DATASET = Path(
    "evaluation/datasets/turspider_50.json"
)

METHODS = [
    "basic_llm",
    "rag_llm",
    "single_react",
    "multi_agent",
]


def execute_reference(sql, *, benchmark=True):

    from backend.db import get_database_path

    statements = [
        statement
        for statement in sqlglot.parse(
            sql,
            read="sqlite",
        )
        if statement is not None
    ]

    if len(statements) != 1:
        raise ValueError(
            "Only one SQL statement is allowed."
        )

    if not isinstance(
        statements[0],
        (
            exp.Select,
            exp.Union,
            exp.Intersect,
            exp.Except,
        ),
    ):
        raise ValueError(
            "Only read-only SELECT queries are allowed."
        )

    blocked_functions = {
        "load_extension",
        "readfile",
        "writefile",
        "eval",
        "fts3_tokenizer",
    }

    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }

    def authorize(
        action,
        arg1,
        arg2,
        database,
        source,
    ):

        if action not in allowed_actions:
            return sqlite3.SQLITE_DENY

        if action == sqlite3.SQLITE_FUNCTION:

            if (arg2 or arg1 or "").lower() in blocked_functions:
                return sqlite3.SQLITE_DENY

        return sqlite3.SQLITE_OK

    start = time.monotonic()

    path = get_database_path()

    with closing(
        sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=5,
        )
    ) as conn:

        conn.execute("PRAGMA query_only = ON")

        conn.set_authorizer(authorize)

        conn.setlimit(
            sqlite3.SQLITE_LIMIT_LENGTH,
            10 * 1024 * 1024,
        )

        conn.set_progress_handler(
            lambda: int(
                time.monotonic() - start > 15
            ),
            1000,
        )

        cursor = conn.execute(sql)

        columns = [
            column[0]
            for column in cursor.description
        ]

        rows = []

        total_bytes = 0

        for row in cursor:

            if len(rows) >= 100_000:
                raise ValueError(
                    "Result row limit exceeded."
                )

            for value in row:

                if isinstance(value, str):
                    size = len(value.encode("utf-8"))

                elif isinstance(value, bytes):
                    size = len(value)

                else:
                    size = 8

                if size > 1024 * 1024:
                    raise ValueError(
                        "Cell size limit exceeded."
                    )

                total_bytes += size + 8

                if total_bytes > 10 * 1024 * 1024:
                    raise ValueError(
                        "Result size limit exceeded."
                    )

            rows.append(list(row))

    return {
        "success": True,
        "sql": sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": False,
        "execution_time_ms": round(
            (time.monotonic() - start) * 1000,
            2,
        ),
    }


def turspider_match(candidate, reference):

    if not candidate.get("success"):
        return False

    if not reference.get("success"):
        return False

    if candidate.get("truncated"):
        return False

    if reference.get("truncated"):
        return False

    return candidate["rows"] == reference["rows"]


def run_case(question, method):

    prepared = {
        **question,
        "ordered": True,
    }

    with use_database(
        question["database_path"]
    ):

        with patch.object(
            runner,
            "execute_sql",
            execute_reference,
        ):

            record = runner.run_case(
                prepared,
                method,
            )

        if record["status"] == "completed":

            candidate = {}

            sql = record.get("candidate_sql")

            if sql:

                try:

                    candidate = execute_reference(sql)

                except Exception as error:

                    record["scoring_error"] = str(error)

            record["candidate_result"] = candidate

            record["turspider_execution_accuracy"] = (
                turspider_match(
                    candidate,
                    record.get("reference_result", {}),
                )
            )

            record["accepted_turspider_accuracy"] = (
                record["method_success"]
                and record["turspider_execution_accuracy"]
            )

    record["db_id"] = question["db_id"]

    record["difficulty"] = question["difficulty"]

    return record


def summarize(records, questions):

    completed = list(
        runner.completed_records(records).values()
    )

    summary = []

    for method in METHODS:

        group = [
            record for record in completed
            if record["method"] == method
        ]

        count = len(group)

        correct = sum(
            bool(
                row.get(
                    "turspider_execution_accuracy"
                )
            )
            for row in group
        )

        summary.append({
            "method": method,
            "completed": count,
            "planned": len(questions),
            "remaining": len(questions) - count,
            "correct": correct,
            "partial_execution_accuracy": (
                round(100 * correct / count, 4)
                if count else None
            ),
            "final_execution_accuracy": (
                round(100 * correct / count, 4)
                if count == len(questions) else None
            ),
            "average_tokens": (
                sum(
                    row.get("total_tokens", 0)
                    for row in group
                ) / count
                if count else None
            ),
        })

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--token-budget",
        type=int,
        default=25000,
    )

    parser.add_argument(
        "--pause",
        type=int,
        default=65,
    )

    parser.add_argument(
        "--output",
        default="evaluation/results/turspider_v1",
    )

    args = parser.parse_args()

    questions = json.loads(
        DATASET.read_text()
    )

    print("========== TURSPIDER CONFIG ==========")

    print("Model:", settings.groq_model)

    print("Questions:", len(questions))

    print("Methods:", METHODS)

    print(
        "Databases:",
        len({q["db_id"] for q in questions}),
    )

    print(
        "Planned experiments:",
        len(questions) * len(METHODS),
    )

    if args.dry_run:

        for question in questions:

            with use_database(
                question["database_path"]
            ):

                execute_reference(
                    question["reference_sql"]
                )

        print("Reference validation: 50/50")
        print("TURSPIDER DRY RUN: PASSED")

        return

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = runner.create_manifest(DATASET)

    manifest.update({
        "benchmark": "TURSpider",
        "methods": METHODS,
        "evaluation_protocol": "ordered_exact_rows",
        "turkish_runner_sha256": runner.file_hash(
            Path(__file__)
        ),
        "databases": {
            question["db_id"]: runner.file_hash(
                Path(question["database_path"])
            )
            for question in questions
        },
    })

    runner.validate_manifest(
        output,
        manifest,
    )

    checkpoint = output / "checkpoint.jsonl"

    records = runner.load_records(checkpoint)

    completed = runner.completed_records(records)

    pending = [
        (question, method)
        for question in questions
        for method in METHODS
        if (question["id"], method) not in completed
    ]

    print("Pending experiments:", len(pending))

    session_tokens = 0

    for index, (question, method) in enumerate(
        pending, 1
    ):

        if session_tokens >= args.token_budget:

            print("Session token budget reached.")

            break

        print(
            f"\n[{index}/{len(pending)}]",
            question["id"],
            method,
            flush=True,
        )

        record = run_case(
            question,
            method,
        )

        runner.append_record(
            checkpoint,
            record,
        )

        records.append(record)

        session_tokens += record.get(
            "total_tokens", 0
        )

        runner.atomic_json_write(
            output / "results.json",
            records,
        )

        runner.atomic_json_write(
            output / "summary.json",
            summarize(records, questions),
        )

        print(
            "Status:", record["status"],
            "| EX:", record.get(
                "turspider_execution_accuracy"
            ),
            "| Tokens:", record.get(
                "total_tokens", 0
            ),
            "| Session:", session_tokens,
        )

        if record["status"] != "completed":

            print(
                "Experiment paused:",
                record.get("error_type"),
            )

            break

        if index < len(pending):
            time.sleep(args.pause)

    print("\n========== TURSPIDER SUMMARY ==========")

    print(json.dumps(
        summarize(records, questions),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":

    main()
