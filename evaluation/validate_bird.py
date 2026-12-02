import json

from collections import Counter
from pathlib import Path
from time import perf_counter

import sqlglot

from backend.db import (
    get_database_path,
    get_schema,
    get_relationships,
)

from backend.sql_executor import execute_sql

from evaluation.database_context import use_database


DATASET = Path(
    "evaluation/datasets/bird_250.json"
)

OUTPUT = Path(
    "evaluation/datasets/bird_validation.json"
)


def has_order_by(sql):

    try:

        tree = sqlglot.parse_one(
            sql,
            read="sqlite",
        )

        return tree.args.get("order") is not None

    except Exception:

        return False


def validate_reference(question):

    started = perf_counter()

    record = {
        "question_id": question["id"],
        "source_question_id": question.get(
            "source_question_id"
        ),
        "db_id": question["db_id"],
        "difficulty": question["difficulty"],
        "reference_sql": question["reference_sql"],
        "ordered": has_order_by(
            question["reference_sql"]
        ),
        "success": False,
        "row_count": None,
        "column_count": None,
        "error_type": None,
        "error": None,
    }

    try:

        with use_database(
            question["database_path"]
        ):

            result = execute_sql(
                question["reference_sql"],
                benchmark=True,
            )

            if not result.get("success"):

                record["error_type"] = (
                    "EXECUTION_FAILURE"
                )

                record["error"] = result.get(
                    "error"
                )

            elif result.get("truncated"):

                record["error_type"] = (
                    "TRUNCATED_RESULT"
                )

            else:

                record["success"] = True

                record["row_count"] = (
                    result.get("row_count")
                )

                record["column_count"] = len(
                    result.get("columns", [])
                )

    except Exception as error:

        record["error_type"] = (
            type(error).__name__
        )

        record["error"] = str(error)[:1000]

    record["duration_seconds"] = round(
        perf_counter() - started,
        6,
    )

    return record


def main():

    questions = json.loads(
        DATASET.read_text()
    )

    original_database = (
        get_database_path().resolve()
    )

    databases = {
        question["db_id"]:
        question["database_path"]
        for question in questions
    }

    print("\n========== DATABASE SWITCH TEST ==========")

    for db_id, path in sorted(
        databases.items()
    ):

        with use_database(path):

            schema = get_schema()

            relationships = get_relationships()

            assert schema

            print(
                db_id,
                "| Tables:", len(schema),
                "| Relationships:", len(relationships),
                "| OK",
                flush=True,
            )

    assert (
        get_database_path().resolve()
        == original_database
    )

    print("\nDatabase restoration: PASSED")

    print("\n========== REFERENCE SQL VALIDATION ==========")

    records = []

    started = perf_counter()

    for index, question in enumerate(
        questions,
        start=1,
    ):

        record = validate_reference(
            question
        )

        records.append(record)

        status = (
            "PASS"
            if record["success"]
            else "FAIL"
        )

        print(
            f"[{index:03d}/{len(questions)}] "
            f"{question['id']} | "
            f"{question['db_id']} | "
            f"{status} | "
            f"Rows: {record['row_count']} | "
            f"{record['duration_seconds']:.3f}s",
            flush=True,
        )

        if not record["success"]:

            print(
                "  Error:",
                record["error_type"],
                record["error"],
                flush=True,
            )

    valid = [
        row for row in records
        if row["success"]
    ]

    invalid = [
        row for row in records
        if not row["success"]
    ]

    summary = {
        "total_questions": len(questions),
        "valid_references": len(valid),
        "invalid_references": len(invalid),
        "empty_results": sum(
            row["row_count"] == 0
            for row in valid
        ),
        "ordered_queries": sum(
            row["ordered"]
            for row in records
        ),
        "error_distribution": dict(
            Counter(
                row["error_type"]
                for row in invalid
            )
        ),
        "duration_seconds": round(
            perf_counter() - started,
            6,
        ),
    }

    OUTPUT.write_text(
        json.dumps(
            {
                "summary": summary,
                "records": records,
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\n========== VALIDATION SUMMARY ==========")

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ))

    print("\n========== FAILED REFERENCES ==========")

    for row in invalid:

        print(
            row["question_id"],
            row["db_id"],
            row["error_type"],
            row["error"],
        )

    assert (
        get_database_path().resolve()
        == original_database
    )

    print("\nOriginal database restored: YES")

    print("Validation report:", OUTPUT)

    print("\nBIRD REFERENCE INSPECTION: FINISHED")


if __name__ == "__main__":

    main()
