import argparse
import json

from collections import defaultdict
from pathlib import Path
from time import sleep

from backend.config import settings
from backend.db import get_database_path
from backend.retrieval.documents import (
    get_dictionary_path,
)

from evaluation import runner

from evaluation.database_context import use_database

from evaluation.bird_comparator import (
    bird_execution_match,
)

from evaluation.validate_bird import has_order_by

from evaluation.methods import METHODS


DATASET = Path(
    "evaluation/datasets/bird_final_250.json"
)

DATASET_MANIFEST = Path(
    "evaluation/datasets/bird_manifest.json"
)


def build_question(question, use_evidence=True):

    text = question["question"]

    evidence = question.get("evidence") or ""

    if use_evidence and evidence.strip():

        text += (
            "\n\nProvided external knowledge "
            "(interpretation context):\n"
            + evidence
        )

    return text


def run_bird_case(
    question,
    method,
    use_evidence=True,
):

    prepared = {
        **question,
        "question": build_question(
            question,
            use_evidence,
        ),
        "ordered": has_order_by(
            question["reference_sql"]
        ),
    }

    with use_database(
        question["database_path"]
    ):

        record = runner.run_case(
            prepared,
            method,
        )

    record["question"] = question["question"]

    record["db_id"] = question["db_id"]

    record["difficulty"] = question["difficulty"]

    record["source_question_id"] = (
        question.get("source_question_id")
    )

    record["evidence"] = question.get(
        "evidence", ""
    )

    record["evidence_enabled"] = use_evidence

    record["strict_execution_accuracy"] = (
        record["execution_accuracy"]
    )

    record["bird_execution_accuracy"] = (
        bird_execution_match(
            record.get("candidate_result", {}),
            record.get("reference_result", {}),
        )
    )

    record["accepted_bird_accuracy"] = (
        record["method_success"]
        and record["bird_execution_accuracy"]
    )

    return record


def choose_pilot_questions(questions):

    selected = {}

    for question in questions:

        selected.setdefault(
            question["db_id"],
            question,
        )

    return [
        selected[key]
        for key in sorted(selected)
    ]


def create_manifest(
    questions,
    methods,
    use_evidence,
):

    source = json.loads(
        DATASET_MANIFEST.read_text()
    )

    manifest = runner.create_manifest(
        DATASET
    )

    database_records = {}

    for db_id in sorted({
        q["db_id"] for q in questions
    }):

        entry = source["databases"][db_id]

        database = Path(entry["path"])

        dictionary = get_dictionary_path(
            database
        )

        actual_hash = runner.file_hash(
            database
        )

        if actual_hash != entry["sha256"]:

            raise ValueError(
                f"Database changed: {db_id}"
            )

        database_records[db_id] = {
            "database_sha256": actual_hash,
            "dictionary_sha256": (
                runner.file_hash(dictionary)
                if dictionary.exists()
                else None
            ),
        }

    manifest.update({
        "benchmark": "BIRD Mini-Dev",
        "dataset_revision": source["revision"],
        "sampling_seed": source["sampling_seed"],
        "evaluation_protocol": (
            "bird_set_comparison_and_strict"
        ),
        "evidence_enabled": use_evidence,
        "question_ids": [
            q["id"] for q in questions
        ],
        "methods": methods,
        "databases": database_records,
    })

    return manifest


def summarize_bird(
    records,
    questions,
    methods,
):

    completed = list(
        runner.completed_records(
            records
        ).values()
    )

    summary = []

    for method in methods:

        group = [
            row for row in completed
            if row["method"] == method
        ]

        n = len(group)

        total = len(questions)

        bird_correct = sum(
            bool(row["bird_execution_accuracy"])
            for row in group
        )

        strict_correct = sum(
            bool(row["strict_execution_accuracy"])
            for row in group
        )

        accepted_correct = sum(
            bool(row["accepted_bird_accuracy"])
            for row in group
        )

        summary.append({
            "method": method,
            "planned_questions": total,
            "completed_questions": n,
            "remaining_questions": total - n,
            "completion_pct": round(
                n / total * 100, 4
            ) if total else 0,
            "bird_correct": bird_correct,
            "strict_correct": strict_correct,
            "accepted_bird_correct": accepted_correct,
            "bird_ex_pct_completed": round(
                bird_correct / n * 100, 4
            ) if n else None,
            "strict_ex_pct_completed": round(
                strict_correct / n * 100, 4
            ) if n else None,
            "accepted_bird_ex_pct_completed": round(
                accepted_correct / n * 100, 4
            ) if n else None,
            "final_bird_ex_pct": round(
                bird_correct / total * 100, 4
            ) if total and n == total else None,
            "average_tokens": round(
                sum(
                    row["total_tokens"]
                    for row in group
                ) / n, 2
            ) if n else None,
            "average_duration_seconds": round(
                sum(
                    row["method_duration_seconds"]
                    for row in group
                ) / n, 6
            ) if n else None,
            "execution_success_count": sum(
                bool(row["execution_success"])
                for row in group
            ),
            "total_tokens_completed": sum(
                row["total_tokens"]
                for row in group
            ),
            "missing_usage_calls": sum(
                row["usage_missing_calls"]
                for row in group
            ),
            "experiment_complete": n == total,
        })

    return summary


def export_bird(
    output,
    records,
    questions,
    methods,
):

    summary = summarize_bird(
        records,
        questions,
        methods,
    )

    runner.atomic_json_write(
        output / "results.json",
        records,
    )

    runner.atomic_json_write(
        output / "summary.json",
        summary,
    )

    runner.write_csv(
        output / "results.csv",
        records,
    )

    runner.write_csv(
        output / "summary.csv",
        summary,
    )

    completed = list(
        runner.completed_records(
            records
        ).values()
    )

    grouped = defaultdict(list)

    for row in completed:

        grouped[
            (
                row["method"],
                row["difficulty"],
            )
        ].append(row)

    difficulty_summary = []

    for (method, difficulty), group in sorted(
        grouped.items()
    ):

        difficulty_summary.append({
            "method": method,
            "difficulty": difficulty,
            "questions": len(group),
            "bird_ex_pct": round(
                sum(
                    row["bird_execution_accuracy"]
                    for row in group
                ) / len(group) * 100,
                4,
            ),
            "strict_ex_pct": round(
                sum(
                    row["strict_execution_accuracy"]
                    for row in group
                ) / len(group) * 100,
                4,
            ),
        })

    runner.atomic_json_write(
        output / "difficulty_summary.json",
        difficulty_summary,
    )

    runner.write_csv(
        output / "difficulty_summary.csv",
        difficulty_summary,
    )

    print("\n========== BIRD SUMMARY ==========")

    for row in summary:

        print(
            row["method"],
            "| Completed:",
            f"{row['completed_questions']}/"
            f"{row['planned_questions']}",
            "| BIRD EX:",
            row["bird_ex_pct_completed"],
            "| Strict EX:",
            row["strict_ex_pct_completed"],
            "| Final EX:",
            row["final_bird_ex_pct"],
        )

    print("\nOutput:", output)


def run_bird_experiment(
    questions,
    methods,
    output,
    token_budget,
    pause_seconds,
    use_evidence=True,
):

    original_database = get_database_path()

    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    runner.validate_manifest(
        output,
        create_manifest(
            questions,
            methods,
            use_evidence,
        ),
    )

    checkpoint = output / "checkpoint.jsonl"

    records = runner.load_records(
        checkpoint
    )

    completed = runner.completed_records(
        records
    )

    pending = [
        (question, method)
        for question in questions
        for method in methods
        if (
            question["id"],
            method,
        ) not in completed
    ]

    session_tokens = 0

    print("\n========== BIRD CONFIG ==========")
    print("Model:", settings.groq_model)
    print("Questions:", len(questions))
    print("Methods:", methods)
    print("Evidence:", use_evidence)
    print("Pending cases:", len(pending))
    print("Session token budget:", token_budget)

    try:

        for index, (question, method) in enumerate(
            pending,
            start=1,
        ):

            if session_tokens >= token_budget:

                print("\nToken budget reached.")

                break

            print(
                f"\n[{index}/{len(pending)}] "
                f"{question['id']} | "
                f"{question['db_id']} | {method}",
                flush=True,
            )

            record = run_bird_case(
                question,
                method,
                use_evidence,
            )

            runner.append_record(
                checkpoint,
                record,
            )

            records.append(record)

            session_tokens += record[
                "total_tokens"
            ]

            print(
                "Status:", record["status"],
                "| BIRD EX:",
                record["bird_execution_accuracy"],
                "| Strict EX:",
                record["strict_execution_accuracy"],
                "| Tokens:", record["total_tokens"],
                "| Session:", session_tokens,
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
            "\nInterrupted. Checkpoint preserved."
        )

    finally:

        export_bird(
            output,
            records,
            questions,
            methods,
        )

        assert (
            get_database_path()
            == original_database
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "evaluation/results/bird_v1"
        ),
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
        "--pilot",
        action="store_true",
    )

    parser.add_argument(
        "--without-evidence",
        action="store_true",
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

        parser.error("--pause must be non-negative")

    questions = runner.load_questions(
        DATASET
    )

    if args.pilot:

        questions = choose_pilot_questions(
            questions
        )

    if args.limit is not None:

        questions = questions[:args.limit]

    use_evidence = not args.without_evidence

    if args.dry_run:

        print("\n========== BIRD DRY RUN ==========")

        print("Model:", settings.groq_model)
        print("Questions:", len(questions))
        print("Methods:", args.methods)
        print("Evidence:", use_evidence)

        print(
            "Databases:",
            len({
                q["db_id"]
                for q in questions
            }),
        )

        print(
            "Planned experiments:",
            len(questions) * len(args.methods),
        )

        for question in questions[:3]:

            print(
                question["id"],
                question["db_id"],
                question["difficulty"],
            )

        print("BIRD DRY RUN: PASSED")

        return

    run_bird_experiment(
        questions,
        args.methods,
        args.output,
        args.token_budget,
        args.pause,
        use_evidence,
    )


if __name__ == "__main__":

    main()
