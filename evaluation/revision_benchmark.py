import argparse
import json
import time

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from backend.config import settings
from backend.db import get_database_path

from backend.retrieval.documents import (
    get_dictionary_path,
)

from evaluation import runner
from evaluation import bird_runner
from evaluation.methods import METHODS

from turkish_benchmark import runner as turkish_runner


ROOT = Path("evaluation/datasets")

DATASETS = {
    ("bird", "pilot"):
        ROOT / "bird_revision_pilot.json",

    ("bird", "final"):
        ROOT / "bird_final_250.json",

    ("turspider", "pilot"):
        ROOT / "turspider_revision_pilot.json",

    ("turspider", "final"):
        ROOT / "turspider_50.json",
}


def get_questions(dataset, phase):

    path = DATASETS[(dataset, phase)]

    questions = runner.load_questions(path)

    expected = {
        ("bird", "pilot"): 2,
        ("bird", "final"): 250,
        ("turspider", "pilot"): 1,
        ("turspider", "final"): 50,
    }

    assert len(questions) == expected[
        (dataset, phase)
    ]

    if phase == "pilot":

        final = runner.load_questions(
            DATASETS[(dataset, "final")]
        )

        assert not (
            {q["id"] for q in questions}
            & {q["id"] for q in final}
        )

    return path, questions


def build_manifest(
    dataset,
    phase,
    path,
    questions,
):

    manifest = runner.create_manifest(path)

    if dataset == "bird":

        source = json.loads(
            (
                ROOT / "bird_manifest.json"
            ).read_text()
        )

        protocol = (
            "BIRD set equality plus strict accuracy"
        )

        revision = source["revision"]

        seed = source["sampling_seed"]

        evidence = True

    else:

        source = json.loads(
            (
                ROOT / "turspider_manifest.json"
            ).read_text()
        )

        protocol = (
            "TURSpider ordered exact row equality"
        )

        revision = source["git_revision"]

        seed = source["sampling_seed"]

        evidence = False

    databases = {}

    for question in questions:

        db_id = question["db_id"]

        if db_id in databases:
            continue

        db = Path(question["database_path"])

        assert db.is_file(), str(db)

        digest = runner.file_hash(db)

        dictionary = get_dictionary_path(db)

        if dataset == "bird":

            assert digest == source[
                "databases"
            ][db_id]["sha256"]

        databases[db_id] = {
            "path": str(db),
            "sha256": digest,
            "dictionary_sha256": (
                runner.file_hash(dictionary)
                if dictionary.exists()
                else None
            ),
        }

    manifest.update({
        "revision_name": "revision_v2",
        "benchmark": dataset,
        "phase": phase,
        "dataset_revision": revision,
        "sampling_seed": seed,
        "evaluation_protocol": protocol,
        "methods": list(METHODS),
        "question_ids": [
            q["id"] for q in questions
        ],
        "planned_experiments": (
            len(questions) * len(METHODS)
        ),
        "evidence_enabled": evidence,
        "databases": databases,
        "turkish_source_hashes": {
            str(file): runner.file_hash(file)
            for file in sorted(
                Path(
                    "turkish_benchmark"
                ).rglob("*.py")
            )
        },
        "dependency_lock_sha256": (
            runner.file_hash(
                "requirements-lock.txt"
            )
        ),
    })

    return manifest


def pending_cases(questions, records):

    completed = runner.completed_records(
        records
    )

    return [
        (question, method)
        for question in questions
        for method in METHODS
        if (
            question["id"], method
        ) not in completed
    ]


def accuracy_field(dataset):

    if dataset == "bird":

        return "bird_execution_accuracy"

    return "turspider_execution_accuracy"


def accepted_field(dataset):

    if dataset == "bird":

        return "accepted_bird_accuracy"

    return "accepted_turspider_accuracy"


def classify_record(record):

    status = record.get("status")

    if status != "completed":

        return (
            record.get("error_type")
            or status
            or "unknown"
        )

    if not record.get("method_success"):

        decision = record.get(
            "decision_history", []
        )

        if decision and not decision[-1].get(
            "rule_valid", True
        ):

            return "RULE_VALIDATION_REJECTION"

        if record.get("stop_reason") == (
            "react_generation_failed"
        ):

            return "REACT_BUDGET_OR_ACTION_FAILURE"

        if not record.get("execution_success"):

            return "SQL_EXECUTION_OR_SECURITY_FAILURE"

        return "METHOD_OR_SEMANTIC_REJECTION"

    return None


def execute_case(dataset, question, method):

    if dataset == "bird":

        result = bird_runner.run_bird_case(
            question,
            method,
            use_evidence=True,
        )

    else:

        result = turkish_runner.run_case(
            question,
            method,
        )

    result["benchmark"] = dataset

    result["revision"] = "revision_v2"

    result["failure_category"] = (
        classify_record(result)
    )

    if (
        result.get("status") == "completed"
        and not result.get(
            accuracy_field(dataset)
        )
        and not result["failure_category"]
    ):

        result["failure_category"] = (
            "RESULT_MISMATCH"
        )

    return result


def summarize(dataset, questions, records):

    completed = list(
        runner.completed_records(records).values()
    )

    field = accuracy_field(dataset)

    accepted = accepted_field(dataset)

    summaries = []

    for method in METHODS:

        group = [
            row for row in completed
            if row["method"] == method
        ]

        all_attempts = [
            row for row in records
            if row["method"] == method
        ]

        count = len(group)

        total = len(questions)

        correct = sum(
            bool(row.get(field))
            for row in group
        )

        approved_correct = sum(
            bool(row.get(accepted))
            for row in group
        )

        durations = [
            row.get(
                "method_duration_seconds", 0
            )
            for row in group
        ]

        tokens = [
            row.get("total_tokens", 0)
            for row in group
        ]

        summaries.append({
            "method": method,
            "planned": total,
            "completed": count,
            "remaining": total - count,

            "execution_success_count": sum(
                bool(
                    row.get("execution_success")
                )
                for row in group
            ),

            "correct": correct,

            "accepted_correct": approved_correct,

            "partial_accuracy_pct": (
                round(
                    correct / count * 100, 4
                )
                if count else None
            ),

            "accepted_accuracy_pct": (
                round(
                    approved_correct / count
                    * 100, 4
                )
                if count else None
            ),

            "final_accuracy_pct": (
                round(
                    correct / total * 100, 4
                )
                if total and count == total
                else None
            ),

            "average_duration_seconds": (
                round(mean(durations), 6)
                if durations else None
            ),

            "median_duration_seconds": (
                round(median(durations), 6)
                if durations else None
            ),

            "average_tokens": (
                round(mean(tokens), 2)
                if tokens else None
            ),

            "total_tokens_completed": sum(
                tokens
            ),

            "total_tokens_all_attempts": sum(
                row.get("total_tokens", 0)
                for row in all_attempts
            ),

            "total_llm_calls": sum(
                row.get("llm_calls", 0)
                for row in all_attempts
            ),

            "missing_usage_calls": sum(
                row.get(
                    "usage_missing_calls", 0
                )
                for row in all_attempts
            ),

            "attempt_status_counts": dict(
                Counter(
                    row.get("status")
                    for row in all_attempts
                )
            ),

            "experiment_complete": (
                count == total
            ),
        })

    return summaries


def export_results(
    dataset,
    phase,
    output,
    questions,
    records,
):

    summary = summarize(
        dataset,
        questions,
        records,
    )

    completed = list(
        runner.completed_records(records).values()
    )

    field = accuracy_field(dataset)

    groups = defaultdict(list)

    for row in completed:

        groups[
            row["method"],
            row.get("difficulty", "unknown"),
        ].append(row)

    difficulty = []

    for (method, level), group in sorted(
        groups.items()
    ):

        difficulty.append({
            "method": method,
            "difficulty": level,
            "completed": len(group),
            "correct": sum(
                bool(row.get(field))
                for row in group
            ),
            "partial_accuracy_pct": round(
                100 * sum(
                    bool(row.get(field))
                    for row in group
                ) / len(group),
                4,
            ),
        })

    errors = [
        {
            "question_id": row["question_id"],
            "method": row["method"],
            "db_id": row.get("db_id"),
            "difficulty": row.get("difficulty"),
            "status": row.get("status"),
            "failure_category": row.get(
                "failure_category"
            ),
            "error_type": row.get("error_type"),
            "error": row.get("error"),
            "candidate_sql": row.get(
                "candidate_sql"
            ),
            "reference_sql": row.get(
                "reference_sql"
            ),
        }
        for row in records
        if row.get("failure_category")
    ]

    progress = {
        "dataset": dataset,
        "phase": phase,
        "planned": (
            len(questions) * len(METHODS)
        ),
        "completed": len(completed),
        "pending": (
            len(questions) * len(METHODS)
            - len(completed)
        ),
        "attempt_records": len(records),
        "known_tokens_all_attempts": sum(
            row.get("total_tokens", 0)
            for row in records
        ),
        "missing_usage_calls": sum(
            row.get("usage_missing_calls", 0)
            for row in records
        ),
        "complete": (
            len(completed)
            == len(questions) * len(METHODS)
        ),
        "status_counts": dict(
            Counter(
                row.get("status")
                for row in records
            )
        ),
    }

    for name, value in [
        ("results", records),
        ("summary", summary),
        ("difficulty_summary", difficulty),
        ("error_analysis", errors),
        ("progress", progress),
    ]:

        runner.atomic_json_write(
            output / f"{name}.json",
            value,
        )

        if isinstance(value, list):

            runner.write_csv(
                output / f"{name}.csv",
                value,
            )

    print("\n========== EXPERIMENT PROGRESS ==========")

    print(json.dumps(
        progress,
        ensure_ascii=False,
        indent=2,
    ))

    return progress


def run(
    dataset,
    phase,
    token_budget,
    pause,
    dry_run=False,
):

    path, questions = get_questions(
        dataset, phase
    )

    manifest = build_manifest(
        dataset,
        phase,
        path,
        questions,
    )

    output = Path(
        f"runs/{dataset}_{phase}"
    )

    if dry_run:

        print("Dataset:", dataset)
        print("Phase:", phase)
        print("Model:", settings.groq_model)

        print(
            "Planned:",
            manifest["planned_experiments"],
        )

        print("Database hashes: VERIFIED")

        return

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    runner.validate_manifest(
        output,
        manifest,
    )

    checkpoint = output / "checkpoint.jsonl"

    records = runner.load_records(checkpoint)

    valid_keys = {
        (q["id"], method)
        for q in questions
        for method in METHODS
    }

    assert all(
        runner.record_key(row) in valid_keys
        for row in records
    ), "Unexpected checkpoint entries"

    pending = pending_cases(
        questions,
        records,
    )

    original_db = get_database_path()

    session_tokens = 0

    print("\n========== LIVE CONFIG ==========")

    print("Dataset:", dataset)
    print("Phase:", phase)
    print("Model:", settings.groq_model)
    print("Pending experiments:", len(pending))
    print("Session token budget:", token_budget)

    try:

        for index, (question, method) in enumerate(
            pending, 1
        ):

            if session_tokens >= token_budget:

                print("Session budget reached.")

                break

            print(
                f"\n[{index}/{len(pending)}]",
                question["id"],
                method,
                flush=True,
            )

            record = execute_case(
                dataset,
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

            print(
                "Status:",
                record["status"],
                "| EX:",
                record.get(
                    accuracy_field(dataset)
                ),
                "| Tokens:",
                record.get("total_tokens", 0),
                "| Error:",
                record.get("error_type"),
                flush=True,
            )

            export_results(
                dataset,
                phase,
                output,
                questions,
                records,
            )

            if record["status"] != "completed":

                print(
                    "Experiment paused:",
                    record.get("error_type"),
                )

                break

            if (
                index < len(pending)
                and session_tokens < token_budget
                and pause > 0
            ):

                time.sleep(pause)

    except KeyboardInterrupt:

        print(
            "Interrupted. Saved checkpoint retained."
        )

    finally:

        assert (
            get_database_path() == original_db
        )

        return_progress = export_results(
            dataset,
            phase,
            output,
            questions,
            records,
        )

    return return_progress


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["bird", "turspider"],
        required=True,
    )

    parser.add_argument(
        "--phase",
        choices=["pilot", "final"],
        required=True,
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

    if args.token_budget <= 0:

        parser.error(
            "Token budget must be positive."
        )

    if args.pause < 0:

        parser.error(
            "Pause must be non-negative."
        )

    run(
        args.dataset,
        args.phase,
        args.token_budget,
        args.pause,
        args.dry_run,
    )


if __name__ == "__main__":

    main()
