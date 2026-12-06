import csv
import json
import random
import hashlib

from pathlib import Path
from collections import Counter, defaultdict


from evaluation.database_context import use_database
from turkish_benchmark.runner import execute_reference


def validate_reference(question):

    record = {
        "question_id": question["id"],
        "db_id": question["db_id"],
        "success": False,
        "row_count": None,
        "error_type": None,
        "error": None,
    }

    try:

        with use_database(
            question["database_path"]
        ):

            result = execute_reference(
                question["reference_sql"]
            )

        record["success"] = result["success"]
        record["row_count"] = result["row_count"]

    except Exception as error:

        record["error_type"] = type(error).__name__
        record["error"] = str(error)

    return record



ROOT = Path("data/benchmarks/turkish")

OUTPUT = Path("evaluation/datasets")

SAMPLE_SIZE = 50

SEED = 42


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main():

    manifest = json.loads(
        (ROOT / "manifest.json").read_text()
    )

    source = (
        ROOT / "official" / "data" / "dev.csv"
    )

    with source.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter="\t",
        )

        rows = list(reader)

    required_fields = {
        "db_id",
        "question",
        "hardness",
        "query",
    }

    assert required_fields.issubset(
        reader.fieldnames or []
    )

    print("========== TURSPIDER DATASET ==========")

    print("Total source rows:", len(rows))

    print("Fields:", reader.fieldnames)

    print("\n========== DIFFICULTY DISTRIBUTION ==========")

    for difficulty, count in sorted(
        Counter(
            row["hardness"] for row in rows
        ).items()
    ):

        print(difficulty, ":", count)

    prepared = []

    missing_databases = []

    seen = set()

    duplicate_count = 0

    for index, row in enumerate(rows):

        db_id = row["db_id"].strip().strip('"')

        question = row["question"].strip()

        sql = row["query"].strip().rstrip(";")

        key = (db_id, question, sql)

        if key in seen:

            duplicate_count += 1

            continue

        seen.add(key)

        database = manifest["databases"].get(db_id)

        if not database:

            missing_databases.append(db_id)

            continue

        prepared.append({
            "id": f"turspider_{index:04d}",
            "source_index": index,
            "question": question,
            "reference_sql": sql,
            "db_id": db_id,
            "database_path": database["path"],
            "difficulty": row["hardness"].strip(),
            "language": "tr",
            "category": "turspider",
            "evidence": "",
        })

    print("\nDuplicate rows:", duplicate_count)

    print(
        "Missing database rows:",
        len(missing_databases),
    )

    if missing_databases:

        print(
            "Missing databases:",
            sorted(set(missing_databases)),
        )

    assert not missing_databases

    print("Prepared questions:", len(prepared))

    print(
        "Evaluation databases:",
        len({row["db_id"] for row in prepared}),
    )

    groups = defaultdict(list)

    for row in prepared:

        groups[row["difficulty"]].append(row)

    allocations = {}

    remainders = []

    for difficulty, group in sorted(
        groups.items()
    ):

        ideal = (
            len(group) * SAMPLE_SIZE
            / len(prepared)
        )

        allocations[difficulty] = int(ideal)

        remainders.append((
            ideal - int(ideal),
            difficulty,
        ))

    remaining = SAMPLE_SIZE - sum(
        allocations.values()
    )

    for _, difficulty in sorted(
        remainders,
        key=lambda row: (-row[0], row[1]),
    )[:remaining]:

        allocations[difficulty] += 1

    rng = random.Random(SEED)

    selected = []

    for difficulty in sorted(groups):

        selected.extend(
            rng.sample(
                groups[difficulty],
                allocations[difficulty],
            )
        )

    selected.sort(
        key=lambda row: row["source_index"]
    )

    assert len(selected) == SAMPLE_SIZE

    save_json(
        OUTPUT / "turspider_full.json",
        prepared,
    )

    save_json(
        OUTPUT / "turspider_50.json",
        selected,
    )

    print("\n========== SAMPLE DISTRIBUTION ==========")

    for difficulty, count in sorted(
        Counter(
            row["difficulty"] for row in selected
        ).items()
    ):

        print(difficulty, ":", count)

    print("\n========== REFERENCE VALIDATION ==========")

    records = []

    for index, question in enumerate(
        selected,
        start=1,
    ):

        result = validate_reference(question)

        records.append(result)

        print(
            f"[{index:02d}/{len(selected)}]",
            question["id"],
            question["db_id"],
            "| PASS" if result["success"] else "| FAIL",
            "| Rows:",
            result["row_count"],
            flush=True,
        )

        if not result["success"]:

            print(
                "ERROR:",
                result["error_type"],
                result["error"],
            )

    valid = [
        row for row in records
        if row["success"]
    ]

    invalid = [
        row for row in records
        if not row["success"]
    ]

    save_json(
        OUTPUT / "turspider_validation.json",
        records,
    )

    report = {
        "dataset": "TURSpider",
        "git_revision": manifest["git_revision"],
        "source_rows": len(rows),
        "unique_prepared_rows": len(prepared),
        "excluded_exact_duplicates": duplicate_count,
        "sample_size": len(selected),
        "sampling_seed": SEED,
        "sampling_strategy": "proportional_difficulty",
        "sample_databases": len({
            row["db_id"] for row in selected
        }),
        "valid_references": len(valid),
        "invalid_references": len(invalid),
        "planned_experiments": len(selected) * 4,
        "sample_sha256": hashlib.sha256(
            (OUTPUT / "turspider_50.json").read_bytes()
        ).hexdigest(),
        "source_sha256": hashlib.sha256(
            source.read_bytes()
        ).hexdigest(),
        "license_verified": False,
    }

    save_json(
        OUTPUT / "turspider_manifest.json",
        report,
    )

    print("\n========== TURSPIDER SUMMARY ==========")

    print(json.dumps(
        report,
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

    print("\nTURSPIDER PREPARATION: FINISHED")


if __name__ == "__main__":

    main()
