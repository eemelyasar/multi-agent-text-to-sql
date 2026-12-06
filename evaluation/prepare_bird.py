import json
import hashlib
import random
import shutil
import sqlite3
import zipfile

from pathlib import Path, PurePosixPath
from collections import Counter, defaultdict
from huggingface_hub import hf_hub_download

ROOT = Path("data/benchmarks/bird")
RAW = ROOT / "raw"
DATABASES = ROOT / "databases"

OUTPUT = Path("evaluation/datasets")

REPO = "birdsql/bird_mini_dev"

REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"

SOURCE_FILE = "data/mini_dev_sqlite.jsonl"

SAMPLE_SIZE = 250
SEED = 42


def save_json(path, value):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()



# REVISION_V2_SOURCE_PREPARATION

def prepare_source(local_source=None, raw_dir=None):

    raw_dir = Path(raw_dir) if raw_dir is not None else RAW

    raw_dir.mkdir(parents=True, exist_ok=True)

    source = raw_dir / "mini_dev_sqlite.jsonl"

    if local_source is None:

        downloaded = Path(
            hf_hub_download(
                repo_id=REPO,
                filename=SOURCE_FILE,
                repo_type="dataset",
                revision=REVISION,
            )
        )

    else:

        downloaded = Path(local_source)

    if not downloaded.is_file():

        raise FileNotFoundError(
            f"Missing BIRD question source: {downloaded}"
        )

    if downloaded.resolve() != source.resolve():

        shutil.copyfile(downloaded, source)

    return source


def main(local_source=None):
    archive = RAW / "mini_dev_complete.zip"
    if not archive.is_file():
        raise FileNotFoundError(
            f"Missing BIRD database archive: {archive}"
        )

    print("\n========== DOWNLOAD UPDATED DATASET ==========")

    source = prepare_source(local_source)

    questions = [
        json.loads(line)
        for line in source.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    print("Dataset revision:", REVISION)
    print("Total questions:", len(questions))
    print("Fields:", list(questions[0]))

    assert len(questions) >= SAMPLE_SIZE

    for item in questions:

        assert isinstance(item, dict)

        for field in ["db_id", "question", "SQL"]:

            assert isinstance(item.get(field), str), (
                field, list(item)
            )

            assert item[field].strip()


    print("\n========== EXTRACT DATABASES ==========")

    DATABASES.mkdir(
        parents=True,
        exist_ok=True,
    )

    archive = RAW / "mini_dev_complete.zip"

    extracted = []

    with zipfile.ZipFile(archive) as z:

        for item in z.infolist():

            path = PurePosixPath(item.filename)

            if "__MACOSX" in path.parts:

                continue

            if path.name.startswith("._"):

                continue

            if item.is_dir():

                continue

            if "dev_databases" not in path.parts:

                continue

            position = path.parts.index(
                "dev_databases"
            )

            relative = path.parts[position + 1:]

            if not relative:

                continue

            if any(
                part in ("..", ".", "")
                for part in relative
            ):

                raise ValueError(
                    "Unsafe archive path"
                )

            destination = DATABASES.joinpath(
                *relative
            )

            if destination.suffix.lower() not in (
                ".sqlite",
                ".sqlite3",
                ".db",
                ".csv",
                ".json",
                ".txt",
            ):

                continue

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            if (
                not destination.exists()
                or destination.stat().st_size
                != item.file_size
            ):

                temporary = destination.with_suffix(
                    destination.suffix + ".part"
                )

                with z.open(item) as input_file:

                    with temporary.open("wb") as output_file:

                        shutil.copyfileobj(
                            input_file,
                            output_file,
                        )

                temporary.replace(destination)

            extracted.append(str(destination))


    print("Extracted files:", len(extracted))

    print("\n========== SQLITE VERIFICATION ==========")

    database_ids = sorted({
        item["db_id"]
        for item in questions
    })

    database_manifest = {}

    for db_id in database_ids:

        assert Path(db_id).name == db_id

        path = (
            DATABASES
            / db_id
            / f"{db_id}.sqlite"
        )

        assert path.is_file(), (
            f"Database not found: {path}"
        )

        with sqlite3.connect(
            path.resolve().as_uri() + "?mode=ro",
            uri=True,
        ) as connection:

            tables = connection.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                  AND name NOT LIKE 'sqlite_%'
                ORDER BY name
                """
            ).fetchall()

        assert tables

        database_manifest[db_id] = {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
            "table_count": len(tables),
            "tables": [
                row[0] for row in tables
            ],
        }

        print(
            db_id,
            "| Tables:", len(tables),
            "| OK",
        )


    print("\n========== PREPARE QUESTIONS ==========")

    prepared = []

    for index, item in enumerate(questions):

        db_id = item["db_id"]

        prepared.append({
            "id": f"bird_{index:04d}",
            "source_index": index,
            "source_question_id": item.get(
                "question_id",
                index,
            ),
            "question": item["question"],
            "reference_sql": item["SQL"],
            "evidence": item.get("evidence", ""),
            "db_id": db_id,
            "database_path": database_manifest[
                db_id
            ]["path"],
            "difficulty": item.get(
                "difficulty", "unknown"
            ),
            "language": "en",
            "category": "bird",
        })


    print("\n========== STRATIFIED SAMPLING ==========")

    groups = defaultdict(list)

    for item in prepared:

        key = (
            item["db_id"],
            item["difficulty"],
        )

        groups[key].append(item)

    rng = random.Random(SEED)

    allocations = {}

    remainders = []

    for key in sorted(groups):

        ideal = (
            len(groups[key])
            * SAMPLE_SIZE
            / len(prepared)
        )

        allocations[key] = int(ideal)

        remainders.append((
            ideal - int(ideal),
            key,
        ))

    remaining = (
        SAMPLE_SIZE
        - sum(allocations.values())
    )

    for fraction, key in sorted(
        remainders,
        key=lambda item: (-item[0], item[1]),
    )[:remaining]:

        allocations[key] += 1

    sample = []

    for key in sorted(groups):

        selected = rng.sample(
            groups[key],
            allocations[key],
        )

        sample.extend(selected)

    sample.sort(
        key=lambda item: item["source_index"]
    )

    assert len(sample) == SAMPLE_SIZE

    assert len({
        item["id"]
        for item in sample
    }) == SAMPLE_SIZE

    assert {
        item["db_id"]
        for item in sample
    } == set(database_ids)


    save_json(
        OUTPUT / "bird_full.json",
        prepared,
    )

    save_json(
        OUTPUT / "bird_250.json",
        sample,
    )


    print("\n========== DATABASE DISTRIBUTION ==========")

    full_distribution = Counter(
        item["db_id"]
        for item in prepared
    )

    sample_distribution = Counter(
        item["db_id"]
        for item in sample
    )

    for name in database_ids:

        print(
            f"{name:26s} | "
            f"Full: {full_distribution[name]:3d} | "
            f"Sample: {sample_distribution[name]:3d}"
        )


    print("\n========== DIFFICULTY DISTRIBUTION ==========")

    full_difficulty = Counter(
        item["difficulty"]
        for item in prepared
    )

    sample_difficulty = Counter(
        item["difficulty"]
        for item in sample
    )

    for name in sorted(full_difficulty):

        print(
            f"{name:15s} | "
            f"Full: {full_difficulty[name]:3d} | "
            f"Sample: {sample_difficulty[name]:3d}"
        )


    manifest = {
        "repository": REPO,
        "revision": REVISION,
        "source_file": SOURCE_FILE,
        "source_sha256": sha256(source),
        "archive_sha256": sha256(archive),
        "sample_sha256": sha256(
            OUTPUT / "bird_250.json"
        ),
        "full_question_count": len(prepared),
        "sample_question_count": len(sample),
        "database_count": len(database_ids),
        "sampling_seed": SEED,
        "sampling_strategy": (
            "proportional_stratified"
            "_database_and_difficulty"
        ),
        "database_distribution": dict(
            sample_distribution
        ),
        "difficulty_distribution": dict(
            sample_difficulty
        ),
        "databases": database_manifest,
    }

    save_json(
        OUTPUT / "bird_manifest.json",
        manifest,
    )

    print("\n========== PREPARATION SUMMARY ==========")

    print("Full questions:", len(prepared))
    print("Selected questions:", len(sample))
    print("Databases:", len(database_ids))
    print("Methods: 4")
    print("Planned experiments:", len(sample) * 4)
    print("Sampling seed:", SEED)

    print("\nBIRD PREPARATION: PASSED")


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--local-source",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    main(args.local_source)
