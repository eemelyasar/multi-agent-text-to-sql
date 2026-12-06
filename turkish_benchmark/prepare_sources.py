import csv
import json
import sqlite3
import zipfile
import shutil
import subprocess

from pathlib import Path, PurePosixPath
from contextlib import closing


def prepare_sources(root):

    root = Path(root)

    official = root / "official"

    source = official / "data" / "dev.csv"

    if not source.is_file():

        raise FileNotFoundError(
            f"Missing TURSpider CSV: {source}"
        )

    archives = [
        official / "database" / name
        for name in (
            "database_part1.zip",
            "database_part2.zip",
        )
    ]

    for archive in archives:

        if not archive.is_file():

            raise FileNotFoundError(
                f"Missing TURSpider archive: {archive}"
            )

    revision = subprocess.check_output(
        [
            "git", "-C", str(official),
            "rev-parse", "HEAD",
        ],
        text=True,
    ).strip()

    with source.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(
            file,
            delimiter="\t",
        )

        assert {
            "db_id",
            "question",
            "hardness",
            "query",
        }.issubset(reader.fieldnames or [])

        rows = list(reader)

    destination = root / "databases"

    destination.mkdir(
        parents=True,
        exist_ok=True,
    )

    databases = {}

    for archive in archives:

        with zipfile.ZipFile(archive) as z:

            for member in z.infolist():

                name = PurePosixPath(
                    member.filename
                )

                if member.is_dir():
                    continue

                if "__MACOSX" in name.parts:
                    continue

                if name.name.startswith("._"):
                    continue

                if name.suffix.lower() not in {
                    ".sqlite", ".sqlite3", ".db"
                }:
                    continue

                db_id = name.stem

                if db_id in {"", ".", ".."}:

                    raise ValueError(
                        "Invalid database ID"
                    )

                target = (
                    destination / db_id / name.name
                )

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                if (
                    not target.exists()
                    or target.stat().st_size
                    != member.file_size
                ):

                    temp = target.with_suffix(
                        target.suffix + ".part"
                    )

                    with z.open(member) as src:

                        with temp.open("wb") as dst:

                            shutil.copyfileobj(src, dst)

                    temp.replace(target)

                with closing(
                    sqlite3.connect(
                        target.resolve().as_uri()
                        + "?mode=ro",
                        uri=True,
                    )
                ) as conn:

                    tables = conn.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type='table' "
                        "AND name NOT LIKE 'sqlite_%'"
                    ).fetchall()

                databases[db_id] = {
                    "path": str(target),
                    "tables": len(tables),
                    "size_bytes": target.stat().st_size,
                }

    required = {
        row["db_id"].strip().strip('"')
        for row in rows
    }

    missing = required - set(databases)

    if missing:

        raise FileNotFoundError(
            "Missing databases: " + ", ".join(
                sorted(missing)
            )
        )

    manifest = {
        "dataset": "TURSpider",
        "git_revision": revision,
        "evaluation_rows": len(rows),
        "database_count": len(databases),
        "databases": databases,
        "license_verified": False,
    }

    (root / "manifest.json").write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return manifest


def main():

    manifest = prepare_sources(
        Path("data/benchmarks/turkish")
    )

    print("Git revision:", manifest["git_revision"])

    print(
        "Evaluation rows:",
        manifest["evaluation_rows"],
    )

    print(
        "SQLite databases:",
        manifest["database_count"],
    )

    print("TURSPIDER INPUT MANIFEST: PASSED")


if __name__ == "__main__":
    main()
