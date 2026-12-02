import csv
import json

from pathlib import Path

from backend.db import get_schema
from backend.retrieval.documents import (
    get_dictionary_path,
    schema_to_documents,
)

from evaluation.database_context import use_database


MANIFEST = Path(
    "evaluation/datasets/bird_manifest.json"
)


def normalize(value):

    return str(value or "").strip().casefold()


def read_description_csv(path):

    for encoding in (
        "utf-8-sig",
        "cp1252",
        "latin-1",
    ):

        try:

            with path.open(
                encoding=encoding,
                newline="",
            ) as file:

                return list(csv.DictReader(file))

        except UnicodeDecodeError:

            continue

    raise ValueError(
        f"Cannot decode {path}"
    )


def normalized_row(row):

    return {
        normalize(key): str(value or "").strip()
        for key, value in row.items()
        if key is not None
    }


def create_dictionary(db_id, database_path):

    database_path = Path(database_path)

    description_dir = (
        database_path.parent
        / "database_description"
    )

    files = {
        normalize(path.stem): path
        for path in description_dir.glob("*.csv")
    }

    with use_database(database_path):

        schema = get_schema()

        dictionary = {
            "database_description": (
                f"BIRD database: {db_id}"
            ),
            "tables": {},
            "business_rules": [],
        }

        described_columns = 0
        missing_columns = 0
        total_columns = 0

        for table_name, columns in schema.items():

            description_file = files.get(
                normalize(table_name)
            )

            descriptions = {}

            if description_file:

                for raw_row in read_description_csv(
                    description_file
                ):

                    row = normalized_row(raw_row)

                    column = (
                        row.get("original_column_name")
                        or row.get("original column name")
                        or row.get("column_name")
                        or row.get("column name")
                    )

                    if not column:

                        continue

                    parts = []

                    for field in (
                        "column_name",
                        "column name",
                        "column_description",
                        "column description",
                        "data_format",
                        "data format",
                        "value_description",
                        "value description",
                    ):

                        value = row.get(field, "")

                        if (
                            value
                            and normalize(value)
                            not in ("nan", "none", "null")
                            and value not in parts
                        ):

                            parts.append(value)

                    if parts:

                        descriptions[
                            normalize(column)
                        ] = " | ".join(parts)

            table_entry = {
                "description": (
                    f"Table in BIRD database {db_id}: "
                    f"{table_name}"
                ),
                "columns": {},
            }

            for column in columns:

                total_columns += 1

                name = column["name"]

                description = descriptions.get(
                    normalize(name)
                )

                if description:

                    described_columns += 1

                    table_entry["columns"][name] = (
                        description
                    )

                else:

                    missing_columns += 1

            dictionary["tables"][table_name] = (
                table_entry
            )

        destination = get_dictionary_path()

        destination.write_text(
            json.dumps(
                dictionary,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        documents = schema_to_documents()

        return {
            "db_id": db_id,
            "tables": len(schema),
            "total_columns": total_columns,
            "described_columns": described_columns,
            "missing_columns": missing_columns,
            "documents": len(documents),
            "dictionary_path": str(destination),
        }


def main():

    manifest = json.loads(
        MANIFEST.read_text()
    )

    records = []

    for db_id, info in sorted(
        manifest["databases"].items()
    ):

        record = create_dictionary(
            db_id,
            info["path"],
        )

        records.append(record)

        print(
            f"{db_id:26s} | "
            f"Columns: {record['described_columns']}"
            f"/{record['total_columns']} | "
            f"Documents: {record['documents']}",
            flush=True,
        )

    output = Path(
        "evaluation/datasets/"
        "bird_dictionary_report.json"
    )

    output.write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nDictionaries:", len(records))

    print(
        "Described columns:",
        sum(
            row["described_columns"]
            for row in records
        ),
    )

    print(
        "Missing descriptions:",
        sum(
            row["missing_columns"]
            for row in records
        ),
    )

    print("BIRD DICTIONARIES: CREATED")


if __name__ == "__main__":

    main()
