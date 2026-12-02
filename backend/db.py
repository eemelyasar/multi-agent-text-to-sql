import sqlite3
from pathlib import Path
from typing import Any

from backend.config import settings
from contextlib import closing


def get_database_path() -> Path:
    return settings.database_path


def get_connection() -> sqlite3.Connection:
    database_path = get_database_path()

    if not database_path.exists():
        raise FileNotFoundError(
            f"Veritabanı bulunamadı: {database_path}"
        )

    connection = sqlite3.connect(
        f"file:{database_path.resolve()}?mode=ro",
        uri=True,
        timeout=10,
    )

    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")

    return connection


def get_tables() -> list[str]:
    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
              AND name NOT LIKE 'sqlite_%'
            ORDER BY name
            """
        ).fetchall()

    return [row["name"] for row in rows]


def get_schema() -> dict[str, list[dict[str, Any]]]:
    schema: dict[str, list[dict[str, Any]]] = {}

    with closing(get_connection()) as connection:
        tables = get_tables()

        for table_name in tables:
            escaped_name = table_name.replace('"', '""')

            rows = connection.execute(
                f'PRAGMA table_info("{escaped_name}")'
            ).fetchall()

            schema[table_name] = [
                {
                    "name": row["name"],
                    "type": row["type"],
                    "not_null": bool(row["notnull"]),
                    "primary_key": bool(row["pk"]),
                }
                for row in rows
            ]

    return schema


def get_relationships() -> list[dict[str, Any]]:
    relationships = []

    with closing(get_connection()) as connection:

        tables = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()

        for row in tables:
            table_name = row["name"]

            escaped_name = table_name.replace('"', '""')

            foreign_keys = connection.execute(
                f'PRAGMA foreign_key_list("{escaped_name}")'
            ).fetchall()

            for fk in foreign_keys:
                relationships.append({
                    "from_table": table_name,
                    "from_column": fk["from"],
                    "to_table": fk["table"],
                    "to_column": fk["to"],
                    "relationship_id": fk["id"],
                    "sequence": fk["seq"],
                    "on_update": fk["on_update"],
                    "on_delete": fk["on_delete"],
                })

    return relationships
