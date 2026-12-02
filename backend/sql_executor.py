import sqlite3
import time
from typing import Any

from backend.config import settings
from backend.db import get_database_path
from backend.sql_security import validate_sql


MAX_ROWS = 200
BENCHMARK_MAX_ROWS = 100_000
MAX_CELL_BYTES = 1024 * 1024
MAX_RESULT_BYTES = 10 * 1024 * 1024
QUERY_TIMEOUT_SECONDS = settings.query_timeout_seconds


class SQLExecutionError(Exception):
    """SQL sorgusu çalıştırılırken oluşan hata."""


def execute_sql(
    sql: str,
    *,
    benchmark: bool = False,
) -> dict[str, Any]:
    safe_sql = validate_sql(sql)

    database_path = get_database_path()

    if not database_path.exists():
        raise SQLExecutionError(
            f"Veritabanı bulunamadı: {database_path}"
        )

    connection = None
    start_time = time.perf_counter()

    try:
        connection = sqlite3.connect(
            f"file:{database_path.resolve()}?mode=ro",
            uri=True,
            timeout=5,
        )

        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")

        allowed_actions = {
            sqlite3.SQLITE_SELECT,
            sqlite3.SQLITE_READ,
            sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE,
        }

        blocked_functions = {
            "load_extension",
            "readfile",
            "writefile",
            "eval",
            "fts3_tokenizer",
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
                function_name = (arg2 or arg1 or "").lower()

                if function_name in blocked_functions:
                    return sqlite3.SQLITE_DENY

            return sqlite3.SQLITE_OK

        connection.set_authorizer(authorize)

        connection.setlimit(
            sqlite3.SQLITE_LIMIT_LENGTH,
            MAX_RESULT_BYTES,
        )

        deadline = time.monotonic() + QUERY_TIMEOUT_SECONDS

        def timeout_check():
            if time.monotonic() > deadline:
                return 1
            return 0

        connection.set_progress_handler(
            timeout_check,
            1000,
        )

        cursor = connection.execute(safe_sql)

        columns = [
            description[0]
            for description in cursor.description or []
        ]

        row_limit = (
            BENCHMARK_MAX_ROWS if benchmark else MAX_ROWS
        )

        rows = []
        total_bytes = 0

        for _ in range(row_limit + 1):
            row = cursor.fetchone()

            if row is None:
                break

            for value in row:
                if value is None:
                    cell_bytes = 4

                elif isinstance(value, str):
                    cell_bytes = len(value.encode("utf-8"))

                elif isinstance(value, bytes):
                    cell_bytes = len(value)

                else:
                    cell_bytes = 8

                if cell_bytes > MAX_CELL_BYTES:
                    raise SQLExecutionError(
                        "Tek hucre byte siniri asildi."
                    )

                total_bytes += cell_bytes + 8

                if total_bytes > MAX_RESULT_BYTES:
                    raise SQLExecutionError(
                        "Toplam sonuc byte siniri asildi."
                    )

            rows.append(row)

        truncated = len(rows) > row_limit

        if benchmark and truncated:
            raise SQLExecutionError(
                "Benchmark sonuc siniri asildi. "
                "Eksik sonuc degerlendirmeye alinmayacak."
            )

        rows = rows[:row_limit]

        result_rows = [
            list(row)
            for row in rows
        ]

        elapsed_ms = round(
            (time.perf_counter() - start_time) * 1000,
            2,
        )

        return {
            "success": True,
            "sql": safe_sql,
            "columns": columns,
            "rows": result_rows,
            "row_count": len(result_rows),
            "truncated": truncated,
            "execution_time_ms": elapsed_ms,
        }

    except sqlite3.Error as error:
        raise SQLExecutionError(
            f"SQL çalıştırma hatası: {error}"
        ) from error

    finally:
        if connection is not None:
            connection.close()
