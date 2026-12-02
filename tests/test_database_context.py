import sqlite3

import pytest

from backend.db import (
    get_database_path,
    get_schema,
)

from backend.sql_executor import execute_sql

from evaluation.database_context import use_database


def create_database(path):

    with sqlite3.connect(path) as conn:

        conn.execute(
            "CREATE TABLE sample_items "
            "(id INTEGER PRIMARY KEY, name TEXT)"
        )

        conn.execute(
            "INSERT INTO sample_items "
            "VALUES (1, 'Sample')"
        )

    return path


def test_database_context_switch(tmp_path):

    original = get_database_path()

    target = create_database(
        tmp_path / "sample.sqlite"
    )

    with use_database(target):

        assert get_database_path() == target

        assert "sample_items" in get_schema()

        result = execute_sql(
            "SELECT COUNT(*) FROM sample_items",
            benchmark=True,
        )

        assert result["rows"] == [[1]]

    assert get_database_path() == original


def test_database_restored_after_error(tmp_path):

    original = get_database_path()

    target = create_database(
        tmp_path / "sample.sqlite"
    )

    with pytest.raises(RuntimeError):

        with use_database(target):

            raise RuntimeError("Test failure")

    assert get_database_path() == original


def test_missing_database(tmp_path):

    original = get_database_path()

    with pytest.raises(FileNotFoundError):

        with use_database(
            tmp_path / "missing.sqlite"
        ):

            pass

    assert get_database_path() == original


def test_nested_database_contexts(tmp_path):

    original = get_database_path()

    first = create_database(
        tmp_path / "first.sqlite"
    )

    second = create_database(
        tmp_path / "second.sqlite"
    )

    with use_database(first):

        assert get_database_path() == first

        with use_database(second):

            assert get_database_path() == second

        assert get_database_path() == first

    assert get_database_path() == original
