import sqlite3

import pytest
import sqlglot

from backend.agents.validator import SQLValidatorAgent


def validate_filters(actual, planned):

    tree = sqlglot.parse_one(
        "SELECT * FROM orders WHERE " + actual,
        read="sqlite",
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        planned,
    )


@pytest.mark.parametrize(
    "condition",
    [
        "STRFTIME('%Y', orders.order_date) = '2025'",
        "STRFTIME('%m', orders.order_date) = '02'",
        "STRFTIME('%Y-%m', order_date) = '2025-02'",
        "DATE(order_date) = '2025-02-01'",
        "DATETIME(order_date) >= '2025-01-01'",
    ],
)
def test_supported_date_filters(condition):

    validate_filters(
        condition,
        [condition],
    )


def test_wrong_year_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "STRFTIME('%Y', order_date) = '2026'",
            ["STRFTIME('%Y', order_date) = '2025'"],
        )


def test_wrong_month_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "STRFTIME('%m', order_date) = '03'",
            ["STRFTIME('%m', order_date) = '02'"],
        )


def test_wrong_date_function_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "DATE(order_date) = '2025-02-01'",
            [
                "STRFTIME('%Y', order_date) "
                "= '2025-02-01'"
            ],
        )


def test_date_and_status_filter():

    validate_filters(
        "STRFTIME('%Y', order_date) = '2025' "
        "AND status = 'Completed'",
        [
            "STRFTIME('%Y', order_date) = '2025'",
            "status = 'Completed'",
        ],
    )


def test_missing_date_filter_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "status = 'Completed'",
            [
                "STRFTIME('%Y', order_date) = '2025'",
                "status = 'Completed'",
            ],
        )


def test_unrequested_filter_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "STRFTIME('%Y', order_date) = '2025' "
            "AND status = 'Completed'",
            [
                "STRFTIME('%Y', order_date) = '2025'",
            ],
        )


def test_unsupported_function_rejected():

    with pytest.raises(ValueError):

        validate_filters(
            "unknown_function(order_date) = '2025'",
            [
                "unknown_function(order_date) = '2025'",
            ],
        )


def test_datetime_multiple_arguments_rejected():

    condition = (
        "DATETIME(order_date, '+1 day') "
        "= '2025-02-01'"
    )

    with pytest.raises(ValueError):

        validate_filters(
            condition,
            [condition],
        )


def test_monthly_counts_with_real_sqlite():

    connection = sqlite3.connect(":memory:")

    try:

        connection.execute(
            "CREATE TABLE orders ("
            "order_id INTEGER, "
            "order_date TEXT)"
        )

        connection.executemany(
            "INSERT INTO orders VALUES (?, ?)",
            [
                (1, "2024-12-31"),
                (2, "2025-01-01"),
                (3, "2025-01-31"),
                (4, "2025-02-01"),
                (5, "2025-02-28"),
                (6, "2025-03-01"),
                (7, "2026-01-01"),
            ],
        )

        sql = """
        SELECT
            STRFTIME('%Y-%m', order_date) AS month,
            COUNT(*) AS order_count
        FROM orders
        WHERE STRFTIME('%Y', order_date) = '2025'
        GROUP BY STRFTIME('%Y-%m', order_date)
        ORDER BY month
        """

        tree = sqlglot.parse_one(
            sql,
            read="sqlite",
        )

        SQLValidatorAgent()._validate_filters(
            tree,
            ["STRFTIME('%Y', order_date) = '2025'"],
        )

        rows = connection.execute(
            sql
        ).fetchall()

        assert rows == [
            ("2025-01", 2),
            ("2025-02", 2),
            ("2025-03", 1),
        ]

    finally:

        connection.close()
