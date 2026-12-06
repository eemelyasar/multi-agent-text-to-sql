import pytest

from backend.agents.answer_agent import get_result_scope


def result(row_count=1, truncated=False):
    return {
        "row_count": row_count,
        "truncated": truncated,
    }


def test_exact_count():
    scope = get_result_scope(
        "SELECT COUNT(*) FROM customers",
        result(),
    )

    assert scope["exact_count_within_query_scope"]
    assert scope["complete_scalar_aggregate"]
    assert not scope["additional_records_may_exist"]


def test_filtered_count():
    scope = get_result_scope(
        "SELECT COUNT(*) FROM orders "
        "WHERE status = 'Completed'",
        result(),
    )

    assert scope["exact_count_within_query_scope"]
    assert scope["is_filtered_query"]


@pytest.mark.parametrize(
    "function",
    ["SUM", "AVG", "MIN", "MAX"],
)
def test_scalar_aggregate(function):
    scope = get_result_scope(
        f"SELECT {function}(unit_price) FROM products",
        result(),
    )

    assert scope["complete_scalar_aggregate"]
    assert not scope["additional_records_may_exist"]
    assert not scope["exact_count_within_query_scope"]


def test_complete_listing():
    scope = get_result_scope(
        "SELECT * FROM customers",
        result(5),
    )

    assert not scope["additional_records_may_exist"]


def test_sql_limit():
    scope = get_result_scope(
        "SELECT * FROM customers LIMIT 2",
        result(2),
    )

    assert scope["additional_records_may_exist"]
    assert scope["sql_has_limit"]


def test_sql_offset():
    scope = get_result_scope(
        "SELECT * FROM customers LIMIT 2 OFFSET 1",
        result(2),
    )

    assert scope["additional_records_may_exist"]
    assert scope["sql_has_offset"]


def test_application_truncation():
    scope = get_result_scope(
        "SELECT * FROM customers",
        result(200, True),
    )

    assert scope["additional_records_may_exist"]
    assert scope["application_truncated"]


def test_grouped_count():
    scope = get_result_scope(
        "SELECT city, COUNT(*) FROM customers "
        "GROUP BY city",
        result(3),
    )

    assert scope["is_grouped_query"]
    assert not scope["complete_scalar_aggregate"]


def test_nested_limit():
    scope = get_result_scope(
        "SELECT COUNT(*) FROM "
        "(SELECT * FROM customers LIMIT 2)",
        result(),
    )

    assert scope["nested_row_limit"]
    assert scope["exact_count_within_query_scope"]
    assert not scope["total_database_row_count_known"]


def test_invalid_sql():
    scope = get_result_scope(
        "SELECT (",
        result(),
    )

    assert not scope["scope_known"]
    assert scope["additional_records_may_exist"]


def test_empty_result():
    scope = get_result_scope(
        "SELECT * FROM customers WHERE 1 = 0",
        result(0),
    )

    assert scope["additional_records_may_exist"]
    assert not scope["complete_scalar_aggregate"]
