import pytest

from evaluation.comparator import (
    compare_results,
    exact_match,
)


def result(rows, columns=None, truncated=False):

    return {
        "success": True,
        "columns": columns if columns is not None else ["x"],
        "rows": rows,
        "truncated": truncated,
    }


def test_identical_results():

    assert compare_results(
        result([[5]]),
        result([[5]]),
    )


def test_different_results():

    assert not compare_results(
        result([[5]]),
        result([[4]]),
    )


def test_unordered_rows():

    assert compare_results(
        result([[1], [2]]),
        result([[2], [1]]),
    )


def test_ordered_rows():

    assert not compare_results(
        result([[1], [2]]),
        result([[2], [1]]),
        ordered=True,
    )


def test_duplicate_rows_preserved():

    assert not compare_results(
        result([[1], [1], [2]]),
        result([[1], [2], [2]]),
    )


def test_null_preserved():

    assert compare_results(
        result([[None]]),
        result([[None]]),
    )


def test_null_is_not_zero():

    assert not compare_results(
        result([[None]]),
        result([[0]]),
    )


def test_float_tolerance():

    assert compare_results(
        result([[0.30000000000000004]]),
        result([[0.3]]),
    )


def test_extra_columns_rejected():

    assert not compare_results(
        result([[1, 5]], ["id", "count"]),
        result([[5]], ["count"]),
    )


def test_column_order_preserved():

    assert not compare_results(
        result([[1, 2]], ["a", "b"]),
        result([[2, 1]], ["b", "a"]),
    )


def test_column_aliases_not_required_to_match():

    assert compare_results(
        result([[5]], ["count"]),
        result([[5]], ["COUNT(*)"]),
    )


def test_empty_results():

    assert compare_results(
        result([]),
        result([]),
    )


def test_empty_shape_mismatch():

    assert not compare_results(
        result([], ["a", "b"]),
        result([], ["a"]),
    )


def test_truncated_result_rejected():

    assert not compare_results(
        result([[1]], truncated=True),
        result([[1]]),
    )


def test_failed_query_rejected():

    assert not compare_results(
        {"success": False},
        result([]),
    )


def test_invalid_row_shape():

    assert not compare_results(
        result([[1, 2]]),
        result([[1]]),
    )


def test_exact_match_normalization():

    assert exact_match(
        "select count(*) from customers;",
        "SELECT COUNT(*) FROM customers",
    )


def test_invalid_exact_match():

    assert not exact_match(
        "SELECT (",
        "SELECT (",
    )


def test_distinct_sql_not_exact_match():

    assert not exact_match(
        "SELECT COUNT(*) FROM customers",
        "SELECT COUNT(*) FROM orders",
    )
