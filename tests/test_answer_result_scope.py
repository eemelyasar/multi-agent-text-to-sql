import json

import pytest

from backend.agents.answer_agent import (
    AnswerAgent,
    get_result_scope,
    llm,
)


@pytest.mark.parametrize(
    "sql, expected_limit, expected_offset",
    [
        ("SELECT * FROM customers", False, False),
        ("SELECT * FROM customers LIMIT 3", True, False),
        ("SELECT * FROM customers LIMIT 5 OFFSET 2", True, True),
        ("SELECT * FROM customers LIMIT -1 OFFSET 2", True, True),
        ("SELECT * FROM customers LIMIT 2, 5", True, True),
        ("SELECT 'LIMIT 3' AS text", False, False),
        ("SELECT 1 /* LIMIT 3 */", False, False),
        (
            "SELECT * FROM (SELECT * FROM customers LIMIT 3) AS c",
            False,
            False,
        ),
    ],
)
def test_sql_result_scope(
    sql,
    expected_limit,
    expected_offset,
):

    scope = get_result_scope(
        sql,
        {
            "row_count": 3,
            "truncated": False,
        },
    )

    assert scope["scope_known"] is True
    assert scope["sql_has_limit"] is expected_limit
    assert scope["sql_has_offset"] is expected_offset
    assert scope["returned_row_count"] == 3


def test_application_truncation():

    scope = get_result_scope(
        "SELECT * FROM customers",
        {
            "row_count": 200,
            "truncated": True,
        },
    )

    assert scope["sql_has_limit"] is False
    assert scope["application_truncated"] is True
    assert scope["returned_row_count"] == 200


def test_sql_limit_without_application_truncation():

    scope = get_result_scope(
        "SELECT * FROM customers LIMIT 3",
        {
            "row_count": 3,
            "truncated": False,
        },
    )

    assert scope["sql_has_limit"] is True
    assert scope["application_truncated"] is False


def test_limited_result_does_not_prove_completeness():

    scope = get_result_scope(
        "SELECT * FROM customers LIMIT 3",
        {"row_count": 3},
    )

    assert scope["additional_records_may_exist"] is True
    assert scope["total_database_row_count_known"] is False


def test_empty_result_does_not_prove_database_is_empty():

    scope = get_result_scope(
        "SELECT * FROM customers WHERE customer_id = -1",
        {"row_count": 0},
    )

    assert scope["returned_row_count"] == 0
    assert scope["additional_records_may_exist"] is True
    assert scope["total_database_row_count_known"] is False


def test_invalid_sql_has_unknown_scope():

    scope = get_result_scope(
        "SELECT (",
        {"row_count": 0},
    )

    assert scope["scope_known"] is False
    assert scope["sql_has_limit"] is None
    assert scope["sql_has_offset"] is None


def test_answer_receives_structured_scope(monkeypatch):

    captured = {}

    def generate(**kwargs):

        captured.update(
            json.loads(kwargs["user_prompt"])
        )

        return "Top 3 customers"

    monkeypatch.setattr(
        llm,
        "generate",
        generate,
    )

    AnswerAgent().answer(
        question="List the top 3 customers",
        sql="SELECT * FROM customers LIMIT 3",
        query_result={
            "success": True,
            "columns": ["customer_name"],
            "rows": [["A"], ["B"], ["C"]],
            "row_count": 3,
            "truncated": False,
        },
    )

    scope = captured["result_scope"]

    assert scope["sql_has_limit"] is True
    assert scope["application_truncated"] is False
    assert scope["additional_records_may_exist"] is True

    assert captured["query_result"]["rows"] == [
        ["A"], ["B"], ["C"]
    ]
