import pytest
import sqlglot

from backend.agents.validator import SQLValidatorAgent
from backend.agents.answer_agent import (
    AnswerAgent,
    render_null_result,
    llm,
)


def validate_filter(actual, planned):
    tree = sqlglot.parse_one(
        "SELECT * FROM orders WHERE " + actual,
        read="sqlite",
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        planned,
    )


@pytest.mark.parametrize(
    "actual, planned",
    [
        (
            "order_id IN (1, 2)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (2, 1)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, 1, 2)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (-1, 2)",
            ["orders.order_id IN (2, -1)"],
        ),
        (
            "status IN ('completed', 'pending')",
            ["orders.status IN ('pending', 'completed')"],
        ),
        (
            "order_id IN (1, 2) AND status = 'completed'",
            [
                "orders.order_id IN (1, 2)",
                "orders.status = 'completed'",
            ],
        ),
    ],
)
def test_supported_in_filters(actual, planned):
    validate_filter(actual, planned)


@pytest.mark.parametrize(
    "actual, planned",
    [
        (
            "order_id IN (1)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, 2, 3)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, 3)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN ('1', '2')",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "customer_id IN (1, 2)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id NOT IN (1, 2)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, 2) OR 1 = 1",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (SELECT order_id FROM orders)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, NULL)",
            ["orders.order_id IN (1, 2)"],
        ),
        (
            "order_id IN (1, 2) AND status = 'pending'",
            ["orders.order_id IN (1, 2)"],
        ),
    ],
)
def test_invalid_in_filters(actual, planned):
    with pytest.raises(ValueError):
        validate_filter(actual, planned)


def test_null_is_distinct_from_zero():
    result = {
        "success": True,
        "columns": ["id", "discount"],
        "rows": [[1, None], [2, 0]],
        "row_count": 2,
    }

    answer = render_null_result(result)

    assert "| 1 | NULL |" in answer
    assert "| 2 | 0 |" in answer
    assert "| 1 | 0 |" not in answer


def test_null_answer_does_not_require_llm(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "NULL rendering must not call the LLM"
        )

    monkeypatch.setattr(llm, "generate", forbidden)

    result = {
        "success": True,
        "columns": ["product", "discount"],
        "rows": [["Kulaklık", None], ["Telefon", 0.0]],
        "row_count": 2,
    }

    answer = AnswerAgent().answer(
        "Ürünlerin indirim oranlarını listele.",
        "SELECT product, discount FROM items",
        result,
    )

    assert "| Kulaklık | NULL |" in answer
    assert "| Telefon | 0.0 |" in answer


def test_null_duplicate_columns_preserved():
    result = {
        "success": True,
        "columns": ["x", "x"],
        "rows": [[None, 0]],
    }

    answer = render_null_result(result)

    assert "| x | x |" in answer
    assert "| NULL | 0 |" in answer


def test_normal_result_uses_existing_answer_path():
    assert render_null_result({
        "columns": ["x"],
        "rows": [[0], [1]],
    }) is None


def test_empty_result_uses_existing_answer_path():
    assert render_null_result({
        "columns": ["x"],
        "rows": [],
    }) is None


def test_null_preview_is_bounded():
    result = {
        "columns": ["id", "value"],
        "rows": [[i, None] for i in range(30)],
        "truncated": False,
    }

    answer = render_null_result(result)

    assert "Partial result preview" in answer
    assert "| 19 | NULL |" in answer
    assert "| 20 | NULL |" not in answer
