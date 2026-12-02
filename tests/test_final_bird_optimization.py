import pytest
import sqlglot

from backend.agents.validator import SQLValidatorAgent

from backend.agents.planner import (
    PLANNER_SYSTEM_PROMPT,
)

from backend.agents.sql_generator import (
    SQL_GENERATOR_SYSTEM_PROMPT,
)

from backend.agents.semantic_validator import (
    SEMANTIC_VALIDATOR_SYSTEM_PROMPT,
)


def validate(sql, filters):

    tree = sqlglot.parse_one(
        sql,
        read="sqlite",
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        filters,
    )


def test_is_null():

    validate(
        "SELECT a FROM items WHERE a IS NULL",
        ["items.a IS NULL"],
    )


def test_is_not_null():

    validate(
        "SELECT a FROM items WHERE a IS NOT NULL",
        ["items.a IS NOT NULL"],
    )


def test_null_filter_wrong_operator():

    with pytest.raises(ValueError):

        validate(
            "SELECT a FROM items WHERE a IS NULL",
            ["items.a IS NOT NULL"],
        )


def test_missing_null_filter():

    with pytest.raises(ValueError):

        validate(
            "SELECT a FROM items WHERE b = 1",
            [
                "items.b = 1",
                "items.a IS NOT NULL",
            ],
        )


def test_unrequested_null_filter():

    with pytest.raises(ValueError):

        validate(
            "SELECT a FROM items "
            "WHERE b = 1 AND a IS NOT NULL",
            ["items.b = 1"],
        )


def test_null_with_normal_filter():

    validate(
        "SELECT a FROM items "
        "WHERE b = 1 AND a IS NOT NULL",
        [
            "items.b = 1",
            "items.a IS NOT NULL",
        ],
    )


def test_null_filter_alias():

    validate(
        "SELECT i.a FROM items i "
        "WHERE i.a IS NOT NULL",
        ["items.a IS NOT NULL"],
    )


def test_null_or_bypass():

    with pytest.raises(ValueError):

        validate(
            "SELECT a FROM items "
            "WHERE a IS NOT NULL OR 1 = 1",
            ["items.a IS NOT NULL"],
        )


def test_planner_where_having_distinction():

    assert "HAVING" in PLANNER_SYSTEM_PROMPT

    assert (
        "WHERE ile HAVING"
        in PLANNER_SYSTEM_PROMPT
    )


def test_generator_group_concat_rules():

    assert (
        "GROUP_CONCAT(DISTINCT expression)"
        in SQL_GENERATOR_SYSTEM_PROMPT
    )

    assert (
        "GROUP_CONCAT(DISTINCT expression, separator)"
        in SQL_GENERATOR_SYSTEM_PROMPT
    )


def test_semantic_sqlite_rules():

    assert (
        "GROUP_CONCAT(DISTINCT expression) gecerlidir"
        in SEMANTIC_VALIDATOR_SYSTEM_PROMPT
    )
