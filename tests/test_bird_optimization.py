import pytest
import sqlglot

from backend.agents.validator import SQLValidatorAgent
from backend.workflow import route_after_validation


def parse(sql):

    return sqlglot.parse_one(
        sql,
        read="sqlite",
    )


def test_calculated_filter_supported():

    tree = parse(
        "SELECT a FROM numbers "
        "WHERE a * 1.0 / b > 0.3"
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        ["numbers.a * 1.0 / numbers.b > 0.3"],
    )


def test_calculated_filter_wrong_threshold():

    tree = parse(
        "SELECT a FROM numbers "
        "WHERE a * 1.0 / b > 0.4"
    )

    with pytest.raises(ValueError):

        SQLValidatorAgent()._validate_filters(
            tree,
            ["numbers.a * 1.0 / numbers.b > 0.3"],
        )


def test_calculated_filter_wrong_column():

    tree = parse(
        "SELECT a FROM numbers "
        "WHERE a * 1.0 / c > 0.3"
    )

    with pytest.raises(ValueError):

        SQLValidatorAgent()._validate_filters(
            tree,
            ["numbers.a * 1.0 / numbers.b > 0.3"],
        )


def test_calculated_filter_or_bypass_rejected():

    tree = parse(
        "SELECT a FROM numbers "
        "WHERE a * 1.0 / b > 0.3 OR 1 = 1"
    )

    with pytest.raises(ValueError):

        SQLValidatorAgent()._validate_filters(
            tree,
            ["numbers.a * 1.0 / numbers.b > 0.3"],
        )


def make_state():

    return {
        "decision": "revise_sql",
        "next_action": "generate",
        "success": False,
        "attempts": 2,
        "validation_attempts": 2,
        "retrieval_attempts": 1,
        "planning_attempts": 1,
        "agent_history": ["orchestrator"],
        "sql_history": [
            "SELECT a FROM numbers",
            "select a from numbers;",
        ],
        "decision_history": [
            {
                "feedback": "Invalid filter",
                "rule_valid": False,
            },
            {
                "feedback": "Invalid filter",
                "rule_valid": False,
            },
        ],
    }


def test_repeated_rejected_sql_replans():

    assert route_after_validation(
        make_state()
    ) == "orchestrator"


def test_changed_sql_can_continue():

    state = make_state()

    state["sql_history"][-1] = (
        "SELECT b FROM numbers"
    )

    assert route_after_validation(
        state
    ) == "generate"


def test_repeated_sql_respects_retry_budget():

    state = make_state()

    state["attempts"] = 100

    assert route_after_validation(
        state
    ) == "failure"


def test_repeated_sql_different_feedback():

    state = make_state()

    state["decision_history"][-1]["feedback"] = (
        "Different error"
    )

    assert route_after_validation(
        state
    ) == "generate"
