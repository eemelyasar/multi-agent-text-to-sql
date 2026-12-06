import pytest
import sqlglot

from backend.llm import LLMClient
from backend.llm_errors import LLMInvalidResponseError
from backend.agents.validator import SQLValidatorAgent


def test_recover_once(monkeypatch):

    monkeypatch.setenv(
        "LLM_INVALID_RESPONSE_RECOVERY",
        "1",
    )

    client = LLMClient()
    calls = []

    def mock_generate(**kwargs):

        calls.append(kwargs)

        if len(calls) == 1:
            raise LLMInvalidResponseError()

        return "Recovered response"

    monkeypatch.setattr(
        client,
        "_generate_with_rate_limit_retry",
        mock_generate,
    )

    assert client.generate(
        "System",
        "Question",
    ) == "Recovered response"

    assert len(calls) == 2
    assert calls[1]["user_prompt"] == "Question"


def test_recovery_is_bounded(monkeypatch):

    monkeypatch.setenv(
        "LLM_INVALID_RESPONSE_RECOVERY",
        "1",
    )

    client = LLMClient()
    calls = []

    def mock_generate(**kwargs):

        calls.append(kwargs)

        raise LLMInvalidResponseError()

    monkeypatch.setattr(
        client,
        "_generate_with_rate_limit_retry",
        mock_generate,
    )

    with pytest.raises(LLMInvalidResponseError):
        client.generate("System", "Question")

    assert len(calls) == 2


def test_recovery_disabled_by_default(monkeypatch):

    monkeypatch.delenv(
        "LLM_INVALID_RESPONSE_RECOVERY",
        raising=False,
    )

    client = LLMClient()
    calls = []

    def mock_generate(**kwargs):

        calls.append(kwargs)

        raise LLMInvalidResponseError()

    monkeypatch.setattr(
        client,
        "_generate_with_rate_limit_retry",
        mock_generate,
    )

    with pytest.raises(LLMInvalidResponseError):
        client.generate("System", "Question")

    assert len(calls) == 1


@pytest.mark.parametrize(
    "value",
    ["-1", "-5", "-12.5"],
)
def test_negative_numeric_filter(value):

    tree = sqlglot.parse_one(
        "SELECT customer_id FROM customers "
        f"WHERE customer_id = {value}",
        read="sqlite",
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        [f"customer_id = {value}"],
    )


def test_negative_filter_mismatch():

    tree = sqlglot.parse_one(
        "SELECT customer_id FROM customers "
        "WHERE customer_id = -2",
        read="sqlite",
    )

    with pytest.raises(ValueError):

        SQLValidatorAgent()._validate_filters(
            tree,
            ["customer_id = -1"],
        )


def test_negative_filter_combined_with_text():

    tree = sqlglot.parse_one(
        "SELECT name FROM customers "
        "WHERE customer_id = -1 "
        "AND city = 'İstanbul'",
        read="sqlite",
    )

    SQLValidatorAgent()._validate_filters(
        tree,
        [
            "customer_id = -1",
            "city = 'İstanbul'",
        ],
    )


def test_reject_negative_text():

    tree = sqlglot.parse_one(
        "SELECT name FROM customers "
        "WHERE customer_id = -'abc'",
        read="sqlite",
    )

    with pytest.raises(ValueError):

        SQLValidatorAgent()._validate_filters(
            tree,
            ["customer_id = -'abc'"],
        )
