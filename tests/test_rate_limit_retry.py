import importlib

from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from groq import RateLimitError

from backend.llm import LLMClient

from backend.llm_errors import (
    LLMRateLimitError,
    LLMAuthenticationError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMConfigurationError,
    LLMInvalidResponseError,
)

from backend.usage_metrics import (
    usage_scope,
    agent_scope,
)


module = importlib.import_module("backend.llm")


@pytest.fixture
def retry_setup(monkeypatch):

    waits = []

    monkeypatch.setattr(
        module,
        "settings",
        replace(
            module.settings,
            llm_rate_limit_retries=2,
            llm_rate_limit_wait_seconds=60,
            llm_rate_limit_max_wait_seconds=120,
        ),
    )

    monkeypatch.setattr(
        module,
        "sleep",
        lambda seconds: waits.append(seconds),
    )

    client = LLMClient.__new__(LLMClient)
    client.client = None

    return client, waits


def attach_outcomes(client, monkeypatch, outcomes):

    calls = []

    def generate_once(**kwargs):

        calls.append(kwargs)

        outcome = outcomes[len(calls) - 1]

        if isinstance(outcome, Exception):

            raise outcome

        return outcome

    monkeypatch.setattr(
        client,
        "_generate_once",
        generate_once,
    )

    return calls


def test_success_does_not_retry(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        ["SELECT 1;"],
    )

    assert client.generate("System", "User") == "SELECT 1;"

    assert len(calls) == 1
    assert waits == []


def test_first_retry_succeeds(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        [
            LLMRateLimitError(),
            "SELECT 1;",
        ],
    )

    assert client.generate("System", "User") == "SELECT 1;"

    assert len(calls) == 2
    assert waits == [60]


def test_second_retry_succeeds(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        [
            LLMRateLimitError(),
            LLMRateLimitError(),
            "SELECT 1;",
        ],
    )

    assert client.generate("System", "User") == "SELECT 1;"

    assert len(calls) == 3
    assert waits == [60, 120]


def test_retry_limit_is_enforced(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        [
            LLMRateLimitError(),
            LLMRateLimitError(),
            LLMRateLimitError(),
        ],
    )

    with pytest.raises(LLMRateLimitError):

        client.generate("System", "User")

    assert len(calls) == 3
    assert waits == [60, 120]


def test_retry_can_be_disabled(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    monkeypatch.setattr(
        module,
        "settings",
        replace(
            module.settings,
            llm_rate_limit_retries=0,
        ),
    )

    calls = attach_outcomes(
        client,
        monkeypatch,
        [LLMRateLimitError()],
    )

    with pytest.raises(LLMRateLimitError):

        client.generate("System", "User")

    assert len(calls) == 1
    assert waits == []


@pytest.mark.parametrize(
    "error_type",
    [
        LLMAuthenticationError,
        LLMTimeoutError,
        LLMConnectionError,
        LLMConfigurationError,
        LLMInvalidResponseError,
    ],
)
def test_other_errors_are_not_retried(
    retry_setup,
    monkeypatch,
    error_type,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        [error_type()],
    )

    with pytest.raises(error_type):

        client.generate("System", "User")

    assert len(calls) == 1
    assert waits == []


def test_maximum_wait_is_enforced(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    monkeypatch.setattr(
        module,
        "settings",
        replace(
            module.settings,
            llm_rate_limit_max_wait_seconds=90,
        ),
    )

    attach_outcomes(
        client,
        monkeypatch,
        [
            LLMRateLimitError(),
            LLMRateLimitError(),
            "SELECT 1;",
        ],
    )

    client.generate("System", "User")

    assert waits == [60, 90]


def test_retry_preserves_original_prompt(
    retry_setup,
    monkeypatch,
):

    client, waits = retry_setup

    calls = attach_outcomes(
        client,
        monkeypatch,
        [
            LLMRateLimitError(),
            "SELECT 1;",
        ],
    )

    client.generate(
        "Original system",
        "Original question",
        temperature=0.0,
    )

    assert calls[0] == calls[1]


def test_retry_metrics_are_preserved(retry_setup):

    client, waits = retry_setup

    calls = []

    def create(**kwargs):

        calls.append(kwargs)

        if len(calls) == 1:

            raise RateLimitError(
                "Synthetic rate limit",
                response=httpx.Response(
                    429,
                    request=httpx.Request(
                        "POST",
                        "https://example.com/test",
                    ),
                ),
                body=None,
            )

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="SELECT 1;"
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=25,
                total_tokens=125,
            ),
        )

    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create
            )
        )
    )

    with usage_scope() as metrics:

        with agent_scope("generate"):

            result = client.generate(
                "System",
                "User",
            )

        assert result == "SELECT 1;"

        assert metrics.llm_calls == 2
        assert metrics.successful_calls == 1
        assert metrics.failed_calls == 1

        assert metrics.total_tokens == 125

        assert metrics.usage_available_calls == 1
        assert metrics.usage_missing_calls == 1

        agent = metrics.agents["generate"]

        assert agent.executions == 1
        assert agent.llm_calls == 2
        assert agent.failed_calls == 1
        assert agent.successful_calls == 1

        assert waits == [60]
