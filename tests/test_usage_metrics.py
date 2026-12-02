from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import httpx
import pytest

from groq import RateLimitError

from backend.llm import LLMClient

from backend.llm_errors import (
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMRateLimitError,
)

from backend.usage_metrics import (
    usage_scope,
    get_current_usage,
    record_llm_call,
)


def make_usage(
    prompt=100,
    completion=25,
    total=125,
):

    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )


def make_client(create):

    client = LLMClient.__new__(LLMClient)

    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=create
            )
        )
    )

    return client


def make_response(
    content="SELECT 1;",
    usage=None,
):

    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                )
            )
        ],
        usage=usage,
    )


def test_initial_metrics_are_zero():

    with usage_scope() as metrics:

        assert all(
            value == 0
            for key, value in metrics.to_dict().items()
            if key != "agents"
        )


def test_single_call_usage():

    with usage_scope() as metrics:

        record_llm_call(
            success=True,
            duration_seconds=0.5,
            usage=make_usage(),
        )

        assert metrics.prompt_tokens == 100
        assert metrics.completion_tokens == 25
        assert metrics.total_tokens == 125
        assert metrics.llm_calls == 1
        assert metrics.successful_calls == 1
        assert metrics.failed_calls == 0
        assert metrics.usage_available_calls == 1
        assert metrics.llm_duration_seconds == 0.5


def test_multiple_calls_accumulate():

    with usage_scope() as metrics:

        for _ in range(3):

            record_llm_call(
                success=True,
                duration_seconds=0.2,
                usage=make_usage(),
            )

        assert metrics.prompt_tokens == 300
        assert metrics.completion_tokens == 75
        assert metrics.total_tokens == 375
        assert metrics.llm_calls == 3

        assert (
            metrics.to_dict()["llm_duration_seconds"]
            == 0.6
        )


def test_failed_call_without_usage():

    with usage_scope() as metrics:

        record_llm_call(
            success=False,
            duration_seconds=0.1,
        )

        assert metrics.llm_calls == 1
        assert metrics.failed_calls == 1
        assert metrics.successful_calls == 0
        assert metrics.usage_missing_calls == 1
        assert metrics.total_tokens == 0


def test_failed_call_with_usage():

    with usage_scope() as metrics:

        record_llm_call(
            success=False,
            duration_seconds=0.1,
            usage=make_usage(),
        )

        assert metrics.failed_calls == 1
        assert metrics.total_tokens == 125
        assert metrics.usage_available_calls == 1


@pytest.mark.parametrize(
    "invalid_value",
    [None, -1, True, 1.5, "100"],
)
def test_invalid_token_values(invalid_value):

    with usage_scope() as metrics:

        record_llm_call(
            success=True,
            duration_seconds=0.1,
            usage=make_usage(
                prompt=invalid_value,
            ),
        )

        assert metrics.llm_calls == 1
        assert metrics.usage_missing_calls == 1
        assert metrics.usage_available_calls == 0
        assert metrics.total_tokens == 0


def test_scope_resets_after_completion():

    with usage_scope() as metrics:

        assert get_current_usage() is metrics

    assert get_current_usage() is None


def test_scope_resets_after_exception():

    with pytest.raises(RuntimeError):

        with usage_scope():

            raise RuntimeError("Synthetic failure")

    assert get_current_usage() is None


def test_sequential_queries_are_isolated():

    with usage_scope() as first:

        record_llm_call(
            success=True,
            duration_seconds=0.1,
            usage=make_usage(),
        )

    with usage_scope() as second:

        assert second.total_tokens == 0
        assert second.llm_calls == 0

    assert first.total_tokens == 125


def test_nested_scopes_are_isolated():

    with usage_scope() as outer:

        record_llm_call(
            success=True,
            duration_seconds=0.1,
            usage=make_usage(),
        )

        with usage_scope() as inner:

            record_llm_call(
                success=True,
                duration_seconds=0.1,
                usage=make_usage(200, 50, 250),
            )

            assert inner.total_tokens == 250

        assert get_current_usage() is outer
        assert outer.total_tokens == 125


def test_parallel_queries_are_isolated():

    barrier = Barrier(2)

    def run_query(tokens):

        with usage_scope() as metrics:

            record_llm_call(
                success=True,
                duration_seconds=0.1,
                usage=make_usage(
                    tokens,
                    25,
                    tokens + 25,
                ),
            )

            barrier.wait(timeout=5)

            return metrics.to_dict()

    with ThreadPoolExecutor(max_workers=2) as executor:

        first = executor.submit(run_query, 100)
        second = executor.submit(run_query, 300)

        assert first.result()["total_tokens"] == 125
        assert second.result()["total_tokens"] == 325


def test_call_without_scope():

    record_llm_call(
        success=True,
        duration_seconds=0.1,
        usage=make_usage(),
    )

    assert get_current_usage() is None


def test_llm_client_records_successful_call():

    client = make_client(
        lambda **kwargs: make_response(
            usage=make_usage(),
        )
    )

    with usage_scope() as metrics:

        result = client.generate(
            "System",
            "Question",
        )

        assert result == "SELECT 1;"
        assert metrics.llm_calls == 1
        assert metrics.successful_calls == 1
        assert metrics.total_tokens == 125
        assert metrics.llm_duration_seconds >= 0


def test_llm_client_records_missing_usage():

    client = make_client(
        lambda **kwargs: make_response()
    )

    with usage_scope() as metrics:

        client.generate("System", "Question")

        assert metrics.successful_calls == 1
        assert metrics.usage_missing_calls == 1


def test_llm_client_records_invalid_response():

    client = make_client(
        lambda **kwargs: make_response(
            content="   ",
            usage=make_usage(),
        )
    )

    with usage_scope() as metrics:

        with pytest.raises(LLMInvalidResponseError):

            client.generate("System", "Question")

        assert metrics.llm_calls == 1
        assert metrics.failed_calls == 1
        assert metrics.total_tokens == 125


def test_llm_client_records_rate_limit(monkeypatch):

    from dataclasses import replace
    import importlib

    module = importlib.import_module("backend.llm")

    monkeypatch.setattr(
        module,
        "settings",
        replace(module.settings, llm_rate_limit_retries=0),
    )


    def fail(**kwargs):

        request = httpx.Request(
            "POST",
            "https://example.com/test",
        )

        response = httpx.Response(
            429,
            request=request,
        )

        raise RateLimitError(
            "Synthetic rate limit",
            response=response,
            body=None,
        )

    client = make_client(fail)

    with usage_scope() as metrics:

        with pytest.raises(LLMRateLimitError):

            client.generate("System", "Question")

        assert metrics.llm_calls == 1
        assert metrics.failed_calls == 1
        assert metrics.usage_missing_calls == 1


def test_missing_configuration_is_not_a_call():

    client = LLMClient.__new__(LLMClient)
    client.client = None

    with usage_scope() as metrics:

        with pytest.raises(LLMConfigurationError):

            client.generate("System", "Question")

        assert metrics.llm_calls == 0
        assert metrics.total_tokens == 0
