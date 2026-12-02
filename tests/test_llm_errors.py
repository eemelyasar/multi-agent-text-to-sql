from types import SimpleNamespace

import httpx
import pytest

from groq import (
    APIStatusError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from backend.llm import LLMClient, map_provider_error

from backend.llm_errors import (
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMProviderError,
    LLMServiceUnavailableError,
    LLMInvalidResponseError,
)


def make_request():

    return httpx.Request(
        "POST",
        "https://example.com/test",
    )


def make_status_error(error_class, status):

    response = httpx.Response(
        status,
        request=make_request(),
    )

    return error_class(
        "Synthetic provider error",
        response=response,
        body=None,
    )


@pytest.mark.parametrize(
    "error_class,status,expected",
    [
        (AuthenticationError, 401, LLMAuthenticationError),
        (PermissionDeniedError, 403, LLMAuthenticationError),
        (RateLimitError, 429, LLMRateLimitError),
        (APIStatusError, 400, LLMProviderError),
        (APIStatusError, 404, LLMProviderError),
        (APIStatusError, 408, LLMTimeoutError),
        (APIStatusError, 500, LLMServiceUnavailableError),
        (APIStatusError, 502, LLMServiceUnavailableError),
        (APIStatusError, 503, LLMServiceUnavailableError),
        (APIStatusError, 504, LLMTimeoutError),
    ],
)
def test_provider_status_mapping(
    error_class,
    status,
    expected,
):

    error = make_status_error(
        error_class,
        status,
    )

    assert isinstance(
        map_provider_error(error),
        expected,
    )


def test_connection_error_mapping():

    error = APIConnectionError(
        request=make_request(),
    )

    assert isinstance(
        map_provider_error(error),
        LLMConnectionError,
    )


def test_timeout_error_mapping():

    error = APITimeoutError(
        request=make_request(),
    )

    assert isinstance(
        map_provider_error(error),
        LLMTimeoutError,
    )


def test_unknown_error_mapping():

    assert isinstance(
        map_provider_error(
            RuntimeError("Unknown error")
        ),
        LLMProviderError,
    )


@pytest.fixture
def client():

    instance = LLMClient.__new__(LLMClient)
    instance.client = None

    return instance


def attach_response(client, response):

    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: response
            )
        )
    )


def test_missing_client_configuration(client):

    assert client.is_available is False

    with pytest.raises(LLMConfigurationError):

        client.generate(
            "System prompt",
            "User prompt",
        )


def test_valid_response(client):

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="  SELECT 1;  "
                )
            )
        ]
    )

    attach_response(client, response)

    assert client.is_available is True

    assert client.generate(
        "System prompt",
        "User prompt",
    ) == "SELECT 1;"


@pytest.mark.parametrize(
    "content",
    [None, "", "   ", 123, []],
)
def test_invalid_response_content(
    client,
    content,
):

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=content
                )
            )
        ]
    )

    attach_response(client, response)

    with pytest.raises(LLMInvalidResponseError):

        client.generate(
            "System prompt",
            "User prompt",
        )


@pytest.mark.parametrize(
    "response",
    [
        None,
        SimpleNamespace(),
        SimpleNamespace(choices=[]),
        SimpleNamespace(choices=None),
    ],
)
def test_invalid_response_structure(
    client,
    response,
):

    attach_response(client, response)

    with pytest.raises(LLMInvalidResponseError):

        client.generate(
            "System prompt",
            "User prompt",
        )


def test_generate_maps_rate_limit_error(client, monkeypatch):

    from dataclasses import replace
    import importlib

    module = importlib.import_module("backend.llm")

    monkeypatch.setattr(
        module,
        "settings",
        replace(module.settings, llm_rate_limit_retries=0),
    )


    def failing_request(**kwargs):

        raise make_status_error(
            RateLimitError,
            429,
        )

    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=failing_request
            )
        )
    )

    with pytest.raises(LLMRateLimitError):

        client.generate(
            "System prompt",
            "User prompt",
        )


def test_provider_secret_is_not_exposed(
    client,
    caplog,
):

    secret = "synthetic-private-provider-secret"

    def failing_request(**kwargs):

        raise AuthenticationError(
            secret,
            response=httpx.Response(
                401,
                request=make_request(),
            ),
            body=None,
        )

    client.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=failing_request
            )
        )
    )

    with pytest.raises(
        LLMAuthenticationError
    ) as captured:

        client.generate(
            "System prompt",
            "User prompt",
        )

    assert secret not in str(captured.value)
    assert secret not in caplog.text
    assert captured.value.__suppress_context__ is True
