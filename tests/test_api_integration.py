from dataclasses import replace

import pytest

from fastapi.testclient import TestClient

import backend.api as api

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


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setattr(
        api,
        "settings",
        replace(
            api.settings,
            groq_api_key="synthetic-test-key",
        ),
    )

    def unexpected_workflow(*args, **kwargs):

        pytest.fail(
            "Uncontrolled workflow execution"
        )

    monkeypatch.setattr(
        api,
        "run_question",
        unexpected_workflow,
    )

    with TestClient(api.app) as test_client:

        yield test_client


def sample_metrics():

    return {
        "prompt_tokens": 100,
        "completion_tokens": 25,
        "total_tokens": 125,
        "llm_calls": 1,
        "successful_calls": 1,
        "failed_calls": 0,
        "usage_available_calls": 1,
        "usage_missing_calls": 0,
        "llm_duration_seconds": 0.2,
        "total_duration_seconds": 0.5,
        "agents": {
            "planner": {
                "executions": 1,
                "successful_executions": 1,
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "total_tokens": 125,
                "llm_calls": 1,
                "successful_calls": 1,
                "usage_available_calls": 1,
                "duration_seconds": 0.3,
                "llm_duration_seconds": 0.2,
            }
        },
    }


def successful_result(question):

    return {
        "success": True,
        "question": question,
        "sql": "SELECT customer_id FROM customers",
        "answer": "Customer identifier: 1",
        "attempts": 1,
        "decision": "accept",
        "stop_reason": "accepted",
        "query_result": {
            "success": True,
            "columns": ["customer_id"],
            "rows": [[1]],
            "row_count": 1,
            "truncated": False,
        },
        "metrics": sample_metrics(),
    }


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_available"] is True


def test_health_without_api_key(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "settings",
        replace(
            api.settings,
            groq_api_key="",
        ),
    )

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["llm_available"] is False


def test_schema_endpoint(client):

    response = client.get("/schema")

    assert response.status_code == 200

    data = response.json()

    assert set(data) == {"tables", "schema"}

    assert "customers" in data["tables"]
    assert "customers" in data["schema"]


def test_schema_error_is_sanitized(
    client,
    monkeypatch,
):

    secret = "synthetic-private-database-path"

    def fail():

        raise RuntimeError(secret)

    monkeypatch.setattr(
        api,
        "get_schema",
        fail,
    )

    response = client.get("/schema")

    assert response.status_code == 500

    assert response.json()["detail"]["code"] == (
        "SCHEMA_ERROR"
    )

    assert secret not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "  "},
        {"question": "ab"},
        {"question": "a" * 1001},
        {"question": None},
        {"question": 123},
        {"question": True},
        {"question": []},
        {"question": {}},
        {
            "question": "List customers",
            "extra_field": True,
        },
    ],
)
def test_invalid_requests(client, payload):

    response = client.post(
        "/query",
        json=payload,
    )

    assert response.status_code == 422

    assert response.json()["detail"]["code"] == (
        "INVALID_REQUEST"
    )


def test_invalid_json_request(client):

    response = client.post(
        "/query",
        content="{invalid-json",
        headers={
            "Content-Type": "application/json"
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"]["code"] == (
        "INVALID_REQUEST"
    )


def test_valid_query(client, monkeypatch):

    monkeypatch.setattr(
        api,
        "run_question",
        successful_result,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["success"] is True
    assert result["decision"] == "accept"
    assert result["query_result"]["rows"] == [[1]]


def test_question_whitespace_normalization(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "run_question",
        successful_result,
    )

    response = client.post(
        "/query",
        json={
            "question": "  List customers  "
        },
    )

    assert response.status_code == 200

    assert response.json()["question"] == (
        "List customers"
    )


def test_query_metrics_are_preserved(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "run_question",
        successful_result,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    metrics = response.json()["metrics"]

    assert metrics["total_tokens"] == 125
    assert metrics["llm_calls"] == 1

    assert metrics["agents"]["planner"]["total_tokens"] == 125


def test_validation_failure_returns_http_200(
    client,
    monkeypatch,
):

    def fail(question):

        return {
            "success": False,
            "question": question,
            "decision": "uncertain",
            "next_action": "failure",
            "stop_reason": "validation_failed",
            "error": "Validation failed",
            "query_result": {},
            "metrics": sample_metrics(),
        }

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 200

    assert response.json()["success"] is False
    assert response.json()["query_result"] == {}


def test_missing_api_key_returns_503(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "settings",
        replace(
            api.settings,
            groq_api_key="",
        ),
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 503

    assert response.json()["detail"]["code"] == (
        "LLM_CONFIGURATION_ERROR"
    )


@pytest.mark.parametrize(
    "error_type,status,code,retryable",
    [
        (
            LLMConfigurationError,
            503,
            "LLM_CONFIGURATION_ERROR",
            False,
        ),
        (
            LLMAuthenticationError,
            503,
            "LLM_AUTHENTICATION_ERROR",
            False,
        ),
        (
            LLMRateLimitError,
            429,
            "LLM_RATE_LIMIT",
            True,
        ),
        (
            LLMTimeoutError,
            504,
            "LLM_TIMEOUT",
            True,
        ),
        (
            LLMConnectionError,
            503,
            "LLM_CONNECTION_ERROR",
            True,
        ),
        (
            LLMProviderError,
            502,
            "LLM_PROVIDER_ERROR",
            False,
        ),
        (
            LLMServiceUnavailableError,
            503,
            "LLM_SERVICE_UNAVAILABLE",
            True,
        ),
        (
            LLMInvalidResponseError,
            502,
            "LLM_INVALID_RESPONSE",
            False,
        ),
    ],
)
def test_llm_error_http_mapping(
    client,
    monkeypatch,
    error_type,
    status,
    code,
    retryable,
):

    def fail(question):

        raise error_type()

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == status

    detail = response.json()["detail"]

    assert detail["code"] == code
    assert detail["retryable"] is retryable


def test_llm_error_preserves_metrics(
    client,
    monkeypatch,
):

    def fail(question):

        error = LLMTimeoutError()

        error.workflow_metrics = sample_metrics()

        raise error

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 504

    metrics = response.json()["detail"]["metrics"]

    assert metrics["total_tokens"] == 125
    assert metrics["llm_calls"] == 1


def test_invalid_error_metrics_are_discarded(
    client,
    monkeypatch,
):

    def fail(question):

        error = LLMTimeoutError()

        error.workflow_metrics = {
            "total_tokens": -100,
        }

        raise error

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 504

    assert response.json()["detail"]["metrics"] is None


def test_unexpected_error_is_sanitized(
    client,
    monkeypatch,
    caplog,
):

    secret = "synthetic-sensitive-system-information"

    def fail(question):

        raise RuntimeError(secret)

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 500

    assert response.json()["detail"]["code"] == (
        "INTERNAL_ERROR"
    )

    assert secret not in response.text
    assert secret not in caplog.text


def test_unexpected_error_preserves_metrics(
    client,
    monkeypatch,
):

    def fail(question):

        error = RuntimeError("Synthetic error")

        error.workflow_metrics = sample_metrics()

        raise error

    monkeypatch.setattr(
        api,
        "run_question",
        fail,
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 500

    assert (
        response.json()["detail"]["metrics"]["total_tokens"]
        == 125
    )


def test_invalid_workflow_response_is_rejected(
    client,
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "run_question",
        lambda question: {
            "success": True,
            "question": question,
        },
    )

    response = client.post(
        "/query",
        json={"question": "List customers"},
    )

    assert response.status_code == 500

    assert response.json()["detail"]["code"] == (
        "INTERNAL_ERROR"
    )


def test_duplicate_columns_and_null_are_preserved(
    client,
    monkeypatch,
):

    def run(question):

        result = successful_result(question)

        result["query_result"] = {
            "success": True,
            "columns": ["id", "id"],
            "rows": [
                [1, 2],
                [3, None],
            ],
            "row_count": 2,
            "truncated": False,
        }

        return result

    monkeypatch.setattr(
        api,
        "run_question",
        run,
    )

    response = client.post(
        "/query",
        json={"question": "List identifiers"},
    )

    assert response.status_code == 200

    result = response.json()["query_result"]

    assert result["columns"] == ["id", "id"]

    assert result["rows"] == [
        [1, 2],
        [3, None],
    ]


def test_openapi_response_contract(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    document = response.json()

    responses = (
        document["paths"]["/query"]["post"]["responses"]
    )

    for status in [
        "200", "422", "429", "500",
        "502", "503", "504",
    ]:

        assert status in responses

    schemas = document["components"]["schemas"]

    assert "QueryRequest" in schemas
    assert "QueryResponse" in schemas
    assert "APIErrorResponse" in schemas
    assert "WorkflowMetricsResponse" in schemas
