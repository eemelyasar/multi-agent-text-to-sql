import httpx
import pytest

from frontend.api_client import (
    APIClient,
    APIClientError,
)


def mock_api(monkeypatch, handler):

    original_client = httpx.Client

    def client_factory(**kwargs):

        return original_client(
            transport=httpx.MockTransport(handler),
            **kwargs,
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        client_factory,
    )


def test_health_endpoint(monkeypatch):

    def handler(request):

        assert request.url.path == "/health"

        return httpx.Response(
            200,
            json={"status": "ok"},
        )

    mock_api(monkeypatch, handler)

    assert APIClient().health()["status"] == "ok"


def test_schema_endpoint(monkeypatch):

    def handler(request):

        assert request.url.path == "/schema"

        return httpx.Response(
            200,
            json={
                "tables": ["customers"],
                "schema": {},
            },
        )

    mock_api(monkeypatch, handler)

    assert APIClient().schema()["tables"] == [
        "customers"
    ]


def test_query_endpoint(monkeypatch):

    def handler(request):

        assert request.method == "POST"
        assert request.url.path == "/query"
        assert b"Count customers" in request.content

        return httpx.Response(
            200,
            json={
                "success": True,
                "query_result": {"rows": [[5]]},
            },
        )

    mock_api(monkeypatch, handler)

    result = APIClient().query("Count customers")

    assert result["query_result"]["rows"] == [[5]]


@pytest.mark.parametrize(
    "question",
    ["", " ", "ab", "x" * 1001],
)
def test_invalid_question(question):

    with pytest.raises(APIClientError) as caught:

        APIClient().query(question)

    assert caught.value.code == "INVALID_REQUEST"


def test_rate_limit_error(monkeypatch):

    def handler(request):

        return httpx.Response(
            429,
            json={
                "detail": {
                    "code": "LLM_RATE_LIMIT",
                    "message": "Rate limit",
                    "retryable": True,
                    "metrics": {"llm_calls": 3},
                }
            },
        )

    mock_api(monkeypatch, handler)

    with pytest.raises(APIClientError) as caught:

        APIClient().query("Count customers")

    assert caught.value.code == "LLM_RATE_LIMIT"
    assert caught.value.retryable is True
    assert caught.value.status_code == 429
    assert caught.value.metrics["llm_calls"] == 3


def test_connection_error(monkeypatch):

    def handler(request):

        raise httpx.ConnectError(
            "Unavailable",
            request=request,
        )

    mock_api(monkeypatch, handler)

    with pytest.raises(APIClientError) as caught:

        APIClient().health()

    assert caught.value.code == "API_CONNECTION_ERROR"


def test_timeout_error(monkeypatch):

    def handler(request):

        raise httpx.ReadTimeout(
            "Timeout",
            request=request,
        )

    mock_api(monkeypatch, handler)

    with pytest.raises(APIClientError) as caught:

        APIClient().query("Count customers")

    assert caught.value.code == "API_TIMEOUT"


def test_invalid_json(monkeypatch):

    def handler(request):

        return httpx.Response(
            200,
            text="not json",
        )

    mock_api(monkeypatch, handler)

    with pytest.raises(APIClientError) as caught:

        APIClient().health()

    assert caught.value.code == "INVALID_API_RESPONSE"


def test_invalid_response_shape(monkeypatch):

    def handler(request):

        return httpx.Response(
            200,
            json=[1, 2, 3],
        )

    mock_api(monkeypatch, handler)

    with pytest.raises(APIClientError):

        APIClient().health()
