import os
import httpx


DEFAULT_API_URL = os.getenv(
    "TEXT_TO_SQL_API_URL",
    "http://127.0.0.1:8000",
)


class APIClientError(RuntimeError):

    def __init__(
        self,
        message,
        code="API_ERROR",
        status_code=None,
        retryable=False,
        metrics=None,
    ):
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.retryable = retryable
        self.metrics = metrics or {}


class APIClient:

    def __init__(
        self,
        base_url=DEFAULT_API_URL,
        timeout=2400.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(
        self,
        method,
        endpoint,
        payload=None,
    ):

        try:

            with httpx.Client(
                timeout=httpx.Timeout(
                    self.timeout,
                    connect=5.0,
                ),
                trust_env=False,
            ) as client:

                response = client.request(
                    method,
                    self.base_url + endpoint,
                    json=payload,
                )

        except httpx.TimeoutException:

            raise APIClientError(
                "API yanit suresi asildi.",
                code="API_TIMEOUT",
                retryable=True,
            ) from None

        except httpx.RequestError:

            raise APIClientError(
                "Backend API baglantisi kurulamadi.",
                code="API_CONNECTION_ERROR",
                retryable=True,
            ) from None

        try:

            data = response.json()

        except ValueError:

            raise APIClientError(
                "API gecersiz JSON yaniti dondurdu.",
                code="INVALID_API_RESPONSE",
                status_code=response.status_code,
            ) from None

        if not isinstance(data, dict):

            raise APIClientError(
                "API yanit yapisi gecersiz.",
                code="INVALID_API_RESPONSE",
                status_code=response.status_code,
            )

        if not response.is_success:

            detail = data.get("detail", {})

            if not isinstance(detail, dict):
                detail = {}

            raise APIClientError(
                message=detail.get(
                    "message",
                    "API istegi basarisiz.",
                ),
                code=detail.get(
                    "code",
                    "API_ERROR",
                ),
                status_code=response.status_code,
                retryable=detail.get(
                    "retryable",
                    False,
                ),
                metrics=detail.get("metrics"),
            )

        return data

    def health(self):

        return self.request("GET", "/health")

    def schema(self):

        return self.request("GET", "/schema")

    def query(self, question):

        question = question.strip()

        if not 3 <= len(question) <= 1000:

            raise APIClientError(
                "Soru 3 ile 1000 karakter arasinda olmalidir.",
                code="INVALID_REQUEST",
            )

        return self.request(
            "POST",
            "/query",
            {"question": question},
        )
