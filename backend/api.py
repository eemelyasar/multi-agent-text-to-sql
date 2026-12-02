import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pydantic import ValidationError

from backend.config import settings
from backend.db import get_tables, get_schema
from backend.workflow import run_question

from backend.llm_errors import (
    LLMError,
    LLMConfigurationError,
)

from backend.api_models import (
    QueryRequest,
    QueryResponse,
    APIErrorDetail,
    APIErrorResponse,
    HealthResponse,
    SchemaResponse,
    WorkflowMetricsResponse,
)


logger = logging.getLogger(__name__)


app = FastAPI(
    title=settings.app_name,
    description="Multi-Agent Text-to-SQL API",
    version="1.1.0",
)


def get_safe_metrics(error):

    metrics = getattr(
        error,
        "workflow_metrics",
        None,
    )

    if metrics is None:
        return None

    try:

        return WorkflowMetricsResponse.model_validate(
            metrics
        )

    except ValidationError:

        logger.warning(
            "Invalid workflow metrics discarded."
        )

        return None


def create_api_error(
    *,
    status_code,
    code,
    message,
    retryable=False,
    metrics=None,
):

    detail = APIErrorDetail(
        code=code,
        message=message,
        retryable=retryable,
        metrics=metrics,
    )

    return HTTPException(
        status_code=status_code,
        detail=detail.model_dump(
            mode="json"
        ),
    )


@app.exception_handler(RequestValidationError)
async def request_validation_handler(
    request: Request,
    error: RequestValidationError,
):

    response = APIErrorResponse(
        detail=APIErrorDetail(
            code="INVALID_REQUEST",
            message=(
                "Soru 3 ile 1000 karakter arasinda "
                "gecerli bir metin olmalidir."
            ),
            retryable=False,
        ),
    )

    return JSONResponse(
        status_code=422,
        content=response.model_dump(
            mode="json"
        ),
    )


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health_check():

    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_available": bool(
            settings.groq_api_key
        ),
    }


@app.get(
    "/schema",
    response_model=SchemaResponse,
    response_model_by_alias=True,
    responses={
        500: {
            "model": APIErrorResponse
        }
    },
)
def schema_endpoint():

    try:

        return {
            "tables": get_tables(),
            "schema": get_schema(),
        }

    except Exception as error:

        logger.error(
            "Schema request failed: %s",
            type(error).__name__,
        )

        raise create_api_error(
            status_code=500,
            code="SCHEMA_ERROR",
            message=(
                "Veritabani semasi okunamadi."
            ),
        ) from None


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        422: {"model": APIErrorResponse},
        429: {"model": APIErrorResponse},
        500: {"model": APIErrorResponse},
        502: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
        504: {"model": APIErrorResponse},
    },
)
def query_endpoint(request: QueryRequest):

    try:

        if not settings.groq_api_key:

            raise LLMConfigurationError()

        result = run_question(
            request.question
        )

        return QueryResponse.model_validate(
            result
        )

    except LLMError as error:

        logger.warning(
            "Query LLM error: %s",
            error.code,
        )

        raise create_api_error(
            status_code=error.http_status,
            code=error.code,
            message=error.public_message,
            retryable=error.retryable,
            metrics=get_safe_metrics(error),
        ) from None

    except Exception as error:

        logger.error(
            "Query failed: %s",
            type(error).__name__,
        )

        raise create_api_error(
            status_code=500,
            code="INTERNAL_ERROR",
            message=(
                "Sorgu islenirken beklenmeyen "
                "bir hata olustu."
            ),
            metrics=get_safe_metrics(error),
        ) from None
