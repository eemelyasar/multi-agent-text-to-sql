import pytest

from pydantic import ValidationError

from backend.api_models import (
    QueryRequest,
    QueryResponse,
    LLMUsageResponse,
    AgentMetricsResponse,
    WorkflowMetricsResponse,
    APIErrorResponse,
    HealthResponse,
    SchemaResponse,
)


def test_request_strips_whitespace():

    request = QueryRequest(
        question="  List customers  "
    )

    assert request.question == "List customers"


@pytest.mark.parametrize(
    "question",
    ["", " ", "ab", "  ab  ", "a" * 1001],
)
def test_invalid_question_length(question):

    with pytest.raises(ValidationError):

        QueryRequest(question=question)


@pytest.mark.parametrize(
    "question",
    [None, 123, True, [], {}],
)
def test_invalid_question_type(question):

    with pytest.raises(ValidationError):

        QueryRequest(question=question)


def test_request_rejects_extra_fields():

    with pytest.raises(ValidationError):

        QueryRequest(
            question="List customers",
            unexpected=True,
        )


@pytest.mark.parametrize(
    "question",
    [
        "abc",
        "a" * 1000,
        "Musterileri listele",
        "Müşterileri listele",
        "List all customers",
    ],
)
def test_valid_questions(question):

    assert QueryRequest(
        question=question
    ).question == question


def test_default_usage_metrics():

    metrics = LLMUsageResponse()

    assert all(
        value == 0
        for value in metrics.model_dump().values()
    )


@pytest.mark.parametrize(
    "field",
    [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "llm_calls",
        "successful_calls",
        "failed_calls",
        "usage_available_calls",
        "usage_missing_calls",
        "llm_duration_seconds",
    ],
)
def test_negative_usage_metrics_rejected(field):

    with pytest.raises(ValidationError):

        LLMUsageResponse(
            **{field: -1}
        )


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_llm_duration_rejected(value):

    with pytest.raises(ValidationError):

        LLMUsageResponse(
            llm_duration_seconds=value,
        )


@pytest.mark.parametrize(
    "field",
    [
        "executions",
        "successful_executions",
        "failed_executions",
        "duration_seconds",
    ],
)
def test_negative_agent_metrics_rejected(field):

    with pytest.raises(ValidationError):

        AgentMetricsResponse(
            **{field: -1}
        )


@pytest.mark.parametrize(
    "value",
    [-1, float("nan"), float("inf"), float("-inf")],
)
def test_invalid_workflow_duration(value):

    with pytest.raises(ValidationError):

        WorkflowMetricsResponse(
            total_duration_seconds=value,
        )


def test_nested_agent_metrics():

    metrics = WorkflowMetricsResponse(
        total_tokens=125,
        agents={
            "planner": {
                "executions": 1,
                "total_tokens": 125,
            },
        },
    )

    assert isinstance(
        metrics.agents["planner"],
        AgentMetricsResponse,
    )

    assert metrics.agents["planner"].total_tokens == 125


def test_query_response_requires_metrics():

    with pytest.raises(ValidationError):

        QueryResponse(
            success=True,
            question="List customers",
        )


def test_successful_query_response():

    response = QueryResponse(
        success=True,
        question="List customers",
        sql="SELECT customer_id FROM customers",
        query_result={
            "columns": ["customer_id"],
            "rows": [[1]],
        },
        metrics=WorkflowMetricsResponse(),
    )

    assert response.success is True
    assert response.query_result["rows"] == [[1]]


def test_failed_query_response():

    response = QueryResponse(
        success=False,
        question="List customers",
        error="Validation failed",
        stop_reason="validation_failed",
        metrics=WorkflowMetricsResponse(),
    )

    assert response.success is False
    assert response.query_result == {}


def test_duplicate_sql_column_names_preserved():

    response = QueryResponse(
        success=True,
        question="List identifiers",
        query_result={
            "columns": ["id", "id"],
            "rows": [[1, 2], [3, None]],
        },
        metrics=WorkflowMetricsResponse(),
    )

    result = response.model_dump()

    assert result["query_result"]["columns"] == [
        "id", "id"
    ]

    assert result["query_result"]["rows"] == [
        [1, 2], [3, None]
    ]


def test_response_defaults_are_isolated():

    first = QueryResponse(
        success=True,
        question="First question",
        metrics=WorkflowMetricsResponse(),
    )

    second = QueryResponse(
        success=True,
        question="Second question",
        metrics=WorkflowMetricsResponse(),
    )

    first.sql_history.append("SELECT 1")

    assert second.sql_history == []


def test_error_response_with_metrics():

    response = APIErrorResponse(
        detail={
            "code": "LLM_TIMEOUT",
            "message": "Model timeout",
            "retryable": True,
            "metrics": {
                "llm_calls": 1,
                "failed_calls": 1,
            },
        },
    )

    assert response.detail.code == "LLM_TIMEOUT"
    assert response.detail.retryable is True
    assert response.detail.metrics.failed_calls == 1


def test_error_response_without_metrics():

    response = APIErrorResponse(
        detail={
            "code": "LLM_CONFIGURATION_ERROR",
            "message": "Missing configuration",
        },
    )

    assert response.detail.metrics is None
    assert response.detail.retryable is False


def test_health_response():

    response = HealthResponse(
        status="ok",
        app="Text-to-SQL",
        llm_available=True,
    )

    assert response.status == "ok"
    assert response.llm_available is True


def test_schema_response_accepts_public_alias():

    response = SchemaResponse(
        tables=["students"],
        schema={
            "students": [
                {"name": "student_id"},
            ],
        },
    )

    assert "students" in response.database_schema


def test_schema_response_accepts_internal_name():

    response = SchemaResponse(
        tables=["students"],
        database_schema={"students": []},
    )

    assert response.database_schema == {
        "students": []
    }


def test_schema_response_preserves_json_contract():

    response = SchemaResponse(
        tables=["students"],
        schema={"students": []},
    )

    result = response.model_dump(
        by_alias=True,
    )

    assert result["schema"] == {
        "students": []
    }

    assert "database_schema" not in result
