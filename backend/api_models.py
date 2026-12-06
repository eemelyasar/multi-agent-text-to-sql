from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class QueryRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        strict=True,
    )

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        description="Turkce veya Ingilizce dogal dil sorusu",
    )


class LLMUsageResponse(BaseModel):

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    llm_calls: int = Field(default=0, ge=0)
    successful_calls: int = Field(default=0, ge=0)
    failed_calls: int = Field(default=0, ge=0)

    usage_available_calls: int = Field(default=0, ge=0)
    usage_missing_calls: int = Field(default=0, ge=0)

    llm_duration_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )


class AgentMetricsResponse(LLMUsageResponse):

    executions: int = Field(default=0, ge=0)

    successful_executions: int = Field(
        default=0,
        ge=0,
    )

    failed_executions: int = Field(
        default=0,
        ge=0,
    )

    duration_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )


class WorkflowMetricsResponse(LLMUsageResponse):

    total_duration_seconds: float = Field(
        default=0.0,
        ge=0,
        allow_inf_nan=False,
    )

    agents: dict[str, AgentMetricsResponse] = Field(
        default_factory=dict,
    )


class QueryResponse(BaseModel):

    success: bool
    question: str

    plan: dict[str, Any] | None = None
    sql: str | None = None

    validation: dict[str, Any] = Field(
        default_factory=dict,
    )

    answer: str | None = None
    attempts: int = Field(default=0, ge=0)

    error: str | None = None

    decision: str | None = None
    next_action: str | None = None
    stop_reason: str | None = None

    intent: str | None = None

    orchestrator_plan: dict[str, Any] | None = None

    query_result: dict[str, Any] = Field(
        default_factory=dict,
    )

    retrieval_attempts: int = Field(default=0, ge=0)
    planning_attempts: int = Field(default=0, ge=0)
    validation_attempts: int = Field(default=0, ge=0)

    sql_history: list[str] = Field(
        default_factory=list,
    )

    decision_history: list[dict[str, Any]] = Field(
        default_factory=list,
    )

    error_history: list[str] = Field(
        default_factory=list,
    )

    agent_history: list[str] = Field(
        default_factory=list,
    )

    metrics: WorkflowMetricsResponse

    tool_trace: list[dict] = Field(default_factory=list)
    tool_steps: int = 0
    tool_executions: int = 0


class APIErrorDetail(BaseModel):

    code: str
    message: str
    retryable: bool = False

    metrics: WorkflowMetricsResponse | None = None


class APIErrorResponse(BaseModel):

    detail: APIErrorDetail


class HealthResponse(BaseModel):

    status: str
    app: str
    llm_available: bool


class SchemaResponse(BaseModel):

    model_config = ConfigDict(
        populate_by_name=True,
    )

    tables: list[str]

    database_schema: dict[str, list[dict[str, Any]]] = Field(
        alias="schema",
    )
