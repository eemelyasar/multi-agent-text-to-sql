from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class OrchestrationPlan(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    intent: str = Field(
        min_length=1,
        max_length=2000,
    )

    complexity: Literal[
        "simple",
        "moderate",
        "complex",
    ]

    retrieval_query: str = Field(
        min_length=1,
        max_length=2000,
    )

    required_entities: list[str] = Field(
        max_length=30,
    )

    constraints: list[str] = Field(
        max_length=30,
    )

    reasoning: str = Field(
        min_length=1,
        max_length=2000,
    )
