from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ValidationDecision(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    decision: Literal[
        "accept",
        "revise_sql",
        "retrieve_more",
        "replan",
        "uncertain",
    ]

    reason: str = Field(min_length=1, max_length=2000)

    next_action: Literal[
        "answer",
        "generate",
        "schema",
        "orchestrator",
        "failure",
    ]

    feedback: str = Field(max_length=2000)

    @model_validator(mode="after")
    def validate_action(self):
        allowed_actions = {
            "accept": "answer",
            "revise_sql": "generate",
            "retrieve_more": "schema",
            "replan": "orchestrator",
            "uncertain": "failure",
        }

        if self.next_action != allowed_actions[self.decision]:
            raise ValueError(
                "Karar ve sonraki eylem uyusmuyor."
            )

        if self.decision != "accept" and not self.feedback.strip():
            raise ValueError(
                "Kabul disindaki kararlar geri bildirim icermeli."
            )

        return self
