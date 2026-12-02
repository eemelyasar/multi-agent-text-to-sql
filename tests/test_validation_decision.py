import pytest

from pydantic import ValidationError
from backend.agents.validation_decision import ValidationDecision


@pytest.mark.parametrize(
    "decision,action",
    [
        ("accept", "answer"),
        ("revise_sql", "generate"),
        ("retrieve_more", "schema"),
        ("replan", "orchestrator"),
        ("uncertain", "failure"),
    ],
)
def test_valid_decision_is_accepted(decision, action):
    result = ValidationDecision(
        decision=decision,
        reason="Test gerekcesi",
        next_action=action,
        feedback="Test geri bildirimi",
    )

    assert result.decision == decision
    assert result.next_action == action


def test_unknown_decision_is_rejected():
    with pytest.raises(ValidationError):
        ValidationDecision(
            decision="unknown",
            reason="Test",
            next_action="answer",
            feedback="Test",
        )


def test_inconsistent_action_is_rejected():
    with pytest.raises(ValidationError):
        ValidationDecision(
            decision="revise_sql",
            reason="SQL hatali",
            next_action="answer",
            feedback="SQL duzeltilmeli",
        )


def test_empty_reason_is_rejected():
    with pytest.raises(ValidationError):
        ValidationDecision(
            decision="accept",
            reason="   ",
            next_action="answer",
            feedback="",
        )


def test_missing_feedback_is_rejected():
    with pytest.raises(ValidationError):
        ValidationDecision(
            decision="replan",
            reason="Plan hatali",
            next_action="orchestrator",
            feedback="",
        )


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        ValidationDecision(
            decision="accept",
            reason="SQL dogru",
            next_action="answer",
            feedback="",
            extra_field="invalid",
        )
