import pytest

from backend.agents import orchestrator
from backend.agents import semantic_validator
from backend.agents import combined_validator

import backend.workflow as wf

from backend.llm_errors import (
    LLMRateLimitError,
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMConnectionError,
)


ERROR_TYPES = [
    LLMRateLimitError,
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMConnectionError,
]


def failing_call(error):

    def fail(*args, **kwargs):
        raise error

    return fail


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_orchestrator_preserves_llm_error(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        failing_call(original_error),
    )

    with pytest.raises(error_type) as captured:

        wf.orchestrator_agent.plan(
            question="List all customers",
        )

    assert captured.value is original_error


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_semantic_validator_preserves_llm_error(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        failing_call(original_error),
    )

    agent = semantic_validator.SemanticValidatorAgent()

    with pytest.raises(error_type) as captured:

        agent.evaluate(
            question="List all customers",
            sql="SELECT customer_id FROM customers",
            plan={},
            schema={},
            query_result={
                "success": True,
                "columns": ["customer_id"],
                "rows": [[1]],
                "row_count": 1,
            },
        )

    assert captured.value is original_error


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_combined_validator_preserves_llm_error(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    agent = combined_validator.CombinedValidatorAgent()

    monkeypatch.setattr(
        combined_validator,
        "get_schema",
        lambda: {},
    )

    monkeypatch.setattr(
        agent,
        "get_relationships",
        lambda: [],
    )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        failing_call(original_error),
    )

    with pytest.raises(error_type) as captured:

        agent.validate(
            sql="SELECT customer_id FROM customers",
            question="List all customers",
            plan={},
        )

    assert captured.value is original_error


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_workflow_node_preserves_llm_error(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    monkeypatch.setattr(
        wf.orchestrator_agent,
        "plan",
        failing_call(original_error),
    )

    state = wf.create_initial_state(
        "List all customers"
    )

    with pytest.raises(error_type) as captured:

        wf.orchestrator_node(state)

    assert captured.value is original_error


@pytest.mark.parametrize("error_type", ERROR_TYPES)
def test_full_workflow_stops_on_llm_error(
    monkeypatch,
    error_type,
):

    original_error = error_type()

    calls = {
        "orchestrator": 0,
        "schema": 0,
    }

    def fail_orchestration(*args, **kwargs):

        calls["orchestrator"] += 1

        raise original_error

    def unexpected_retrieval(*args, **kwargs):

        calls["schema"] += 1

        pytest.fail(
            "Schema Agent must not run after LLM error"
        )

    monkeypatch.setattr(
        wf.orchestrator_agent,
        "plan",
        fail_orchestration,
    )

    monkeypatch.setattr(
        wf.schema_agent,
        "retrieve",
        unexpected_retrieval,
    )

    with pytest.raises(error_type) as captured:

        wf.run_question(
            "List all customers"
        )

    assert captured.value is original_error

    assert calls["orchestrator"] == 1
    assert calls["schema"] == 0
