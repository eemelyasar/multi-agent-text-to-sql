from types import SimpleNamespace

import pytest

import backend.workflow as wf

from backend.usage_metrics import (
    usage_scope,
    agent_scope,
    record_llm_call,
    get_current_usage,
)

from backend.llm_errors import LLMTimeoutError


def record_usage(prompt=100, completion=25):

    record_llm_call(
        success=True,
        duration_seconds=0.01,
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        ),
    )


@pytest.fixture
def controlled_workflow(monkeypatch):

    state = {
        "decision": "accept",
        "validation_calls": 0,
    }

    def orchestrate(**kwargs):

        record_usage()

        return SimpleNamespace(
            intent="List customers",
            model_dump=lambda: {
                "intent": "List customers",
                "complexity": "simple",
                "retrieval_query": "customers",
                "required_entities": ["customers"],
                "constraints": [],
                "reasoning": "Customer lookup",
            },
        )

    def retrieve(**kwargs):

        return {
            "schema": {
                "customers": [],
            },
            "retrieved_documents": [],
            "relationships": [],
        }

    def plan(**kwargs):

        record_usage()

        return {
            "intent": "List customers",
            "required_tables": ["customers"],
            "required_operations": [],
            "filters": [],
            "order_by": [],
            "limit": None,
            "plan": "Read customer identifiers",
        }

    def generate(**kwargs):

        record_usage()

        return "SELECT customer_id FROM customers"

    def validate(**kwargs):

        record_usage()

        state["validation_calls"] += 1

        if (
            state["decision"] == "revise_once"
            and state["validation_calls"] == 1
        ):

            return {
                "valid": False,
                "rule_valid": True,
                "semantic_checked": True,
                "decision": "revise_sql",
                "next_action": "generate",
                "reason": "Revision needed",
                "feedback": "Revise SQL",
                "error": "Revise SQL",
            }

        if state["decision"] == "uncertain":

            return {
                "valid": False,
                "rule_valid": True,
                "semantic_checked": True,
                "decision": "uncertain",
                "next_action": "failure",
                "reason": "Uncertain result",
                "feedback": "Check result",
                "error": "Check result",
            }

        return {
            "valid": True,
            "rule_valid": True,
            "semantic_checked": True,
            "decision": "accept",
            "next_action": "answer",
            "reason": "Valid result",
            "feedback": "",
            "error": None,
            "sql": kwargs["sql"],
            "result": {
                "success": True,
                "columns": ["customer_id"],
                "rows": [[1]],
                "row_count": 1,
                "truncated": False,
            },
        }

    def answer(**kwargs):

        record_usage()

        return "Customer identifier: 1"

    for agent, method, replacement in [
        (wf.orchestrator_agent, "plan", orchestrate),
        (wf.schema_agent, "retrieve", retrieve),
        (wf.planner_agent, "plan", plan),
        (wf.sql_generator_agent, "generate", generate),
        (wf.validator_agent, "validate", validate),
        (wf.answer_agent, "answer", answer),
    ]:

        monkeypatch.setattr(
            agent,
            method,
            replacement,
        )

    return state


def test_workflow_returns_metrics(controlled_workflow):

    result = wf.run_question("List customers", react_enabled=False)

    assert result["success"] is True
    assert "metrics" in result


def test_workflow_total_token_usage(controlled_workflow):

    metrics = wf.run_question(
        "List customers"
    , react_enabled=False)["metrics"]

    assert metrics["prompt_tokens"] == 500
    assert metrics["completion_tokens"] == 125
    assert metrics["total_tokens"] == 625
    assert metrics["llm_calls"] == 5
    assert metrics["successful_calls"] == 5
    assert metrics["failed_calls"] == 0


def test_workflow_agent_metrics(controlled_workflow):

    metrics = wf.run_question(
        "List customers"
    , react_enabled=False)["metrics"]

    assert set(metrics["agents"]) == {
        "orchestrator",
        "schema",
        "planner",
        "generate",
        "validate",
        "answer",
    }

    for agent in metrics["agents"].values():

        assert agent["executions"] == 1


def test_workflow_schema_agent_has_no_llm_usage(
    controlled_workflow,
):

    metrics = wf.run_question(
        "List customers"
    , react_enabled=False)["metrics"]

    schema = metrics["agents"]["schema"]

    assert schema["llm_calls"] == 0
    assert schema["total_tokens"] == 0
    assert schema["duration_seconds"] >= 0


def test_workflow_agent_totals_match(
    controlled_workflow,
):

    metrics = wf.run_question(
        "List customers"
    , react_enabled=False)["metrics"]

    for field in [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "llm_calls",
        "successful_calls",
        "failed_calls",
        "usage_available_calls",
        "usage_missing_calls",
    ]:

        assert metrics[field] == sum(
            agent[field]
            for agent in metrics["agents"].values()
        )


def test_workflow_duration_is_recorded(
    controlled_workflow,
):

    metrics = wf.run_question(
        "List customers"
    , react_enabled=False)["metrics"]

    assert metrics["total_duration_seconds"] > 0

    assert metrics["llm_duration_seconds"] == (
        pytest.approx(0.05)
    )


def test_workflow_repeated_agents_accumulate(
    controlled_workflow,
):

    controlled_workflow["decision"] = "revise_once"

    result = wf.run_question("List customers", react_enabled=False)

    assert result["success"] is True

    metrics = result["metrics"]

    assert metrics["llm_calls"] == 7
    assert metrics["total_tokens"] == 875

    assert metrics["agents"]["generate"]["executions"] == 2
    assert metrics["agents"]["validate"]["executions"] == 2


def test_workflow_failure_metrics(
    controlled_workflow,
):

    controlled_workflow["decision"] = "uncertain"

    result = wf.run_question("List customers", react_enabled=False)

    assert result["success"] is False

    metrics = result["metrics"]

    assert metrics["llm_calls"] == 4
    assert metrics["total_tokens"] == 500

    assert "failure" in metrics["agents"]
    assert "answer" not in metrics["agents"]


def test_sequential_workflow_metrics_are_isolated(
    controlled_workflow,
):

    first = wf.run_question("List customers", react_enabled=False)
    second = wf.run_question("Show customers", react_enabled=False)

    assert first["metrics"]["total_tokens"] == 625
    assert second["metrics"]["total_tokens"] == 625

    assert first["metrics"]["llm_calls"] == 5
    assert second["metrics"]["llm_calls"] == 5


def test_workflow_scope_is_reset(
    controlled_workflow,
):

    wf.run_question("List customers", react_enabled=False)

    assert get_current_usage() is None


def test_workflow_scope_resets_after_exception(
    monkeypatch,
    controlled_workflow,
):

    def fail(**kwargs):

        raise LLMTimeoutError()

    monkeypatch.setattr(
        wf.orchestrator_agent,
        "plan",
        fail,
    )

    with pytest.raises(LLMTimeoutError):

        wf.run_question("List customers", react_enabled=False)

    assert get_current_usage() is None


def test_nested_workflow_scope_isolation(
    controlled_workflow,
):

    with usage_scope() as outer:

        with agent_scope("outer_agent"):

            record_usage()

            result = wf.run_question(
                "List customers"
            , react_enabled=False)

            assert result["metrics"]["total_tokens"] == 625

            assert outer.total_tokens == 125

            assert set(outer.agents) == {
                "outer_agent"
            }

            assert get_current_usage() is outer

            record_usage()

        assert outer.total_tokens == 250

        assert outer.agents["outer_agent"].llm_calls == 2
