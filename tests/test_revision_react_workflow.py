import json

import pytest

import backend.workflow as workflow

from backend.agents import react_generator


class FakePlan:

    intent = "Count customers"

    def model_dump(self):

        return {
            "intent": self.intent,
            "complexity": "simple",
            "retrieval_query": "customers",
            "required_entities": ["customers"],
            "constraints": [],
            "reasoning": "Count customer records.",
        }


SCHEMA = {
    "customers": [
        {
            "name": "customer_id",
            "type": "INTEGER",
        },
        {
            "name": "name",
            "type": "TEXT",
        },
    ]
}

PLAN = {
    "intent": "Count customers",
    "required_tables": ["customers"],
    "required_operations": ["COUNT"],
    "filters": [],
    "order_by": "",
    "limit": None,
    "plan": ["Count customer rows"],
}

SQL = "SELECT COUNT(*) FROM customers"


class FakeClient:

    def __init__(self, responses):

        self.responses = iter(responses)

        self.prompts = []

    def generate(self, **kwargs):

        self.prompts.append(
            json.loads(kwargs["user_prompt"])
        )

        return json.dumps(
            next(self.responses)
        )


def retrieval(**kwargs):

    return {
        "schema": SCHEMA,
        "retrieved_documents": [
            {
                "id": "customers-table",
                "text": "customers contains customer records",
                "table": "customers",
            }
        ],
        "selected_tables": ["customers"],
        "relationships": [],
    }


def install_agents(monkeypatch, responses):

    client = FakeClient(responses)

    monkeypatch.setattr(
        workflow.orchestrator_agent,
        "plan",
        lambda **kwargs: FakePlan(),
    )

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        retrieval,
    )

    monkeypatch.setattr(
        workflow.planner_agent,
        "plan",
        lambda **kwargs: dict(PLAN),
    )

    monkeypatch.setattr(
        react_generator.SchemaAgent,
        "retrieve",
        lambda self, **kwargs: retrieval(**kwargs),
    )

    from backend.agents import sql_generator

    monkeypatch.setattr(
        sql_generator,
        "llm",
        client,
    )

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        lambda **kwargs: "Toplam 5 müşteri var.",
    )

    return client


def accepted(sql):

    from backend.sql_executor import execute_sql

    result = execute_sql(sql)

    return {
        "valid": True,
        "rule_valid": True,
        "semantic_checked": True,
        "decision": "accept",
        "next_action": "answer",
        "feedback": "",
        "reason": "Controlled semantic acceptance",
        "error": None,
        "sql": sql,
        "result": result,
    }


def rejected(sql, error):

    return {
        "valid": False,
        "rule_valid": False,
        "semantic_checked": False,
        "decision": "revise_sql",
        "next_action": "generate",
        "reason": error,
        "feedback": error,
        "error": error,
        "sql": sql,
        "result": None,
    }


def test_default_workflow_uses_react_tools(monkeypatch):

    client = install_agents(
        monkeypatch,
        [
            {
                "action": "search_schema",
                "query": "customers",
            },
            {
                "action": "get_table_info",
                "table": "customers",
            },
            {
                "action": "execute_candidate",
                "sql": SQL,
            },
            {
                "action": "finish",
                "sql": SQL,
            },
        ],
    )

    validator_calls = []

    def validator(**kwargs):

        validator_calls.append(kwargs)

        return accepted(kwargs["sql"])

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        validator,
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert result["success"] is True

    assert result["query_result"]["rows"] == [[5]]

    assert result["tool_steps"] == 4

    assert result["tool_executions"] == 1

    assert len(validator_calls) == 1

    assert [
        row["tool"]
        for row in result["tool_trace"]
    ] == [
        "search_schema",
        "get_table_info",
        "execute_candidate",
        "finish",
        "independent_validator",
    ]

    assert client.prompts[1]["observations"]

    assert result["tool_trace"][-1]["decision"] == "accept"


def test_tool_error_reaches_next_model_call(monkeypatch):

    client = install_agents(
        monkeypatch,
        [
            {
                "action": "execute_candidate",
                "sql": (
                    "SELECT nonexistent_column "
                    "FROM customers"
                ),
            },
            {
                "action": "execute_candidate",
                "sql": SQL,
            },
            {
                "action": "finish",
                "sql": SQL,
            },
        ],
    )

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: accepted(kwargs["sql"]),
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert result["success"]

    assert result["query_result"]["rows"] == [[5]]

    assert result["tool_executions"] == 2

    assert not result["tool_trace"][0]["success"]

    assert result["tool_trace"][1]["success"]

    assert "nonexistent_column" in json.dumps(
        client.prompts[1]["observations"]
    )


def test_validator_feedback_reaches_react_retry(monkeypatch):

    bad_sql = (
        "SELECT nonexistent_column FROM customers"
    )

    client = install_agents(
        monkeypatch,
        [
            {
                "action": "finish",
                "sql": bad_sql,
            },
            {
                "action": "finish",
                "sql": SQL,
            },
        ],
    )

    from backend.agents.validator import (
        SQLValidatorAgent,
    )

    def validator(**kwargs):

        checked = SQLValidatorAgent().validate(
            kwargs["sql"],
            kwargs["question"],
            kwargs["plan"],
        )

        if not checked["valid"]:

            return rejected(
                kwargs["sql"],
                checked["error"],
            )

        return accepted(kwargs["sql"])

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        validator,
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert result["success"]

    assert result["attempts"] == 2

    assert result["query_result"]["rows"] == [[5]]

    assert result["tool_steps"] == 2

    assert (
        "nonexistent_column"
        in client.prompts[1]["previous_error"]
    )

    steps = [
        record["step"]
        for record in result["tool_trace"]
        if "step" in record
    ]

    assert steps == [1, 2]

    assert [
        row["decision"]
        for row in result["decision_history"]
    ] == ["revise_sql", "accept"]


def test_step_limit_stops_before_validator(monkeypatch):

    install_agents(
        monkeypatch,
        [
            {
                "action": "unknown_tool",
            }
            for _ in range(8)
        ],
    )

    def forbidden_validator(**kwargs):

        pytest.fail(
            "Validator must not execute an unfinished candidate."
        )

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        forbidden_validator,
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert not result["success"]

    assert result["query_result"] == {}

    assert result["stop_reason"] == "react_generation_failed"

    assert result["tool_steps"] == 8

    assert len(result["tool_trace"]) == 8


def test_successful_tool_execution_is_not_final_approval(
    monkeypatch,
):

    install_agents(
        monkeypatch,
        [
            {
                "action": "execute_candidate",
                "sql": SQL,
            },
            {
                "action": "finish",
                "sql": SQL,
            },
        ],
    )

    def validator(**kwargs):

        return {
            "valid": False,
            "rule_valid": True,
            "semantic_checked": True,
            "decision": "uncertain",
            "next_action": "failure",
            "reason": "Semantic acceptance withheld",
            "feedback": "Not approved",
            "error": "Not approved",
            "result": {
                "success": True,
                "rows": [[5]],
            },
        }

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        validator,
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert result["tool_trace"][0]["success"]

    assert not result["success"]

    assert result["query_result"] == {}

    assert "result" not in result["validation"]

    assert result["tool_trace"][-1]["decision"] == "uncertain"


def test_react_calls_remain_in_generation_scope(
    monkeypatch,
):

    from backend.usage_metrics import agent_scope
    from backend import usage_metrics

    client = install_agents(
        monkeypatch,
        [
            {
                "action": "search_schema",
                "query": "customers",
            },
            {
                "action": "execute_candidate",
                "sql": SQL,
            },
            {
                "action": "finish",
                "sql": SQL,
            },
        ],
    )

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: accepted(kwargs["sql"]),
    )

    result = workflow.run_question(
        "Toplam kaç müşteri var?"
    )

    assert result["success"]

    assert result["tool_steps"] == 3

    assert result["tool_executions"] == 1

    assert len(client.prompts) == 3

    assert "metrics" in result

    assert result["metrics"][
        "total_duration_seconds"
    ] >= 0

    assert result["agent_history"].count(
        "generate"
    ) == 1

    assert result["query_result"]["rows"] == [[5]]
