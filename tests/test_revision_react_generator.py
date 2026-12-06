import json

import pytest

from backend.agents.react_generator import (
    ReactSQLGenerator,
    ReactGenerationError,
)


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


class FakeClient:

    def __init__(self, responses):

        self.responses = iter(responses)

        self.prompts = []

    def generate(self, **kwargs):

        self.prompts.append(kwargs)

        response = next(self.responses)

        if isinstance(response, str):
            return response

        return json.dumps(response)


class FakeSchemaAgent:

    def retrieve(self, **kwargs):

        return {
            "selected_tables": ["customers"],
            "retrieved_documents": [
                {
                    "text": (
                        "customers contains customer records."
                    ),
                },
            ],
        }


def fake_execution(sql):

    return {
        "success": True,
        "columns": ["count"],
        "rows": [[5]],
        "row_count": 1,
        "truncated": False,
    }


def generator(responses, executor=None):

    client = FakeClient(responses)

    agent = ReactSQLGenerator(
        client=client,
        schema_agent=FakeSchemaAgent(),
        executor=executor or fake_execution,
    )

    return agent, client


def test_tool_observation_changes_next_prompt():

    agent, client = generator([
        {
            "action": "search_schema",
            "query": "customer count",
        },
        {
            "action": "get_table_info",
            "table": "customers",
        },
        {
            "action": "execute_candidate",
            "sql": "SELECT COUNT(*) FROM customers",
        },
        {
            "action": "finish",
            "sql": "SELECT COUNT(*) FROM customers",
        },
    ])

    result = agent.generate(
        "How many customers?",
        {},
        SCHEMA,
    )

    assert result["steps"] == 4

    assert result["executions"] == 1

    assert len(result["trace"]) == 4

    assert "customers" in (
        client.prompts[1]["user_prompt"]
    )

    assert "row_count" in (
        client.prompts[3]["user_prompt"]
    )

    assert result["trace"][-1]["tool"] == "finish"


def test_invalid_tool_is_rejected():

    agent, client = generator([
        {
            "action": "shell",
            "query": "echo test",
        },
        {
            "action": "finish",
            "sql": "SELECT 1",
        },
    ])

    result = agent.generate(
        "Return one",
        {},
        SCHEMA,
    )

    assert (
        result["trace"][0]["tool"]
        == "invalid_action"
    )

    assert not result["trace"][0]["success"]


def test_invalid_action_parameters():

    agent, _ = generator([
        {
            "action": "finish",
            "sql": "SELECT 1",
            "table": "customers",
        },
    ])

    with pytest.raises(ReactGenerationError):

        agent.generate(
            "Return one",
            {},
            SCHEMA,
            max_steps=1,
        )


def test_step_budget_is_enforced():

    agent, _ = generator([
        {
            "action": "get_table_info",
            "table": "customers",
        },
        {
            "action": "get_table_info",
            "table": "customers",
        },
    ])

    with pytest.raises(
        ReactGenerationError,
    ) as result:

        agent.generate(
            "Count customers",
            {},
            SCHEMA,
            max_steps=2,
        )

    assert result.value.steps == 2

    assert len(result.value.trace) == 2


def test_unknown_table_observation():

    agent, _ = generator([
        {
            "action": "get_table_info",
            "table": "invented",
        },
        {
            "action": "finish",
            "sql": "SELECT 1",
        },
    ])

    result = agent.generate(
        "Return one",
        {},
        SCHEMA,
    )

    assert not result["trace"][0]["success"]


def test_unsafe_sql_never_reaches_executor():

    calls = []

    def executor(sql):

        calls.append(sql)

        return fake_execution(sql)

    agent, _ = generator([
        {
            "action": "execute_candidate",
            "sql": "DROP TABLE customers",
        },
        {
            "action": "finish",
            "sql": "SELECT 1",
        },
    ], executor=executor)

    result = agent.generate(
        "Return one",
        {},
        SCHEMA,
    )

    assert calls == []

    assert not result["trace"][0]["success"]


def test_duplicate_sql_is_not_executed_twice():

    calls = []

    def executor(sql):

        calls.append(sql)

        return fake_execution(sql)

    agent, _ = generator([
        {
            "action": "execute_candidate",
            "sql": "SELECT 1",
        },
        {
            "action": "execute_candidate",
            "sql": "SELECT 1",
        },
        {
            "action": "finish",
            "sql": "SELECT 1",
        },
    ], executor=executor)

    result = agent.generate(
        "Return one",
        {},
        SCHEMA,
    )

    assert len(calls) == 1

    assert result["executions"] == 1


def test_execution_budget():

    agent, _ = generator([
        {
            "action": "execute_candidate",
            "sql": "SELECT 1",
        },
        {
            "action": "execute_candidate",
            "sql": "SELECT 2",
        },
        {
            "action": "finish",
            "sql": "SELECT 1",
        },
    ])

    result = agent.generate(
        "Return one",
        {},
        SCHEMA,
        max_executions=1,
    )

    assert result["executions"] == 1

    assert not result["trace"][1]["success"]


def test_unsafe_finish_rejected():

    agent, _ = generator([
        {
            "action": "finish",
            "sql": "DELETE FROM customers",
        },
    ])

    with pytest.raises(ReactGenerationError):

        agent.generate(
            "Count customers",
            {},
            SCHEMA,
            max_steps=1,
        )


def test_trace_does_not_include_sql_rows():

    agent, _ = generator([
        {
            "action": "execute_candidate",
            "sql": "SELECT COUNT(*) FROM customers",
        },
        {
            "action": "finish",
            "sql": "SELECT COUNT(*) FROM customers",
        },
    ])

    result = agent.generate(
        "Count customers",
        {},
        SCHEMA,
    )

    serialized = json.dumps(result["trace"])

    assert '"rows"' not in serialized

    assert '"sql"' not in serialized
