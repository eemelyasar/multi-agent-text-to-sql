import json

from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend import api
from backend.api_models import QueryResponse

from frontend.presentation import trace_to_dataframe

from backend.agents.react_generator import (
    ReactSQLGenerator,
)

from backend.usage_metrics import (
    usage_scope,
    agent_scope,
    record_llm_call,
)

from evaluation import runner


TRACE = [
    {
        "agent": "generate",
        "attempt": 1,
        "step": 1,
        "tool": "get_table_info",
        "success": True,
        "observation": "Actual table structure returned.",
    },
    {
        "agent": "generate",
        "attempt": 1,
        "step": 2,
        "tool": "finish",
        "success": True,
        "observation": "Candidate submitted.",
    },
    {
        "agent": "validate",
        "tool": "independent_validator",
        "success": True,
        "observation": "Candidate accepted.",
        "decision": "accept",
        "next_action": "answer",
    },
]


def payload():

    return {
        "success": True,
        "question": "Toplam kaç müşteri var?",
        "sql": "SELECT COUNT(*) FROM customers",
        "answer": "Toplam 5 müşteri var.",
        "query_result": {
            "success": True,
            "columns": ["count"],
            "rows": [[5]],
            "row_count": 1,
            "truncated": False,
        },
        "metrics": {},
        "agent_history": [
            "generate",
            "validate",
            "answer",
        ],
        "tool_trace": TRACE,
        "tool_steps": 2,
        "tool_executions": 0,
    }


def test_api_model_keeps_tool_trace():

    response = QueryResponse.model_validate(
        payload()
    ).model_dump()

    assert response["tool_trace"] == TRACE
    assert response["tool_steps"] == 2


def test_http_query_returns_tool_trace(
    monkeypatch,
):

    monkeypatch.setattr(
        api,
        "settings",
        SimpleNamespace(
            groq_api_key="test-key-not-real"
        ),
    )

    monkeypatch.setattr(
        api,
        "run_question",
        lambda question: payload(),
    )

    client = TestClient(api.app)

    response = client.post(
        "/query",
        json={
            "question": "Toplam kaç müşteri var?"
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["tool_trace"] == TRACE

    assert data["tool_steps"] == 2

    assert data["tool_executions"] == 0


def test_trace_dataframe_structure():

    df = trace_to_dataframe(payload())

    assert len(df) == 3

    assert list(df["Tool"]) == [
        "Table Information",
        "Submit Candidate",
        "Independent Validator",
    ]

    assert df.iloc[-1]["Decision"] == "accept"


def test_empty_trace_dataframe():

    df = trace_to_dataframe({})

    assert df.empty

    assert "Observation" in df.columns


def test_streamlit_renders_react_trace(
    monkeypatch,
):

    from frontend.api_client import APIClient

    monkeypatch.setattr(
        APIClient,
        "query",
        lambda self, question: payload(),
    )

    app = AppTest.from_file(
        str(
            Path(__file__).resolve().parents[1]
            / "frontend/app.py"
        ),
        default_timeout=30,
    )

    app.run()

    app.text_area[0].set_value(
        "Toplam kaç müşteri var?"
    )

    execute = next(
        button for button in app.button
        if button.label == "Execute Query"
    )

    execute.click().run()

    assert not app.exception

    assert any(
        item.value == "ReAct Tool Execution Trace"
        for item in app.subheader
    )

    assert any(
        item.label == "ReAct Tool Steps"
        and str(item.value) == "2"
        for item in app.metric
    )

    trace_tables = [
        item.value
        for item in app.dataframe
        if "Tool" in item.value.columns
        and "Decision" in item.value.columns
        and "Observation" in item.value.columns
    ]

    assert len(trace_tables) == 1, [
        list(item.value.columns)
        for item in app.dataframe
    ]

    trace_table = trace_tables[0]

    assert list(trace_table["Tool"]) == [
        "Table Information",
        "Submit Candidate",
        "Independent Validator",
    ]

    assert len(trace_table) == 3

    assert trace_table.iloc[-1]["Decision"] == "accept"

    assert trace_table.iloc[-1]["Next Action"] == "answer"



def test_react_token_usage_accumulates():

    class MeteredClient:

        def __init__(self):

            self.responses = iter([
                {
                    "action": "get_table_info",
                    "table": "customers",
                },
                {
                    "action": "finish",
                    "sql": "SELECT COUNT(*) FROM customers",
                },
            ])

        def generate(self, **kwargs):

            record_llm_call(
                success=True,
                duration_seconds=0.01,
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                ),
            )

            return json.dumps(
                next(self.responses)
            )

    schema = {
        "customers": [
            {
                "name": "customer_id",
                "type": "INTEGER",
            }
        ]
    }

    with usage_scope() as metrics:

        with agent_scope("generate"):

            result = ReactSQLGenerator(
                client=MeteredClient()
            ).generate(
                "Count customers",
                {},
                schema,
            )

        usage = metrics.to_dict()

    assert result["steps"] == 2

    assert usage["llm_calls"] == 2

    assert usage["total_tokens"] == 240

    assert usage["prompt_tokens"] == 200

    assert usage["completion_tokens"] == 40

    assert usage["agents"]["generate"][
        "total_tokens"
    ] == 240

    assert usage["agents"]["generate"][
        "llm_calls"
    ] == 2


def test_benchmark_preserves_trace(
    monkeypatch,
):

    data = payload()

    monkeypatch.setattr(
        runner,
        "run_method",
        lambda method, question: data,
    )

    result = runner.run_case(
        {
            "id": "trace_test",
            "question": data["question"],
            "reference_sql": (
                "SELECT COUNT(*) FROM customers"
            ),
        },
        "multi_agent",
    )

    assert result["status"] == "completed"

    assert result["execution_accuracy"]

    assert result["tool_trace"] == TRACE

    assert result["tool_steps"] == 2


def test_benchmark_manifest_has_react_budgets(
    tmp_path,
):

    dataset = tmp_path / "questions.json"

    dataset.write_text("[]")

    manifest = runner.create_manifest(dataset)

    assert manifest[
        "multi_agent_react_enabled"
    ] is True

    assert manifest[
        "multi_agent_tool_step_budget"
    ] == 8

    assert manifest[
        "multi_agent_tool_execution_budget"
    ] == 5
