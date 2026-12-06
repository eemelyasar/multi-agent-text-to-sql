import json

import pytest

from backend.agents import sql_generator
from backend.agents import planner
from backend.agents import semantic_validator
from backend.agents import answer_agent
from backend.agents import orchestrator


SCHEMA = {
    "customers": [
        {"name": "customer_id", "type": "INTEGER"},
        {"name": "customer_name", "type": "TEXT"},
    ]
}


PLAN = {
    "intent": "Count customers",
    "required_tables": ["customers"],
    "required_operations": ["COUNT"],
    "filters": [],
    "order_by": "",
    "limit": None,
    "plan": ["Count customer records"],
}


DOCUMENTS = [
    {
        "id": "table_customers",
        "text": "Customer table information",
        "similarity": 0.95,
        "distance": 0.05,
        "rrf_score": 0.03,
        "semantic_rank": 1,
    },
    {
        "id": "duplicate_document",
        "text": "Customer table information",
    },
    {
        "id": "database_business_rules",
        "text": "Business rule: preserve customer records",
    },
    {
        "id": "empty_document",
        "text": "",
    },
]


@pytest.fixture
def generator_context(monkeypatch):

    captured = {}

    def generate(**kwargs):

        captured.update(
            json.loads(kwargs["user_prompt"])
        )

        return "SELECT COUNT(*) FROM customers;"

    monkeypatch.setattr(
        sql_generator.llm,
        "generate",
        generate,
    )

    sql_generator.SQLGeneratorAgent().generate(
        question="Count customers",
        plan=PLAN,
        schema=SCHEMA,
        retrieved_documents=DOCUMENTS,
        previous_error="Check aggregation",
    )

    return captured


def test_generator_excludes_rag_metadata(
    generator_context,
):

    assert all(
        isinstance(document, str)
        for document in generator_context["retrieved_context"]
    )


def test_generator_removes_duplicate_documents(
    generator_context,
):

    assert generator_context["retrieved_context"].count(
        "Customer table information"
    ) == 1


def test_generator_preserves_business_rules(
    generator_context,
):

    assert (
        "Business rule: preserve customer records"
        in generator_context["retrieved_context"]
    )


def test_generator_preserves_schema(
    generator_context,
):

    assert generator_context["database_schema"] == SCHEMA


def test_generator_preserves_plan(
    generator_context,
):

    assert generator_context["planner_plan"] == PLAN


def test_generator_preserves_feedback(
    generator_context,
):

    assert generator_context["previous_error"] == (
        "Check aggregation"
    )


def test_generator_excludes_empty_documents(
    generator_context,
):

    assert "" not in generator_context["retrieved_context"]


def test_planner_removes_duplicate_documents(
    monkeypatch,
):

    captured = {}

    def generate(**kwargs):

        captured["prompt"] = kwargs["user_prompt"]

        return json.dumps(PLAN)

    monkeypatch.setattr(
        planner.llm,
        "generate",
        generate,
    )

    result = planner.PlannerAgent().plan(
        question="Count customers",
        schema=SCHEMA,
        retrieved_documents=DOCUMENTS,
    )

    prompt = captured["prompt"]

    assert prompt.count(
        "Customer table information"
    ) == 1

    assert "Business rule: preserve customer records" in prompt

    assert "customer_id" in prompt

    assert result == PLAN


def test_orchestrator_requires_natural_language_retrieval():

    prompt = orchestrator.ORCHESTRATOR_SYSTEM_PROMPT

    assert "retrieval_query" in prompt

    assert "doğal dil" in prompt

    assert "SQL, SELECT veya WHERE" in prompt


def test_validator_preserves_independent_context(
    monkeypatch,
):

    captured = {}

    def generate(**kwargs):

        captured.update(
            json.loads(kwargs["user_prompt"])
        )

        return json.dumps({
            "decision": "accept",
            "reason": "Correct result",
            "next_action": "answer",
            "feedback": "",
        })

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        generate,
    )

    decision = (
        semantic_validator.SemanticValidatorAgent()
        .evaluate(
            question="Count customers",
            sql="SELECT COUNT(*) FROM customers",
            plan=PLAN,
            schema=SCHEMA,
            query_result={
                "success": True,
                "columns": ["COUNT(*)"],
                "rows": [[5]],
                "row_count": 1,
                "truncated": False,
            },
        )
    )

    assert captured["question"] == "Count customers"
    assert captured["schema"] == SCHEMA
    assert captured["plan"] == PLAN
    assert captured["query_result"]["rows"] == [[5]]

    assert decision.decision == "accept"


def test_answer_removes_redundant_metadata(
    monkeypatch,
):

    captured = {}

    def generate(**kwargs):

        captured.update(
            json.loads(kwargs["user_prompt"])
        )

        return "Result: 5"

    monkeypatch.setattr(
        answer_agent.llm,
        "generate",
        generate,
    )

    sql = "SELECT COUNT(*) FROM customers"

    answer_agent.AnswerAgent().answer(
        question="Count customers",
        sql=sql,
        query_result={
            "success": True,
            "sql": sql,
            "columns": ["COUNT(*)"],
            "rows": [[5]],
            "row_count": 1,
            "truncated": False,
            "execution_time_ms": 0.5,
        },
    )

    assert captured["executed_sql"] == sql

    result = captured["query_result"]

    assert "sql" not in result
    assert "execution_time_ms" not in result

    assert result["rows"] == [[5]]


def test_answer_preserves_duplicate_columns_and_null(
    monkeypatch,
):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "NULL results must not be reinterpreted by the model"
        )

    monkeypatch.setattr(
        answer_agent.llm,
        "generate",
        forbidden,
    )

    result = {
        "success": True,
        "columns": ["id", "id"],
        "rows": [[1, None]],
        "row_count": 1,
        "truncated": True,
    }

    answer = answer_agent.AnswerAgent().answer(
        question="List identifiers",
        sql="SELECT 1 AS id, NULL AS id",
        query_result=result,
    )

    assert "| id | id |" in answer
    assert "| 1 | NULL |" in answer
    assert "| 1 | 0 |" not in answer
    assert "Partial result preview" in answer

    assert result["columns"] == ["id", "id"]
    assert result["rows"] == [[1, None]]
