import json
import pytest

from backend.agents import semantic_validator
from backend.agents.semantic_validator import SemanticValidatorAgent
from backend.agents.validation_decision import ValidationDecision


@pytest.fixture
def evaluation_data():
    return {
        "question": "Tamamlanmis siparisleri listele.",
        "sql": "SELECT order_id FROM orders",
        "plan": {
            "required_tables": ["orders"],
            "filters": ["orders.status = 'completed'"],
        },
        "schema": {
            "orders": ["order_id", "status", "customer_id"],
        },
        "relationships": [
            {
                "from_table": "orders",
                "from_column": "customer_id",
                "to_table": "customers",
                "to_column": "customer_id",
            }
        ],
        "query_result": {
            "success": True,
            "columns": ["order_id"],
            "rows": [[1], [2]],
            "row_count": 2,
            "truncated": False,
        },
        "previous_error": "Onceki filtre hatasi",
    }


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
def test_semantic_validator_decisions(
    monkeypatch,
    evaluation_data,
    decision,
    action,
):
    def fake_generate(**kwargs):
        return json.dumps({
            "decision": decision,
            "reason": "Test gerekcesi",
            "next_action": action,
            "feedback": (
                "" if decision == "accept"
                else "Test geri bildirimi"
            ),
        })

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        fake_generate,
    )

    result = SemanticValidatorAgent().evaluate(
        **evaluation_data
    )

    assert isinstance(result, ValidationDecision)
    assert result.decision == decision
    assert result.next_action == action


def test_semantic_validator_receives_required_context(
    monkeypatch,
    evaluation_data,
):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)

        return json.dumps({
            "decision": "revise_sql",
            "reason": "Eksik filtre",
            "next_action": "generate",
            "feedback": "Durum filtresini ekle.",
        })

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        fake_generate,
    )

    result = SemanticValidatorAgent().evaluate(
        **evaluation_data
    )

    context = json.loads(captured["user_prompt"])

    assert context["question"] == evaluation_data["question"]
    assert context["candidate_sql"] == evaluation_data["sql"]
    assert context["plan"] == evaluation_data["plan"]
    assert context["schema"] == evaluation_data["schema"]
    assert context["relationships"] == evaluation_data["relationships"]
    assert context["previous_error"] == evaluation_data["previous_error"]
    assert context["query_result"]["rows"] == [[1], [2]]
    assert captured["temperature"] == 0.0
    assert result.decision == "revise_sql"


def test_semantic_validator_limits_result_sample(
    monkeypatch,
    evaluation_data,
):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)

        return json.dumps({
            "decision": "accept",
            "reason": "Test gerekcesi",
            "next_action": "answer",
            "feedback": "",
        })

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        fake_generate,
    )

    evaluation_data["query_result"] = {
        "success": True,
        "columns": ["value"],
        "rows": [["x" * 1000] for _ in range(20)],
        "row_count": 20,
        "truncated": True,
    }

    SemanticValidatorAgent().evaluate(
        **evaluation_data
    )

    context = json.loads(captured["user_prompt"])
    result = context["query_result"]

    assert len(result["rows"]) == 10
    assert len(result["rows"][0][0]) == 500
    assert result["row_count"] == 20
    assert result["truncated"] is True
    assert result["sampled"] is True


@pytest.mark.parametrize(
    "response",
    [
        "Bu bir JSON yaniti degildir.",
        "",
        '{"decision": "accept"}',
        json.dumps({
            "decision": "unknown",
            "reason": "Test",
            "next_action": "answer",
            "feedback": "",
        }),
        json.dumps({
            "decision": "revise_sql",
            "reason": "SQL hatali",
            "next_action": "answer",
            "feedback": "SQL duzeltilmeli.",
        }),
    ],
    ids=[
        "invalid_json",
        "empty_response",
        "missing_fields",
        "unknown_decision",
        "inconsistent_action",
    ],
)
def test_invalid_llm_response_returns_uncertain(
    monkeypatch,
    evaluation_data,
    response,
):
    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        lambda **kwargs: response,
    )

    result = SemanticValidatorAgent().evaluate(
        **evaluation_data
    )

    assert result.decision == "uncertain"
    assert result.next_action == "failure"
    assert result.reason
    assert result.feedback


@pytest.mark.parametrize(
    "exception",
    [
        TimeoutError("LLM timeout"),
        ConnectionError("LLM connection failed"),
    ],
    ids=["timeout", "connection_error"],
)
def test_llm_error_returns_uncertain(
    monkeypatch,
    evaluation_data,
    exception,
):
    def fake_generate(**kwargs):
        raise exception

    monkeypatch.setattr(
        semantic_validator.llm,
        "generate",
        fake_generate,
    )

    result = SemanticValidatorAgent().evaluate(
        **evaluation_data
    )

    assert result.decision == "uncertain"
    assert result.next_action == "failure"
    assert result.reason
    assert result.feedback
