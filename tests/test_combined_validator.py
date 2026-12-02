import pytest

from backend.agents import combined_validator
from backend.agents.combined_validator import CombinedValidatorAgent
from backend.agents.validation_decision import ValidationDecision


@pytest.fixture
def agent():
    return CombinedValidatorAgent()


@pytest.fixture
def valid_result():
    return {
        "valid": True,
        "sql": "SELECT 1 AS value",
        "error": None,
        "result": {
            "success": True,
            "columns": ["value"],
            "rows": [[1]],
            "row_count": 1,
            "truncated": False,
        },
    }


def test_rule_failure_skips_semantic_validator(
    monkeypatch,
    agent,
):
    monkeypatch.setattr(
        agent.rule_validator,
        "validate",
        lambda **kwargs: {
            "valid": False,
            "error": "Guvenlik kontrolu basarisiz.",
        },
    )

    def forbidden_call(**kwargs):
        pytest.fail(
            "Gecersiz SQL icin LLM cagrilmamali."
        )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        forbidden_call,
    )

    result = agent.validate(sql="DELETE FROM orders")

    assert result["valid"] is False
    assert result["rule_valid"] is False
    assert result["semantic_checked"] is False
    assert result["decision"] == "revise_sql"
    assert result["next_action"] == "generate"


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
def test_combined_validator_decision_routes(
    monkeypatch,
    agent,
    valid_result,
    decision,
    action,
):
    monkeypatch.setattr(
        agent.rule_validator,
        "validate",
        lambda **kwargs: valid_result,
    )

    monkeypatch.setattr(
        combined_validator,
        "get_schema",
        lambda: {"test": ["value"]},
    )

    monkeypatch.setattr(
        agent,
        "get_relationships",
        lambda: [],
    )

    def fake_evaluate(**kwargs):
        return ValidationDecision(
            decision=decision,
            reason="Test gerekcesi",
            next_action=action,
            feedback=(
                "" if decision == "accept"
                else "Test geri bildirimi"
            ),
        )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        fake_evaluate,
    )

    result = agent.validate(
        sql="SELECT 1 AS value",
        question="Degeri goster.",
        plan={},
    )

    assert result["rule_valid"] is True
    assert result["semantic_checked"] is True
    assert result["decision"] == decision
    assert result["next_action"] == action
    assert result["valid"] == (decision == "accept")


def test_combined_validator_passes_context(
    monkeypatch,
    agent,
    valid_result,
):
    captured = {}

    schema = {"test": ["value"]}
    relationships = [{"from_table": "test"}]
    plan = {"required_tables": ["test"]}

    monkeypatch.setattr(
        agent.rule_validator,
        "validate",
        lambda **kwargs: valid_result,
    )

    monkeypatch.setattr(
        combined_validator,
        "get_schema",
        lambda: schema,
    )

    monkeypatch.setattr(
        agent,
        "get_relationships",
        lambda: relationships,
    )

    def fake_evaluate(**kwargs):
        captured.update(kwargs)

        return ValidationDecision(
            decision="accept",
            reason="SQL dogru.",
            next_action="answer",
            feedback="",
        )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        fake_evaluate,
    )

    result = agent.validate(
        sql="SELECT 1 AS value",
        question="Degeri goster.",
        plan=plan,
        previous_error="Onceki sorgu hatasi",
    )

    assert result["valid"] is True
    assert captured["question"] == "Degeri goster."
    assert captured["sql"] == valid_result["sql"]
    assert captured["plan"] == plan
    assert captured["schema"] == schema
    assert captured["relationships"] == relationships
    assert captured["query_result"] == valid_result["result"]
    assert captured["previous_error"] == "Onceki sorgu hatasi"


def test_combined_validator_handles_semantic_error(
    monkeypatch,
    agent,
    valid_result,
):
    monkeypatch.setattr(
        agent.rule_validator,
        "validate",
        lambda **kwargs: valid_result,
    )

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

    def fake_evaluate(**kwargs):
        raise RuntimeError("Semantic validator error")

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        fake_evaluate,
    )

    result = agent.validate(sql="SELECT 1 AS value")

    assert result["valid"] is False
    assert result["decision"] == "uncertain"
    assert result["next_action"] == "failure"


def test_real_database_relationships(agent):
    relationships = agent.get_relationships()

    assert isinstance(relationships, list)

    assert any(
        relation["from_table"] == "orders"
        and relation["from_column"] == "customer_id"
        and relation["to_table"] == "customers"
        and relation["to_column"] == "customer_id"
        for relation in relationships
    )


def test_real_rule_validator_blocks_unsafe_sql(
    monkeypatch,
    agent,
):
    def forbidden_call(**kwargs):
        pytest.fail(
            "Guvensiz SQL icin LLM cagrilmamali."
        )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        forbidden_call,
    )

    result = agent.validate(
        sql="DELETE FROM orders",
        question="Siparisleri sil.",
        plan={},
    )

    assert result["valid"] is False
    assert result["rule_valid"] is False
    assert result["semantic_checked"] is False


def test_real_database_semantic_integration(
    monkeypatch,
    agent,
):
    captured = {}

    def fake_evaluate(**kwargs):
        captured.update(kwargs)

        return ValidationDecision(
            decision="accept",
            reason="SQL dogru.",
            next_action="answer",
            feedback="",
        )

    monkeypatch.setattr(
        agent.semantic_validator,
        "evaluate",
        fake_evaluate,
    )

    result = agent.validate(
        sql="SELECT order_id FROM orders LIMIT 1",
        question="Bir siparis numarasi goster.",
        plan={},
    )

    assert result["valid"] is True, result
    assert result["rule_valid"] is True
    assert result["semantic_checked"] is True
    assert result["decision"] == "accept"

    assert captured["query_result"]["success"] is True
    assert captured["query_result"]["columns"] == ["order_id"]
    assert "orders" in captured["schema"]
    assert len(captured["relationships"]) > 0
