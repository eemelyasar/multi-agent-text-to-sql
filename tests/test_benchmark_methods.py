import json
import pytest

from pathlib import Path

from evaluation import methods
from backend.sql_executor import execute_sql


@pytest.fixture
def mock_generator(monkeypatch):

    calls = []

    def generate(**kwargs):

        calls.append(kwargs)

        return "SELECT COUNT(*) FROM customers"

    monkeypatch.setattr(
        methods.llm,
        "generate",
        generate,
    )

    return calls


def test_four_methods_registered():

    assert len(methods.IMPLEMENTATIONS) == 4


def test_basic_llm_real_database(mock_generator):

    result = methods.run_method(
        "basic_llm",
        "Count customers",
    )

    assert result["success"] is True
    assert result["query_result"]["rows"] == [[5]]
    assert len(mock_generator) == 1

    context = json.loads(
        mock_generator[0]["user_prompt"]
    )

    assert "retrieved_context" not in context


def test_rag_llm(
    monkeypatch,
    mock_generator,
):

    monkeypatch.setattr(
        methods.SchemaAgent,
        "retrieve",
        lambda *args, **kwargs: {
            "retrieved_documents": [
                {"text": "Customer table context"}
            ]
        },
    )

    result = methods.run_method(
        "rag_llm",
        "Count customers",
    )

    assert result["success"] is True
    assert len(mock_generator) == 1

    context = json.loads(
        mock_generator[0]["user_prompt"]
    )

    assert context["retrieved_context"] == [
        "Customer table context"
    ]


def test_react_sql_error_recovery(monkeypatch):

    responses = iter([
        json.dumps({
            "action": "execute",
            "sql": "SELECT missing_column FROM customers",
        }),
        json.dumps({
            "action": "execute",
            "sql": "SELECT COUNT(*) FROM customers",
        }),
        json.dumps({
            "action": "finish",
            "sql": "SELECT COUNT(*) FROM customers",
        }),
    ])

    monkeypatch.setattr(
        methods.llm,
        "generate",
        lambda **kwargs: next(responses),
    )

    result = methods.run_method(
        "single_react",
        "Count customers",
    )

    assert result["success"] is True
    assert result["attempts"] == 2
    assert result["query_result"]["rows"] == [[5]]


def test_react_retrieval(monkeypatch):

    responses = iter([
        json.dumps({
            "action": "retrieve",
            "query": "customer table",
        }),
        json.dumps({
            "action": "finish",
            "sql": "SELECT COUNT(*) FROM customers",
        }),
    ])

    monkeypatch.setattr(
        methods.llm,
        "generate",
        lambda **kwargs: next(responses),
    )

    monkeypatch.setattr(
        methods.SchemaAgent,
        "retrieve",
        lambda *args, **kwargs: {
            "retrieved_documents": [
                {"text": "Customer schema"}
            ]
        },
    )

    result = methods.run_method(
        "single_react",
        "Count customers",
    )

    assert result["success"] is True


def test_react_action_budget(monkeypatch):

    monkeypatch.setattr(
        methods.llm,
        "generate",
        lambda **kwargs: '{"action":"unknown"}',
    )

    result = methods.run_method(
        "single_react",
        "Count customers",
    )

    assert result["success"] is False


def test_invalid_method():

    with pytest.raises(ValueError):

        methods.run_method(
            "unknown",
            "Count customers",
        )


def test_sql_cleaning():

    assert methods.clean_sql(
        "```sql\nSELECT 1;\n```"
    ) == "SELECT 1;"


def test_local_question_dataset():

    path = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "local_questions.json"
    )

    questions = json.loads(path.read_text())

    assert len(questions) == 15

    assert len({
        question["id"]
        for question in questions
    }) == 15

    for question in questions:

        result = execute_sql(
            question["reference_sql"],
            benchmark=True,
        )

        assert result["success"] is True

        assert not result.get("truncated")
