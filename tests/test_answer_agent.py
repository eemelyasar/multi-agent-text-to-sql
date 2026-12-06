import json

from backend.agents import answer_agent
from backend.sql_executor import execute_sql


def capture_answer_context(monkeypatch, result):
    captured = {}

    def fake_generate(system_prompt, user_prompt, temperature=0.0):
        captured["system_prompt"] = system_prompt
        captured["context"] = json.loads(user_prompt)
        return "Test yaniti"

    monkeypatch.setattr(
        answer_agent.llm,
        "generate",
        fake_generate,
    )

    answer = answer_agent.AnswerAgent().answer(
        question="Sonuclari goster.",
        sql="SELECT test",
        query_result=result,
    )

    assert answer == "Test yaniti"

    return captured


def test_answer_preserves_duplicate_columns(monkeypatch):
    result = execute_sql("SELECT 1 AS x, 2 AS x")

    captured = capture_answer_context(monkeypatch, result)
    data = captured["context"]["query_result"]

    assert data["columns"] == ["x", "x"]
    assert data["rows"] == [[1, 2]]


def test_answer_preserves_null_values(monkeypatch):
    result = execute_sql("SELECT NULL AS x")

    assert result["rows"] == [[None]]

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "NULL results must not require model interpretation"
        )

    monkeypatch.setattr(
        answer_agent.llm,
        "generate",
        forbidden,
    )

    answer = answer_agent.AnswerAgent().answer(
        question="Sonuclari goster.",
        sql="SELECT NULL AS x",
        query_result=result,
    )

    assert "| x |" in answer
    assert "| NULL |" in answer
    assert "| 0 |" not in answer
    assert "Değer yok" in answer


def test_answer_preserves_empty_results(monkeypatch):
    result = execute_sql("SELECT 1 AS x WHERE 1 = 0")

    captured = capture_answer_context(monkeypatch, result)

    assert captured["context"]["query_result"]["rows"] == []


def test_answer_has_truncation_instruction(monkeypatch):
    result = {
        "success": True,
        "columns": ["x"],
        "rows": [[1], [2]],
        "row_count": 2,
        "truncated": True,
    }

    captured = capture_answer_context(monkeypatch, result)

    assert captured["context"]["query_result"]["truncated"] is True
    assert "truncated" in captured["system_prompt"].lower()
