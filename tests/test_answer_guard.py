import pytest

from backend import workflow


@pytest.fixture
def approved_state():
    state = workflow.create_initial_state("Orijinal soru")

    result = {
        "success": True,
        "columns": ["value"],
        "rows": [[1]],
        "row_count": 1,
        "truncated": False,
    }

    state.update({
        "success": True,
        "decision": "accept",
        "next_action": "answer",
        "sql": "SELECT 1",
        "query_result": result,
        "validation": {
            "valid": True,
            "rule_valid": True,
            "semantic_checked": True,
            "decision": "accept",
            "sql": "SELECT 1",
            "result": result,
        },
    })

    return state


@pytest.mark.parametrize(
    "field,value",
    [
        ("success", False),
        ("decision", "revise_sql"),
        ("next_action", "generate"),
    ],
)
def test_answer_rejects_invalid_state(
    monkeypatch,
    approved_state,
    field,
    value,
):
    def forbidden_call(**kwargs):
        pytest.fail("Onaysiz sonuc icin LLM cagrildi.")

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        forbidden_call,
    )

    approved_state[field] = value

    result = workflow.answer_node(approved_state)

    assert result["success"] is False
    assert result["stop_reason"] == "answer_guard_rejected"
    assert result["query_result"] == {}


@pytest.mark.parametrize(
    "field,value",
    [
        ("valid", False),
        ("rule_valid", False),
        ("semantic_checked", False),
        ("decision", "uncertain"),
    ],
)
def test_answer_rejects_invalid_validation(
    monkeypatch,
    approved_state,
    field,
    value,
):
    def forbidden_call(**kwargs):
        pytest.fail("Onaysiz sonuc icin LLM cagrildi.")

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        forbidden_call,
    )

    approved_state["validation"][field] = value

    result = workflow.answer_node(approved_state)

    assert result["success"] is False
    assert result["stop_reason"] == "answer_guard_rejected"


def test_answer_rejects_failed_query_result(
    monkeypatch,
    approved_state,
):
    def forbidden_call(**kwargs):
        pytest.fail("Basarisiz SQL sonucu kullanildi.")

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        forbidden_call,
    )

    approved_state["query_result"]["success"] = False

    result = workflow.answer_node(approved_state)

    assert result["success"] is False
    assert result["stop_reason"] == "answer_guard_rejected"


def test_answer_rejects_mismatched_result(
    monkeypatch,
    approved_state,
):
    def forbidden_call(**kwargs):
        pytest.fail("Eslesmeyen SQL sonucu kullanildi.")

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        forbidden_call,
    )

    approved_state["query_result"] = {
        "success": True,
        "rows": [[999]],
    }

    result = workflow.answer_node(approved_state)

    assert result["success"] is False
    assert result["stop_reason"] == "answer_guard_rejected"


def test_answer_uses_approved_result(
    monkeypatch,
    approved_state,
):
    captured = {}

    def fake_answer(**kwargs):
        captured.update(kwargs)
        return "Dogrulanmis test yaniti"

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        fake_answer,
    )

    approved_state["question"] = "Degistirilmis soru"

    result = workflow.answer_node(approved_state)

    assert result["success"] is True
    assert result["stop_reason"] == "accepted"
    assert captured["question"] == "Orijinal soru"
    assert captured["sql"] == "SELECT 1"
    assert captured["query_result"] == approved_state["query_result"]
