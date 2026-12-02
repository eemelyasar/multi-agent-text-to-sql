import json
import pytest

from backend.agents import orchestrator
from backend.agents.orchestrator import OrchestratorAgent
from backend.agents.orchestration_plan import OrchestrationPlan


@pytest.fixture
def valid_response():
    return {
        "intent": "Toplam siparis sayisini hesapla.",
        "complexity": "simple",
        "retrieval_query": "Siparisler ve siparis numaralari",
        "required_entities": ["orders"],
        "constraints": ["COUNT"],
        "reasoning": "Tek tablo yeterli.",
    }


def test_orchestrator_creates_initial_plan(
    monkeypatch,
    valid_response,
):
    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        lambda **kwargs: json.dumps(valid_response),
    )

    result = OrchestratorAgent().plan(
        question="Toplam siparis sayisi nedir?"
    )

    assert isinstance(result, OrchestrationPlan)
    assert result.complexity == "simple"
    assert result.required_entities == ["orders"]


def test_orchestrator_preserves_original_question(
    monkeypatch,
    valid_response,
):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_response)

    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        fake_generate,
    )

    question = "Toplam siparis sayisi nedir?"

    OrchestratorAgent().plan(question=question)

    context = json.loads(captured["user_prompt"])

    assert context["question"] == question
    assert context["is_replanning"] is False
    assert context["previous_plan"] == {}
    assert captured["temperature"] == 0.0


def test_orchestrator_receives_replanning_context(
    monkeypatch,
    valid_response,
):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_response)

    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        fake_generate,
    )

    previous_plan = {
        "required_entities": ["customers"]
    }

    previous_sql = "SELECT COUNT(*) FROM customers"
    feedback = "Musteri degil, siparis sayisi hesaplanmali."

    history = [
        {
            "decision": "replan",
            "feedback": feedback,
        }
    ]

    OrchestratorAgent().plan(
        question="Toplam siparis sayisi nedir?",
        previous_plan=previous_plan,
        previous_sql=previous_sql,
        feedback=feedback,
        decision_history=history,
    )

    context = json.loads(captured["user_prompt"])

    assert context["is_replanning"] is True
    assert context["previous_plan"] == previous_plan
    assert context["previous_sql"] == previous_sql
    assert context["feedback"] == feedback
    assert context["decision_history"] == history


def test_orchestrator_limits_decision_history(
    monkeypatch,
    valid_response,
):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return json.dumps(valid_response)

    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        fake_generate,
    )

    history = [
        {"attempt": index}
        for index in range(10)
    ]

    OrchestratorAgent().plan(
        question="Test sorusu",
        decision_history=history,
    )

    context = json.loads(captured["user_prompt"])

    assert len(context["decision_history"]) == 5
    assert context["decision_history"] == history[-5:]


@pytest.mark.parametrize(
    "response",
    [
        "",
        "Gecersiz JSON",
        '{"intent": "Eksik plan"}',
        '{"complexity": "unknown"}',
    ],
)
def test_orchestrator_rejects_invalid_response(
    monkeypatch,
    response,
):
    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        lambda **kwargs: response,
    )

    with pytest.raises(RuntimeError):
        OrchestratorAgent().plan(
            question="Test sorusu"
        )


@pytest.mark.parametrize(
    "exception",
    [
        TimeoutError("LLM timeout"),
        ConnectionError("LLM connection failed"),
    ],
)
def test_orchestrator_handles_llm_error(
    monkeypatch,
    exception,
):
    def fake_generate(**kwargs):
        raise exception

    monkeypatch.setattr(
        orchestrator.llm,
        "generate",
        fake_generate,
    )

    with pytest.raises(RuntimeError):
        OrchestratorAgent().plan(
            question="Test sorusu"
        )
