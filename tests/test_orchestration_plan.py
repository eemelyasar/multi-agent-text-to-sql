import pytest

from pydantic import ValidationError
from backend.agents.orchestration_plan import OrchestrationPlan


@pytest.fixture
def valid_plan():
    return {
        "intent": "Toplam siparis sayisini hesapla.",
        "complexity": "simple",
        "retrieval_query": "Siparisler ve siparis numaralari",
        "required_entities": ["orders"],
        "constraints": ["COUNT"],
        "reasoning": "Tek tablo yeterli.",
    }


@pytest.mark.parametrize(
    "complexity",
    ["simple", "moderate", "complex"],
)
def test_valid_orchestration_plan(valid_plan, complexity):
    valid_plan["complexity"] = complexity

    result = OrchestrationPlan(**valid_plan)

    assert result.complexity == complexity
    assert result.required_entities == ["orders"]


def test_invalid_complexity_is_rejected(valid_plan):
    valid_plan["complexity"] = "unknown"

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)


def test_empty_intent_is_rejected(valid_plan):
    valid_plan["intent"] = "   "

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)


def test_empty_retrieval_query_is_rejected(valid_plan):
    valid_plan["retrieval_query"] = ""

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)


def test_extra_fields_are_rejected(valid_plan):
    valid_plan["unknown_field"] = True

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)


def test_entity_limit_is_enforced(valid_plan):
    valid_plan["required_entities"] = [
        str(i) for i in range(31)
    ]

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)


def test_missing_required_field_is_rejected(valid_plan):
    del valid_plan["reasoning"]

    with pytest.raises(ValidationError):
        OrchestrationPlan(**valid_plan)
