import pytest
from dataclasses import replace

from backend import workflow
from backend.agents.orchestration_plan import OrchestrationPlan


@pytest.fixture
def mocked_agents(monkeypatch):
    monkeypatch.setattr(
        workflow.orchestrator_agent,
        "plan",
        lambda **kwargs: OrchestrationPlan(
            intent="Siparisleri analiz et.",
            complexity="simple",
            retrieval_query="Siparis tablosu",
            required_entities=["orders"],
            constraints=[],
            reasoning="Test stratejisi",
        ),
    )

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        lambda **kwargs: {
            "schema": {"orders": ["order_id"]},
            "retrieved_documents": [],
        },
    )

    monkeypatch.setattr(
        workflow.planner_agent,
        "plan",
        lambda **kwargs: {
            "required_tables": ["orders"],
        },
    )

    monkeypatch.setattr(
        workflow.sql_generator_agent,
        "generate",
        lambda **kwargs: "SELECT order_id FROM orders",
    )

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        lambda **kwargs: "Dogrulanmis test yaniti",
    )


def make_validation(decision):
    actions = {
        "accept": "answer",
        "revise_sql": "generate",
        "retrieve_more": "schema",
        "replan": "orchestrator",
        "uncertain": "failure",
    }

    accepted = decision == "accept"

    return {
        "valid": accepted,
        "rule_valid": True,
        "semantic_checked": True,
        "decision": decision,
        "next_action": actions[decision],
        "reason": "Test gerekcesi",
        "feedback": "" if accepted else "Test geri bildirimi",
        "error": None if accepted else "Test geri bildirimi",
        "sql": "SELECT order_id FROM orders",
        "result": {
            "success": True,
            "columns": ["order_id"],
            "rows": [[1]],
            "row_count": 1,
            "truncated": False,
        },
    }


def invoke_workflow():
    return workflow.workflow.invoke(
        workflow.create_initial_state("Siparisleri goster.")
    )


def test_workflow_accepts_first_attempt(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation("accept"),
    )

    result = invoke_workflow()

    assert result["success"] is True
    assert result["attempts"] == 1
    assert result["stop_reason"] == "accepted"

    assert result["agent_history"] == [
        "orchestrator",
        "schema",
        "planner",
        "generate",
        "validate",
        "answer",
    ]


@pytest.mark.parametrize(
    "decision,expected_history",
    [
        (
            "revise_sql",
            ["generate", "validate", "answer"],
        ),
        (
            "retrieve_more",
            ["schema", "planner", "generate",
             "validate", "answer"],
        ),
        (
            "replan",
            ["orchestrator", "schema", "planner",
             "generate", "validate", "answer"],
        ),
    ],
)
def test_workflow_retry_paths(
    monkeypatch,
    mocked_agents,
    decision,
    expected_history,
):
    monkeypatch.setattr(
        workflow,
        "settings",
        replace(
            workflow.settings,
            max_agent_iterations=3,
        ),
    )

    decisions = iter([decision, "accept"])

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation(next(decisions)),
    )

    result = invoke_workflow()

    assert result["success"] is True
    assert result["attempts"] == 2
    assert result["validation_attempts"] == 2
    assert result["stop_reason"] == "accepted"

    assert result["agent_history"][5:] == expected_history

    assert [
        record["decision"]
        for record in result["decision_history"]
    ] == [decision, "accept"]


def test_workflow_stops_on_uncertain(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation("uncertain"),
    )

    result = invoke_workflow()

    assert result["success"] is False
    assert result["attempts"] == 1
    assert result["agent_history"][-1] == "failure"
    assert "answer" not in result["agent_history"]
    assert result["query_result"] == {}


def test_workflow_stops_at_sql_attempt_limit(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow,
        "settings",
        replace(
            workflow.settings,
            max_agent_iterations=3,
        ),
    )

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation("revise_sql"),
    )

    result = invoke_workflow()

    assert result["success"] is False
    assert result["attempts"] == 3
    assert result["validation_attempts"] == 3
    assert result["agent_history"][-1] == "failure"
    assert "answer" not in result["agent_history"]


def test_workflow_handles_orchestrator_failure(
    monkeypatch,
    mocked_agents,
):
    def fail_plan(**kwargs):
        raise RuntimeError("Test Orchestrator hatasi")

    monkeypatch.setattr(
        workflow.orchestrator_agent,
        "plan",
        fail_plan,
    )

    result = invoke_workflow()

    assert result["success"] is False
    assert result["attempts"] == 0
    assert result["stop_reason"] == "orchestration_failed"

    assert result["agent_history"] == [
        "orchestrator",
        "failure",
    ]


@pytest.mark.parametrize(
    "decision",
    ["retrieve_more", "replan"],
)
def test_workflow_stops_repeated_research(
    monkeypatch,
    mocked_agents,
    decision,
):
    monkeypatch.setattr(
        workflow,
        "settings",
        replace(
            workflow.settings,
            max_agent_iterations=10,
        ),
    )

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation(decision),
    )

    def forbidden_answer(**kwargs):
        pytest.fail(
            "Onaylanmamis sorgu icin Answer Agent calisti."
        )

    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        forbidden_answer,
    )

    result = invoke_workflow()

    assert result["success"] is False
    assert result["attempts"] == 3
    assert result["validation_attempts"] == 3
    assert result["retrieval_attempts"] == 3
    assert result["planning_attempts"] == 3
    assert result["query_result"] == {}
    assert result["agent_history"][-1] == "failure"

    orchestration_count = result[
        "agent_history"
    ].count("orchestrator")

    if decision == "replan":
        assert orchestration_count == 3
    else:
        assert orchestration_count == 1


def test_workflow_accepts_on_last_research_attempt(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow,
        "settings",
        replace(
            workflow.settings,
            max_agent_iterations=10,
        ),
    )

    decisions = iter([
        "retrieve_more",
        "retrieve_more",
        "accept",
    ])

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation(next(decisions)),
    )

    result = invoke_workflow()

    assert result["success"] is True
    assert result["attempts"] == 3
    assert result["retrieval_attempts"] == 3
    assert result["planning_attempts"] == 3
    assert result["stop_reason"] == "accepted"
    assert result["agent_history"][-1] == "answer"


def test_run_question_returns_approved_result(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation("accept"),
    )

    result = workflow.run_question("Siparisleri goster.", react_enabled=False)

    assert result["success"] is True
    assert result["decision"] == "accept"
    assert result["stop_reason"] == "accepted"
    assert result["query_result"]["rows"] == [[1]]
    assert result["validation"]["result"]["rows"] == [[1]]


def test_run_question_hides_rejected_result(
    monkeypatch,
    mocked_agents,
):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation("uncertain"),
    )

    result = workflow.run_question("Siparisleri goster.", react_enabled=False)

    assert result["success"] is False
    assert result["query_result"] == {}
    assert "result" not in result["validation"]
    assert result["decision"] == "uncertain"


def test_run_question_returns_execution_history(
    monkeypatch,
    mocked_agents,
):
    decisions = iter(["revise_sql", "accept"])

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: make_validation(next(decisions)),
    )

    result = workflow.run_question("Siparisleri goster.", react_enabled=False)

    assert result["attempts"] == 2
    assert result["validation_attempts"] == 2
    assert result["retrieval_attempts"] == 1
    assert result["planning_attempts"] == 1
    assert len(result["sql_history"]) == 2
    assert len(result["decision_history"]) == 2
    assert len(result["error_history"]) == 1
    assert result["agent_history"][-1] == "answer"


def test_recursion_limit_covers_agent_budget():
    minimum_required = (
        2 * workflow.settings.max_agent_iterations
        + workflow.MAX_RETRIEVAL_ATTEMPTS
        + workflow.MAX_PLANNING_ATTEMPTS
        + workflow.MAX_ORCHESTRATOR_ATTEMPTS
    )

    assert (
        workflow.get_workflow_recursion_limit()
        > minimum_required
    )


def test_recursion_limit_scales_with_settings(monkeypatch):
    monkeypatch.setattr(
        workflow,
        "settings",
        replace(
            workflow.settings,
            max_agent_iterations=20,
        ),
    )

    assert workflow.get_workflow_recursion_limit() >= 49


def test_run_question_passes_recursion_limit(monkeypatch):
    captured = {}

    def fake_invoke(state, config=None):
        captured["config"] = config
        return state

    monkeypatch.setattr(
        workflow.workflow,
        "invoke",
        fake_invoke,
    )

    workflow.run_question("Test sorusu")

    assert captured["config"]["recursion_limit"] == (
        workflow.get_workflow_recursion_limit()
    )
