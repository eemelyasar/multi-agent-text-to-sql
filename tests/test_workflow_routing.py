import pytest

from backend import workflow


@pytest.mark.parametrize(
    "decision,action,success,expected",
    [
        ("accept", "answer", True, "answer"),
        ("revise_sql", "generate", False, "generate"),
        ("retrieve_more", "schema", False, "schema"),
        ("replan", "orchestrator", False, "orchestrator"),
        ("uncertain", "failure", False, "failure"),
    ],
)
def test_validation_decision_routing(
    decision,
    action,
    success,
    expected,
):
    state = workflow.create_initial_state("Test")

    state["decision"] = decision
    state["next_action"] = action
    state["success"] = success
    state["attempts"] = 0

    assert workflow.route_after_validation(state) == expected


@pytest.mark.parametrize(
    "decision,action",
    [
        ("revise_sql", "generate"),
        ("retrieve_more", "schema"),
        ("replan", "orchestrator"),
    ],
)
def test_iteration_limit_stops_retry(decision, action):
    state = workflow.create_initial_state("Test")

    state["decision"] = decision
    state["next_action"] = action
    state["success"] = False
    state["attempts"] = (
        workflow.settings.max_agent_iterations
    )

    assert workflow.route_after_validation(state) == "failure"


def test_accept_at_iteration_limit():
    state = workflow.create_initial_state("Test")

    state["decision"] = "accept"
    state["next_action"] = "answer"
    state["success"] = True
    state["attempts"] = (
        workflow.settings.max_agent_iterations
    )

    assert workflow.route_after_validation(state) == "answer"


def test_unknown_decision_stops_workflow():
    state = workflow.create_initial_state("Test")

    state["decision"] = "unknown"
    state["next_action"] = "generate"

    assert workflow.route_after_validation(state) == "failure"


def test_inconsistent_decision_stops_workflow():
    state = workflow.create_initial_state("Test")

    state["decision"] = "revise_sql"
    state["next_action"] = "answer"
    state["success"] = False

    assert workflow.route_after_validation(state) == "failure"


def test_unconfirmed_accept_stops_workflow():
    state = workflow.create_initial_state("Test")

    state["decision"] = "accept"
    state["next_action"] = "answer"
    state["success"] = False

    assert workflow.route_after_validation(state) == "failure"


@pytest.mark.parametrize(
    "decision,action",
    [
        ("revise_sql", "generate"),
        ("retrieve_more", "schema"),
        ("replan", "orchestrator"),
    ],
)
def test_validation_attempt_limit(decision, action):
    state = workflow.create_initial_state("Test")

    state["decision"] = decision
    state["next_action"] = action
    state["validation_attempts"] = (
        workflow.settings.max_agent_iterations
    )

    assert workflow.route_after_validation(state) == "failure"


@pytest.mark.parametrize(
    "decision,action",
    [
        ("retrieve_more", "schema"),
        ("replan", "orchestrator"),
    ],
)
def test_retrieval_attempt_limit(decision, action):
    state = workflow.create_initial_state("Test")

    state["decision"] = decision
    state["next_action"] = action
    state["retrieval_attempts"] = (
        workflow.MAX_RETRIEVAL_ATTEMPTS
    )

    assert workflow.route_after_validation(state) == "failure"


@pytest.mark.parametrize(
    "decision,action",
    [
        ("retrieve_more", "schema"),
        ("replan", "orchestrator"),
    ],
)
def test_planning_attempt_limit(decision, action):
    state = workflow.create_initial_state("Test")

    state["decision"] = decision
    state["next_action"] = action
    state["planning_attempts"] = (
        workflow.MAX_PLANNING_ATTEMPTS
    )

    assert workflow.route_after_validation(state) == "failure"


def test_orchestrator_attempt_limit():
    state = workflow.create_initial_state("Test")

    state["decision"] = "replan"
    state["next_action"] = "orchestrator"

    state["agent_history"] = (
        ["orchestrator"] * workflow.MAX_ORCHESTRATOR_ATTEMPTS
    )

    assert workflow.route_after_validation(state) == "failure"


def test_retrieval_allowed_below_limit():
    state = workflow.create_initial_state("Test")

    state["decision"] = "retrieve_more"
    state["next_action"] = "schema"

    state["retrieval_attempts"] = (
        workflow.MAX_RETRIEVAL_ATTEMPTS - 1
    )

    state["planning_attempts"] = (
        workflow.MAX_PLANNING_ATTEMPTS - 1
    )

    assert workflow.route_after_validation(state) == "schema"


def test_orchestrator_allowed_below_limit():
    state = workflow.create_initial_state("Test")

    state["decision"] = "replan"
    state["next_action"] = "orchestrator"

    state["agent_history"] = (
        ["orchestrator"]
        * (workflow.MAX_ORCHESTRATOR_ATTEMPTS - 1)
    )

    assert workflow.route_after_validation(state) == "orchestrator"


def test_accept_is_allowed_at_all_limits():
    state = workflow.create_initial_state("Test")

    state["decision"] = "accept"
    state["next_action"] = "answer"
    state["success"] = True

    state["attempts"] = workflow.settings.max_agent_iterations
    state["validation_attempts"] = (
        workflow.settings.max_agent_iterations
    )

    state["retrieval_attempts"] = workflow.MAX_RETRIEVAL_ATTEMPTS
    state["planning_attempts"] = workflow.MAX_PLANNING_ATTEMPTS

    state["agent_history"] = (
        ["orchestrator"] * workflow.MAX_ORCHESTRATOR_ATTEMPTS
    )

    assert workflow.route_after_validation(state) == "answer"


def test_sql_revision_allowed_when_retrieval_limit_reached():
    state = workflow.create_initial_state("Test")

    state["decision"] = "revise_sql"
    state["next_action"] = "generate"

    state["retrieval_attempts"] = workflow.MAX_RETRIEVAL_ATTEMPTS
    state["planning_attempts"] = workflow.MAX_PLANNING_ATTEMPTS

    assert workflow.route_after_validation(state) == "generate"
