from backend import workflow


def test_initial_state_contains_all_fields():
    state = workflow.create_initial_state("Test sorusu")

    assert set(state.keys()) == set(
        workflow.AgentState.__annotations__.keys()
    )

    assert len(state) == 31
    assert state["tool_trace"] == []
    assert state["tool_steps"] == 0
    assert state["tool_executions"] == 0
    assert state["react_enabled"] is False


def test_initial_state_preserves_original_question():
    question = "Toplam siparis sayisi nedir?"

    state = workflow.create_initial_state(question)

    assert state["question"] == question
    assert state["original_question"] == question


def test_initial_state_counters_are_zero():
    state = workflow.create_initial_state("Test")

    assert state["attempts"] == 0
    assert state["retrieval_attempts"] == 0
    assert state["planning_attempts"] == 0
    assert state["validation_attempts"] == 0
    assert state["success"] is False


def test_initial_state_histories_are_empty():
    state = workflow.create_initial_state("Test")

    assert state["sql_history"] == []
    assert state["decision_history"] == []
    assert state["error_history"] == []
    assert state["agent_history"] == []


def test_initial_states_are_independent():
    first = workflow.create_initial_state("Ilk soru")
    second = workflow.create_initial_state("Ikinci soru")

    first["sql_history"].append("SELECT 1")
    first["decision_history"].append({"decision": "accept"})
    first["error_history"].append("Test hatasi")
    first["agent_history"].append("planner")
    first["plan"]["test"] = True
    first["attempts"] = 3

    assert second["sql_history"] == []
    assert second["decision_history"] == []
    assert second["error_history"] == []
    assert second["agent_history"] == []
    assert second["plan"] == {}
    assert second["attempts"] == 0


def test_planner_preserves_sql_attempts(monkeypatch):
    monkeypatch.setattr(
        workflow.planner_agent,
        "plan",
        lambda **kwargs: {"required_tables": ["orders"]},
    )

    state = workflow.create_initial_state("Test")

    state["attempts"] = 3
    state["planning_attempts"] = 2

    updates = workflow.planner_node(state)
    updated_state = {**state, **updates}

    assert updated_state["attempts"] == 3
    assert updated_state["planning_attempts"] == 3


def test_planner_preserves_previous_error(monkeypatch):
    monkeypatch.setattr(
        workflow.planner_agent,
        "plan",
        lambda **kwargs: {},
    )

    state = workflow.create_initial_state("Test")

    state["error"] = "Onceki SQL hatasi"
    state["previous_error"] = "Onceki dogrulama hatasi"

    updates = workflow.planner_node(state)
    updated_state = {**state, **updates}

    assert updated_state["error"] == "Onceki SQL hatasi"
    assert updated_state["previous_error"] == "Onceki dogrulama hatasi"


def test_schema_updates_history_and_counter(monkeypatch):
    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        lambda **kwargs: {
            "schema": {"orders": ["order_id"]},
            "retrieved_documents": [],
        },
    )

    state = workflow.create_initial_state("Test")
    state["retrieval_attempts"] = 1

    updates = workflow.schema_node(state)

    assert updates["retrieval_attempts"] == 2
    assert updates["agent_history"] == ["schema"]
    assert state["agent_history"] == []


def test_planner_updates_agent_history(monkeypatch):
    monkeypatch.setattr(
        workflow.planner_agent,
        "plan",
        lambda **kwargs: {},
    )

    state = workflow.create_initial_state("Test")
    state["agent_history"] = ["schema"]

    updates = workflow.planner_node(state)

    assert updates["planning_attempts"] == 1
    assert updates["agent_history"] == [
        "schema",
        "planner",
    ]


def test_generator_updates_sql_history(monkeypatch):
    monkeypatch.setattr(
        workflow.sql_generator_agent,
        "generate",
        lambda **kwargs: "SELECT 2",
    )

    state = workflow.create_initial_state("Test")
    state["attempts"] = 1
    state["sql_history"] = ["SELECT 1"]

    updates = workflow.generator_node(state)

    assert updates["attempts"] == 2
    assert updates["sql_history"] == [
        "SELECT 1",
        "SELECT 2",
    ]

    assert state["sql_history"] == ["SELECT 1"]


def test_generator_preserves_previous_error(monkeypatch):
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "SELECT 1"

    monkeypatch.setattr(
        workflow.sql_generator_agent,
        "generate",
        fake_generate,
    )

    state = workflow.create_initial_state("Test")
    state["error"] = "Eksik filtre"

    updates = workflow.generator_node(state)

    assert captured["previous_error"] == "Eksik filtre"
    assert updates["previous_error"] == "Eksik filtre"
    assert updates["error"] == ""


def test_validator_updates_error_history(monkeypatch):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: {
            "valid": False,
            "error": "Yanlis JOIN",
        },
    )

    state = workflow.create_initial_state("Test")
    state["validation_attempts"] = 1
    state["error_history"] = ["Eksik filtre"]

    updates = workflow.validator_node(state)

    assert updates["validation_attempts"] == 2
    assert updates["error_history"] == [
        "Eksik filtre",
        "Yanlis JOIN",
    ]
    assert updates["success"] is False
    assert updates["agent_history"] == ["validate"]


def test_validator_preserves_query_result(monkeypatch):
    query_result = {
        "success": True,
        "columns": ["value"],
        "rows": [[1]],
        "row_count": 1,
        "truncated": False,
    }

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: {
            "valid": True,
            "error": None,
            "result": query_result,
            "decision": "accept",
            "next_action": "answer",
            "reason": "SQL dogru.",
            "feedback": "",
            "rule_valid": True,
            "semantic_checked": True,
        },
    )

    state = workflow.create_initial_state("Test")

    updates = workflow.validator_node(state)

    assert updates["query_result"] == query_result
    assert updates["validation_attempts"] == 1
    assert updates["success"] is True
    assert updates["error_history"] == []


def test_answer_records_stop_reason(monkeypatch):
    monkeypatch.setattr(
        workflow.answer_agent,
        "answer",
        lambda **kwargs: "Test yaniti",
    )

    state = workflow.create_initial_state("Test")

    state["success"] = True
    state["decision"] = "accept"
    state["next_action"] = "answer"
    state["query_result"] = {
        "success": True,
        "columns": ["value"],
        "rows": [[1]],
    }
    state["validation"] = {
        "valid": True,
        "rule_valid": True,
        "semantic_checked": True,
        "decision": "accept",
        "result": state["query_result"],
    }

    updates = workflow.answer_node(state)

    assert updates["success"] is True
    assert updates["stop_reason"] == "accepted"
    assert updates["agent_history"] == ["answer"]


def test_failure_records_stop_reason():
    state = workflow.create_initial_state("Test")
    state["error"] = "Dogrulama hatasi"

    updates = workflow.failure_node(state)

    assert updates["success"] is False
    assert updates["stop_reason"] == "validation_failed"
    assert updates["agent_history"] == ["failure"]
    assert "Dogrulama hatasi" in updates["answer"]


def test_validator_records_decision_history(monkeypatch):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: {
            "valid": False,
            "decision": "revise_sql",
            "next_action": "generate",
            "reason": "Eksik filtre",
            "feedback": "Durum filtresi eklenmeli.",
            "error": "Eksik filtre",
            "rule_valid": True,
            "semantic_checked": True,
        },
    )

    state = workflow.create_initial_state("Test")
    state["attempts"] = 2
    state["decision_history"] = [
        {"attempt": 1, "decision": "revise_sql"}
    ]

    updates = workflow.validator_node(state)

    assert len(updates["decision_history"]) == 2
    assert len(state["decision_history"]) == 1

    record = updates["decision_history"][-1]

    assert record["attempt"] == 2
    assert record["decision"] == "revise_sql"
    assert record["next_action"] == "generate"
    assert record["rule_valid"] is True
    assert record["semantic_checked"] is True


def test_validator_rejected_result_is_not_exposed(monkeypatch):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: {
            "valid": False,
            "decision": "revise_sql",
            "next_action": "generate",
            "feedback": "SQL kullanici istegine uygun degil.",
            "result": {
                "success": True,
                "columns": ["value"],
                "rows": [[100]],
            },
        },
    )

    state = workflow.create_initial_state("Test")

    updates = workflow.validator_node(state)

    assert updates["success"] is False
    assert updates["query_result"] == {}


def test_validator_missing_decision_is_not_accepted(monkeypatch):
    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        lambda **kwargs: {
            "valid": True,
            "result": {
                "success": True,
                "rows": [[1]],
            },
        },
    )

    state = workflow.create_initial_state("Test")

    updates = workflow.validator_node(state)

    assert updates["success"] is False
    assert updates["decision"] == "uncertain"
    assert updates["next_action"] == "failure"
    assert updates["query_result"] == {}


def test_validator_receives_original_context(monkeypatch):
    captured = {}

    def fake_validate(**kwargs):
        captured.update(kwargs)

        return {
            "valid": False,
            "decision": "replan",
            "next_action": "orchestrator",
            "feedback": "Plan yeniden olusturulmali.",
        }

    monkeypatch.setattr(
        workflow.validator_agent,
        "validate",
        fake_validate,
    )

    state = workflow.create_initial_state("Orijinal soru")
    state["question"] = "Degistirilmis arastirma sorusu"
    state["previous_error"] = "Onceki SQL hatasi"
    state["sql"] = "SELECT 1"

    updates = workflow.validator_node(state)

    assert captured["question"] == "Orijinal soru"
    assert captured["previous_error"] == "Onceki SQL hatasi"
    assert captured["sql"] == "SELECT 1"
    assert updates["decision"] == "replan"
    assert updates["next_action"] == "orchestrator"


def test_schema_receives_orchestrator_context(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state(
        "Toplam siparis sayisi nedir?"
    )

    state["orchestrator_plan"] = {
        "retrieval_query": "Siparis tablosu arastirmasi",
        "required_entities": ["orders", "customers"],
        "constraints": ["COUNT", "2026"],
    }

    workflow.schema_node(state)

    question = captured["question"]

    assert "Toplam siparis sayisi nedir?" in question
    assert "Siparis tablosu arastirmasi" in question
    assert "orders" in question
    assert "customers" in question
    assert "COUNT" in question
    assert "2026" in question


def test_schema_receives_retrieval_feedback(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state("Test sorusu")

    state["decision"] = "retrieve_more"
    state["feedback"] = "Musteri tablosu iliskilerini arastir."

    workflow.schema_node(state)

    assert state["feedback"] in captured["question"]


def test_schema_receives_replanning_feedback(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state("Test sorusu")

    state["decision"] = "replan"
    state["feedback"] = "Siparis detaylarini arastir."

    workflow.schema_node(state)

    assert state["feedback"] in captured["question"]


def test_schema_preserves_original_question(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state(
        "Orijinal kullanici sorusu"
    )

    state["question"] = "Degistirilmis soru"

    workflow.schema_node(state)

    assert "Orijinal kullanici sorusu" in captured["question"]
    assert "Degistirilmis soru" not in captured["question"]


def test_schema_works_without_orchestrator_plan(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state("Test sorusu")

    workflow.schema_node(state)

    assert captured["question"] == "Test sorusu"


def test_schema_ignores_sql_revision_feedback(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {},
            "retrieved_documents": [],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    state = workflow.create_initial_state("Test sorusu")

    state["decision"] = "revise_sql"
    state["feedback"] = "SQL filtresini duzelt."

    workflow.schema_node(state)

    assert state["feedback"] not in captured["question"]
