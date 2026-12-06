
# REVISION_V2_REACT_WORKFLOW

from backend.agents.react_generator import (
    ReactGenerationError,
    MAX_TOOL_STEPS,
    MAX_SQL_EXECUTIONS,
)

from backend.retrieval.context_budget import (
    rag_document_budget,
    rag_character_budget,
)

from typing import TypedDict, Any

from langgraph.graph import StateGraph, END

from backend.config import settings
from backend.agents.planner import PlannerAgent
from backend.agents.orchestrator import OrchestratorAgent
from backend.agents.schema_agent import (
    SchemaAgent,
    get_retrieval_parameters,
)
from backend.agents.sql_generator import SQLGeneratorAgent
from backend.agents.combined_validator import CombinedValidatorAgent
from backend.agents.answer_agent import AnswerAgent

from backend.llm_errors import LLMError

from functools import wraps
from time import perf_counter
from backend.usage_metrics import usage_scope, agent_scope


class AgentState(TypedDict, total=False):
    question: str
    plan: dict
    schema: dict
    retrieved_documents: list[dict]
    sql: str
    validation: dict
    answer: str
    error: str
    attempts: int
    success: bool

    original_question: str
    intent: str
    decision: str
    next_action: str
    feedback: str
    previous_error: str

    sql_history: list[str]
    decision_history: list[dict]
    error_history: list[str]
    agent_history: list[str]

    retrieval_attempts: int
    planning_attempts: int
    validation_attempts: int

    orchestrator_plan: dict
    relationships: list[dict]
    query_result: dict

    stop_reason: str
    tool_trace: list[dict]
    tool_steps: int
    tool_executions: int
    react_enabled: bool


def create_initial_state(question: str) -> AgentState:
    return {
        "question": question,
        "original_question": question,
        "plan": {},
        "schema": {},
        "retrieved_documents": [],
        "sql": "",
        "validation": {},
        "answer": "",
        "error": "",
        "attempts": 0,
        "success": False,
        "intent": "",
        "decision": "",
        "next_action": "",
        "feedback": "",
        "previous_error": "",
        "sql_history": [],
        "decision_history": [],
        "error_history": [],
        "agent_history": [],
        "retrieval_attempts": 0,
        "planning_attempts": 0,
        "validation_attempts": 0,
        "orchestrator_plan": {},
        "relationships": [],
        "query_result": {},
        "stop_reason": "",
        "tool_trace": [],
        "tool_steps": 0,
        "tool_executions": 0,
        "react_enabled": False,

    }


orchestrator_agent = OrchestratorAgent()
planner_agent = PlannerAgent()
schema_agent = SchemaAgent()
sql_generator_agent = SQLGeneratorAgent()
validator_agent = CombinedValidatorAgent()
answer_agent = AnswerAgent()



def measure_agent(agent_name: str):

    def decorate(function):

        @wraps(function)
        def measured(*args, **kwargs):

            with agent_scope(agent_name):

                return function(*args, **kwargs)

        return measured

    return decorate


@measure_agent("orchestrator")
def orchestrator_node(state: AgentState) -> dict:
    history = [
        *state.get("agent_history", []),
        "orchestrator",
    ]

    try:
        plan = orchestrator_agent.plan(
            question=state["original_question"],
            previous_plan=state.get("orchestrator_plan"),
            previous_sql=state.get("sql"),
            feedback=state.get("feedback"),
            decision_history=state.get("decision_history", []),
        )

        return {
            "orchestrator_plan": plan.model_dump(),
            "intent": plan.intent,
            "next_action": "schema",
            "agent_history": history,
            "success": False,
        }

    except LLMError:
        raise

    except RuntimeError:
        error = "Orchestrator calisma plani olusturamadi."

        return {
            "success": False,
            "decision": "uncertain",
            "next_action": "failure",
            "error": error,
            "stop_reason": "orchestration_failed",
            "error_history": [
                *state.get("error_history", []),
                error,
            ],
            "agent_history": history,
        }


def route_after_orchestration(state: AgentState) -> str:
    if state.get("next_action") == "schema":
        return "schema"

    return "failure"


def merge_retrieved_documents(
    previous_documents: list[dict],
    new_documents: list[dict],
) -> list[dict]:

    merged = {}

    for document in previous_documents:
        document_id = document.get("id")

        if document_id:
            merged[document_id] = dict(document)

    for document in new_documents:
        document_id = document.get("id")

        if document_id:
            merged[document_id] = dict(document)

    return list(merged.values())


MAX_RETRIEVAL_DOCUMENTS = 40
MAX_RETRIEVAL_CHARACTERS = 24000


def limit_retrieved_documents(
    documents: list[dict],
    max_documents: int = MAX_RETRIEVAL_DOCUMENTS,
    max_characters: int = MAX_RETRIEVAL_CHARACTERS,
) -> list[dict]:

    import json

    if max_documents <= 0 or max_characters < 2:
        return []

    priorities = {
        "business_rule_context": -1,
        "required_table": 0,
        "foreign_key_context": 1,
        "semantic_search": 2,
        "hybrid_search": 2,
        "relationship_expansion": 3,
    }

    ordered = sorted(
        documents,
        key=lambda doc: priorities.get(
            doc.get("retrieval_source", "semantic_search"),
            4,
        ),
    )

    selected = []

    for document in ordered:

        if len(selected) >= max_documents:
            break

        candidate = selected + [dict(document)]

        serialized = json.dumps(
            candidate,
            ensure_ascii=False,
            default=str,
        )

        if len(serialized) > max_characters:
            continue

        selected = candidate

    return selected


@measure_agent("schema")
def schema_node(state: AgentState) -> dict:

    orchestration = state.get("orchestrator_plan") or {}

    original_question = (
        state.get("original_question") or state["question"]
    )

    retrieval_query = orchestration.get("retrieval_query", "")
    entities = orchestration.get("required_entities", [])
    constraints = orchestration.get("constraints", [])

    query_parts = [original_question]

    if retrieval_query:
        query_parts.append(retrieval_query)

    if entities:
        query_parts.append("Varliklar: " + ", ".join(entities))

    if constraints:
        query_parts.append("Kosullar: " + ", ".join(constraints))

    if state.get("decision") in ("retrieve_more", "replan"):
        feedback = state.get("feedback")

        if feedback:
            query_parts.append("Validator geri bildirimi: " + feedback)

    search_question = "\n".join(query_parts)

    retrieval_parameters = get_retrieval_parameters(
        complexity=orchestration.get("complexity", "simple"),
        retrieval_attempts=state.get("retrieval_attempts", 0),
    )

    schema_result = schema_agent.retrieve(
        question=search_question,
        required_tables=entities,
        top_k=retrieval_parameters["top_k"],
        expansion_depth=retrieval_parameters["expansion_depth"],
        retrieval_method="hybrid_reranked",
    )

    return {
        "schema": schema_result["schema"],
        "retrieved_documents": limit_retrieved_documents(
            merge_retrieved_documents(
                state.get("retrieved_documents", []),
                schema_result["retrieved_documents"],
            ),
            max_documents=rag_document_budget(
                schema_result["schema"]
            ),
            max_characters=rag_character_budget(
                schema_result["schema"]
            ),
        ),
        "relationships": schema_result.get("relationships", []),
        "retrieval_attempts": (
            state.get("retrieval_attempts", 0) + 1
        ),
        "agent_history": [
            *state.get("agent_history", []),
            "schema",
        ],
    }


@measure_agent("planner")
def planner_node(state: AgentState) -> dict:
    plan = planner_agent.plan(
        question=state["question"],
        schema=state["schema"],
        retrieved_documents=state.get("retrieved_documents", []),
    )

    return {
        "plan": plan,
        "planning_attempts": (
            state.get("planning_attempts", 0) + 1
        ),
        "agent_history": [
            *state.get("agent_history", []),
            "planner",
        ],
    }


@measure_agent("generate")
def generator_node(state: AgentState) -> dict:
    attempts = state.get("attempts", 0) + 1

    tool_trace = list(state.get("tool_trace", []))
    tool_steps = state.get("tool_steps", 0)
    tool_executions = state.get("tool_executions", 0)

    if state.get("react_enabled"):

        previous_error = (
            str(state.get("error") or "")
            + "\nPrevious rejected SQL:\n"
            + str(state.get("sql") or "")
            if state.get("error")
            else None
        )

        try:

            generated = sql_generator_agent.generate_with_tools(
                question=state["question"],
                plan=state["plan"],
                schema=state["schema"],
                retrieved_documents=state.get(
                    "retrieved_documents", []
                ),
                previous_error=previous_error,
                max_steps=MAX_TOOL_STEPS - tool_steps,
                max_executions=(
                    MAX_SQL_EXECUTIONS - tool_executions
                ),
            )

        except ReactGenerationError as error:

            return {
                "sql": "",
                "success": False,
                "attempts": attempts,
                "decision": "uncertain",
                "next_action": "failure",
                "error": str(error),
                "stop_reason": "react_generation_failed",
                "query_result": {},
                "validation": {},
                "tool_trace": [
                    *tool_trace,
                    *[
                        {
                            **record,
                            "step": (
                                tool_steps
                                + record.get("step", 0)
                            ),
                            "attempt": attempts,
                        }
                        for record in error.trace
                    ],
                ],
                "tool_steps": tool_steps + error.steps,
                "tool_executions": (
                    tool_executions + error.executions
                ),
                "agent_history": [
                    *state.get("agent_history", []),
                    "generate",
                ],
            }

        sql = generated["sql"]

        tool_trace.extend(
            {
                **record,
                "step": (
                    tool_steps + record.get("step", 0)
                ),
                "attempt": attempts,
            }
            for record in generated["trace"]
        )

        tool_steps += generated["steps"]

        tool_executions += generated["executions"]

    else:

        sql = sql_generator_agent.generate(
            question=state["question"],
            plan=state["plan"],
            schema=state["schema"],
            retrieved_documents=state.get(
                "retrieved_documents",
                [],
            ),
            previous_error=(
                (
                    str(state.get("error") or "")
                    + "\\nPrevious rejected SQL:\\n"
                    + str(state.get("sql") or "")
                    + "\\nCorrect the reported issue. "
                    + "Do not repeat an unchanged rejected query."
                )
                if state.get("error")
                and state.get("sql")
                else state.get("error") or None
            ),
        )

    return {
        "sql": sql,
        "attempts": attempts,

        "tool_trace": tool_trace,
        "tool_steps": tool_steps,
        "tool_executions": tool_executions,
        "next_action": "validate",
        "error": "",
        "previous_error": (
            state.get("error")
            or state.get("previous_error", "")
        ),
        "sql_history": [
            *state.get("sql_history", []),
            sql,
        ],
        "agent_history": [
            *state.get("agent_history", []),
            "generate",
        ],
    }


@measure_agent("validate")
def validator_node(state: AgentState) -> dict:
    validation = validator_agent.validate(
        sql=state["sql"],
        question=state["original_question"],
        plan=state["plan"],
        previous_error=state.get("previous_error") or None,
    )

    decision = validation.get(
        "decision",
        "uncertain",
    )

    next_action = validation.get(
        "next_action",
        "failure",
    )

    feedback = validation.get("feedback") or ""

    decision_record = {
        "attempt": state.get("attempts", 0),
        "decision": decision,
        "next_action": next_action,
        "reason": validation.get("reason", ""),
        "feedback": feedback,
        "rule_valid": validation.get("rule_valid", False),
        "semantic_checked": validation.get(
            "semantic_checked", False
        ),
    }

    return {
        "validation": validation,
        "decision": decision,

        "tool_trace": [
            *state.get("tool_trace", []),
            {
                "agent": "validate",
                "tool": "independent_validator",
                "success": (
                    validation.get("valid", False)
                    and decision == "accept"
                ),
                "observation": (
                    "Candidate accepted."
                    if decision == "accept"
                    else "Candidate requires correction or review."
                ),
                "decision": decision,
                "next_action": next_action,
            },
        ],
        "next_action": next_action,
        "feedback": feedback,
        "decision_history": [
            *state.get("decision_history", []),
            decision_record,
        ],
        "success": (
            validation["valid"]
            and decision == "accept"
        ),
        "error": validation.get("error") or "",
        "query_result": (
            validation.get("result") or {}
            if validation["valid"] and decision == "accept"
            else {}
        ),
        "validation_attempts": (
            state.get("validation_attempts", 0) + 1
        ),
        "error_history": [
            *state.get("error_history", []),
            *(
                [validation["error"]]
                if validation.get("error")
                else []
            ),
        ],
        "agent_history": [
            *state.get("agent_history", []),
            "validate",
        ],
    }


@measure_agent("answer")
def answer_node(state: AgentState) -> dict:
    validation = state.get("validation") or {}
    query_result = state.get("query_result") or {}

    approved = (
        state.get("success") is True
        and state.get("decision") == "accept"
        and state.get("next_action") == "answer"
        and validation.get("valid") is True
        and validation.get("rule_valid") is True
        and validation.get("semantic_checked") is True
        and validation.get("decision") == "accept"
        and query_result.get("success") is True
        and query_result == validation.get("result")
    )

    if not approved:
        error = "Onaylanmamis SQL sonucu kullanilamaz."

        return {
            "answer": (
                "SQL sonucu gerekli dogrulamalardan "
                "gecmedigi icin yanit olusturulamadi."
            ),
            "success": False,
            "decision": "uncertain",
            "next_action": "failure",
            "query_result": {},
            "error": error,
            "stop_reason": "answer_guard_rejected",
            "error_history": [
                *state.get("error_history", []),
                error,
            ],
            "agent_history": [
                *state.get("agent_history", []),
                "answer_guard",
            ],
        }

    answer = answer_agent.answer(
        question=state["original_question"],
        sql=validation.get("sql") or state["sql"],
        query_result=query_result,
    )

    return {
        "answer": answer,
        "success": True,
        "stop_reason": "accepted",
        "agent_history": [
            *state.get("agent_history", []),
            "answer",
        ],
    }



@measure_agent("failure")
def failure_node(state: AgentState) -> dict:
    return {
        "answer": (
            "SQL sorgusu belirtilen deneme sayısı içinde "
            "doğrulanamadı.\n\n"
            f"Son hata: {state.get('error', 'Bilinmeyen hata')}"
        ),
        "success": False,
        "stop_reason": (
            state.get("stop_reason")
            or "validation_failed"
        ),
        "agent_history": [
            *state.get("agent_history", []),
            "failure",
        ],
    }


MAX_RETRIEVAL_ATTEMPTS = 3
MAX_PLANNING_ATTEMPTS = 3
MAX_ORCHESTRATOR_ATTEMPTS = 3


def retry_limit_reached(
    state: AgentState,
    action: str,
) -> bool:

    max_sql_attempts = settings.max_agent_iterations

    if state.get("attempts", 0) >= max_sql_attempts:
        return True

    if state.get("validation_attempts", 0) >= max_sql_attempts:
        return True

    if action in ("schema", "orchestrator"):

        if state.get("retrieval_attempts", 0) >= MAX_RETRIEVAL_ATTEMPTS:
            return True

        if state.get("planning_attempts", 0) >= MAX_PLANNING_ATTEMPTS:
            return True

    if action == "orchestrator":

        orchestration_count = state.get(
            "agent_history", []
        ).count("orchestrator")

        if orchestration_count >= MAX_ORCHESTRATOR_ATTEMPTS:
            return True

    return False


def route_after_validation(state: AgentState) -> str:
    decision = state.get("decision")
    next_action = state.get("next_action")
    success = state.get("success", False)

    allowed_actions = {
        "accept": "answer",
        "revise_sql": "generate",
        "retrieve_more": "schema",
        "replan": "orchestrator",
        "uncertain": "failure",
    }

    expected_action = allowed_actions.get(decision)

    if expected_action is None:
        return "failure"

    if next_action != expected_action:
        return "failure"

    if decision == "accept":
        return "answer" if success else "failure"

    if success:
        return "failure"

    if decision == "uncertain":
        return "failure"

    if retry_limit_reached(state, expected_action):
        return "failure"

    if expected_action == "generate":

        import sqlglot

        def signature(sql):

            try:

                return sqlglot.parse_one(
                    sql,
                    read="sqlite",
                ).sql(
                    dialect="sqlite",
                    normalize=True,
                )

            except Exception:

                return str(sql).strip()

        history = [
            sql
            for sql in state.get("sql_history", [])
            if isinstance(sql, str) and sql.strip()
        ]

        if (
            len(history) >= 2
            and signature(history[-1])
            == signature(history[-2])
        ):

            decisions = state.get(
                "decision_history", []
            )

            if (
                len(decisions) >= 2
                and decisions[-1].get("feedback")
                == decisions[-2].get("feedback")
                and not decisions[-1].get("rule_valid")
                and not decisions[-2].get("rule_valid")
            ):

                if retry_limit_reached(
                    state,
                    "orchestrator",
                ):

                    return "failure"

                return "orchestrator"

    return expected_action



def build_workflow():
    graph = StateGraph(AgentState)

    graph.add_node("orchestrator", orchestrator_node)
    graph.add_node("schema", schema_node)
    graph.add_node("planner", planner_node)
    graph.add_node("generate", generator_node)
    graph.add_node("validate", validator_node)
    graph.add_node("answer", answer_node)
    graph.add_node("failure", failure_node)

    graph.set_entry_point("orchestrator")

    graph.add_conditional_edges(
        "orchestrator",
        route_after_orchestration,
        {
            "schema": "schema",
            "failure": "failure",
        },
    )

    graph.add_edge("schema", "planner")
    graph.add_edge("planner", "generate")

    graph.add_conditional_edges(
        "generate",
        lambda state: (
            "failure"
            if state.get("stop_reason")
            == "react_generation_failed"
            else "validate"
        ),
        {
            "failure": "failure",
            "validate": "validate",
        },
    )


    graph.add_conditional_edges(
        "validate",
        route_after_validation,
        {
            "answer": "answer",
            "generate": "generate",
            "schema": "schema",
            "orchestrator": "orchestrator",
            "failure": "failure",
        },
    )

    graph.add_edge("answer", END)
    graph.add_edge("failure", END)

    return graph.compile()


workflow = build_workflow()


def get_workflow_recursion_limit() -> int:
    return max(
        25,
        2 * settings.max_agent_iterations
        + MAX_RETRIEVAL_ATTEMPTS
        + MAX_PLANNING_ATTEMPTS
        + MAX_ORCHESTRATOR_ATTEMPTS
        + 10,
    )


def _run_question(question: str, react_enabled: bool = False) -> dict[str, Any]:
    result = workflow.invoke(
        {
            **create_initial_state(question),
            "react_enabled": react_enabled,
        },
        config={
            "recursion_limit": get_workflow_recursion_limit(),
        },
    )

    success = result.get("success", False)
    validation = dict(result.get("validation") or {})

    if not success:
        validation.pop("result", None)

    return {
        "success": success,
        "question": question,
        "plan": result.get("plan"),
        "sql": result.get("sql"),
        "validation": validation,
        "answer": result.get("answer"),
        "attempts": result.get("attempts", 0),
        "error": result.get("error"),
        "decision": result.get("decision"),
        "next_action": result.get("next_action"),
        "stop_reason": result.get("stop_reason"),
        "intent": result.get("intent"),
        "orchestrator_plan": result.get("orchestrator_plan"),
        "query_result": (
            result.get("query_result", {})
            if success else {}
        ),
        "retrieval_attempts": result.get("retrieval_attempts", 0),
        "planning_attempts": result.get("planning_attempts", 0),
        "validation_attempts": result.get("validation_attempts", 0),
        "sql_history": result.get("sql_history", []),
        "decision_history": result.get("decision_history", []),
        "error_history": result.get("error_history", []),
        "agent_history": result.get("agent_history", []),

        "tool_trace": result.get("tool_trace", []),
        "tool_steps": result.get("tool_steps", 0),
        "tool_executions": result.get("tool_executions", 0),
    }



def run_question(question: str, *, react_enabled: bool = True) -> dict[str, Any]:

    started_at = perf_counter()

    with usage_scope() as metrics:

        def collect_metrics():

            return {
                **metrics.to_dict(),
                "total_duration_seconds": round(
                    perf_counter() - started_at,
                    6,
                ),
            }

        try:


            result = _run_question(
                question,
                react_enabled=react_enabled,
            )


        except Exception as error:

            error.workflow_metrics = collect_metrics()

            raise

        result["metrics"] = collect_metrics()

        return result
