import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from frontend.api_client import (
    APIClient,
    APIClientError,
)

from frontend.presentation import (
    AGENT_LABELS,
    result_to_dataframe,
    result_to_csv,
    result_to_json,
    metrics_to_dataframe,
    trace_to_dataframe,
)


st.set_page_config(
    page_title="Text-to-SQL Multi-Agent System",
    page_icon="🗃️",
    layout="wide",
)


EXAMPLES = [
    "Toplam kaç müşteri var?",
    "Tamamlanmış sipariş sayısı kaçtır?",
    "Tamamlanmış siparişlerin toplam satış tutarı nedir?",
    "What is the average unit price of all products?",
    (
        "En fazla sipariş veren ilk 3 müşteriyi listele. "
        "Yalnızca müşteri adı ve sipariş sayısını göster. "
        "Sipariş sayıları eşitse müşteri ID'sine göre artan sırala."
    ),
    (
        "1 Ocak 2026 ile 28 Şubat 2026 tarihleri "
        "arasında tamamlanan sipariş sayısı kaçtır?"
    ),
]


DEFAULT_STATE = {
    "last_result": None,
    "last_error": None,
    "health_result": None,
    "schema_result": None,
    "question": "",
    "api_url": None,
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = value


def set_example():

    selection = st.session_state.get("example")

    if selection and selection != "Select an example":

        st.session_state.question = selection


def show_metrics(metrics):

    if not metrics:

        st.info("No performance metrics available.")
        return

    columns = st.columns(5)

    columns[0].metric(
        "Total Tokens",
        f"{metrics.get('total_tokens', 0):,}",
    )

    columns[1].metric(
        "Duration",
        f"{metrics.get('total_duration_seconds', 0):.2f} s",
    )

    columns[2].metric(
        "LLM Calls",
        metrics.get("llm_calls", 0),
    )

    columns[3].metric(
        "Successful Calls",
        metrics.get("successful_calls", 0),
    )

    columns[4].metric(
        "Failed Calls",
        metrics.get("failed_calls", 0),
    )

    if metrics.get("usage_missing_calls", 0):

        st.warning(
            "Token information is missing for one or "
            "more API calls. Reported usage is incomplete."
        )

    df = metrics_to_dataframe(metrics)

    if df.empty:

        return

    left, right = st.columns(2)

    with left:

        st.subheader("Token Usage by Agent")

        st.bar_chart(
            df.set_index("Agent")[
                ["Prompt Tokens", "Completion Tokens"]
            ]
        )

    with right:

        st.subheader("Execution Time by Agent")

        st.bar_chart(
            df.set_index("Agent")[["Duration (s)"]]
        )

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
    )


def show_error(error):

    st.error(error["message"])

    st.code(
        error.get("code", "UNKNOWN_ERROR"),
        language="text",
    )

    if error.get("status_code") is not None:

        st.caption(
            f"HTTP status: {error['status_code']}"
        )

    if error.get("retryable"):

        st.info(
            "This error may be temporary. "
            "You can submit the question again manually."
        )

    if error.get("metrics"):

        show_metrics(error["metrics"])


def show_workflow(result):

    # REVISION_V2_REACT_TRACE

    st.subheader("ReAct Tool Execution Trace")

    trace_columns = st.columns(2)

    trace_columns[0].metric(
        "ReAct Tool Steps",
        result.get("tool_steps", 0),
    )

    trace_columns[1].metric(
        "Candidate Executions",
        result.get("tool_executions", 0),
    )

    trace = trace_to_dataframe(result)

    if trace.empty:

        st.info("No ReAct tool trace available.")

    else:

        st.dataframe(
            trace,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Successful tool execution is not final "
            "approval. The independent Validator "
            "determines whether a result is accepted."
        )


    history = result.get("agent_history", [])

    st.subheader("Agent Execution History")

    if history:

        for index, agent in enumerate(history, start=1):

            st.write(
                f"{index:02d}. "
                f"{AGENT_LABELS.get(agent, agent)}"
            )

    else:

        st.info("No agent history available.")

    left, right = st.columns(2)

    with left:

        st.subheader("Orchestrator Plan")

        st.json(
            result.get("orchestrator_plan") or {}
        )

    with right:

        st.subheader("SQL Planner")

        st.json(result.get("plan") or {})

    st.subheader("SQL Generation History")

    for index, sql in enumerate(
        result.get("sql_history", []),
        start=1,
    ):

        with st.expander(
            f"SQL Attempt {index}",
            expanded=False,
        ):

            st.code(sql, language="sql")


def show_validation(result):

    validation = result.get("validation", {})

    columns = st.columns(3)

    columns[0].metric(
        "Final Decision",
        result.get("decision") or "-",
    )

    columns[1].metric(
        "Rule Validation",
        "Passed"
        if validation.get("rule_valid")
        else "Not passed",
    )

    columns[2].metric(
        "Semantic Check",
        "Completed"
        if validation.get("semantic_checked")
        else "Not completed",
    )

    if validation.get("reason"):

        st.write(validation["reason"])

    if validation.get("feedback"):

        st.warning(validation["feedback"])

    st.subheader("Decision History")

    for entry in result.get(
        "decision_history", []
    ):

        attempt = entry.get("attempt", 0)

        decision = entry.get(
            "decision",
            "unknown",
        )

        with st.expander(
            f"Attempt {attempt}: {decision}",
            expanded=True,
        ):

            st.json(entry)

    st.subheader("Error History")

    errors = result.get("error_history", [])

    if errors:

        for error in errors:

            st.warning(str(error))

    else:

        st.success("No recorded validation errors.")


def show_result(result):

    st.divider()

    st.subheader("Executed Question")

    st.write(result.get("question", ""))

    success = result.get("success") is True

    if success:

        st.success("SQL query validated successfully.")

    else:

        st.error(
            result.get("error")
            or "SQL query could not be validated."
        )

    columns = st.columns(4)

    columns[0].metric(
        "SQL Attempts",
        result.get("attempts", 0),
    )

    columns[1].metric(
        "Retrieval Attempts",
        result.get("retrieval_attempts", 0),
    )

    columns[2].metric(
        "Planning Attempts",
        result.get("planning_attempts", 0),
    )

    columns[3].metric(
        "Validation Attempts",
        result.get("validation_attempts", 0),
    )

    tabs = st.tabs([
        "Answer & Results",
        "Generated SQL",
        "Agent Workflow",
        "Validation",
        "Performance",
        "Raw Response",
    ])

    with tabs[0]:

        if success:

            st.subheader("Natural Language Answer")

            st.markdown(
                result.get("answer") or "",
                unsafe_allow_html=False,
            )

            query_result = result.get(
                "query_result", {}
            )

            st.subheader("SQL Query Result")

            if query_result.get("row_count", 0) == 0:

                st.info(
                    "Sorgu başarıyla çalıştırıldı. "
                    "Eşleşen kayıt bulunamadı."
                )


            if query_result.get("truncated"):

                st.warning(
                    "The application limited the "
                    "number of returned records."
                )

            st.caption(
                "Returned rows: "
                f"{query_result.get('row_count', 0)}"
            )

            try:

                df = result_to_dataframe(
                    query_result
                )

                st.dataframe(
                    df,
                    hide_index=True,
                    width="stretch",
                )

                st.download_button(
                    "Download CSV",
                    data=result_to_csv(
                        query_result
                    ),
                    file_name="query_result.csv",
                    mime="text/csv",
                )

            except ValueError:

                st.error(
                    "The result table has an "
                    "invalid structure."
                )

        else:

            st.warning(
                "Unapproved SQL results are not displayed."
            )

    with tabs[1]:

        sql = result.get("sql")

        if not success:

            st.warning(
                "The SQL shown below is a candidate "
                "query, not an approved result."
            )

        if sql:

            st.code(sql, language="sql")

        else:

            st.info("No SQL generated.")

    with tabs[2]:

        show_workflow(result)

    with tabs[3]:

        show_validation(result)

    with tabs[4]:

        show_metrics(
            result.get("metrics") or {}
        )

    with tabs[5]:

        st.json(result)

        st.download_button(
            "Download JSON",
            data=result_to_json(result),
            file_name="query_response.json",
            mime="application/json",
        )


st.title("Text-to-SQL Multi-Agent System")

st.caption(
    "Natural Language Querying · Hybrid RAG · "
    "Multi-Agent SQL Validation"
)


client = APIClient()

if st.session_state.api_url != client.base_url:

    st.session_state.api_url = client.base_url
    st.session_state.health_result = None
    st.session_state.schema_result = None
    st.session_state.last_result = None
    st.session_state.last_error = None


with st.sidebar:

    st.header("System Configuration")

    st.caption("Backend API")

    st.code(
        client.base_url,
        language="text",
    )

    if st.button(
        "Check API Connection",
        width="stretch",
    ):

        try:

            st.session_state.health_result = (
                client.health()
            )

        except APIClientError as error:

            st.session_state.health_result = {
                "status": "error",
                "message": str(error),
            }

    health = st.session_state.health_result

    if health:

        if health.get("status") == "ok":

            st.success("Backend connected")

            if health.get("llm_available"):

                st.info("LLM configuration available")

            else:

                st.warning("LLM not configured")

        else:

            st.error(
                health.get(
                    "message",
                    "Backend unavailable",
                )
            )

    else:

        st.caption("Connection not checked yet.")

    st.divider()

    st.header("Database Schema")

    if st.button(
        "Load / Refresh Schema",
        width="stretch",
    ):

        try:

            st.session_state.schema_result = (
                client.schema()
            )

        except APIClientError as error:

            st.session_state.schema_result = None

            st.error(str(error))

    schema_result = st.session_state.schema_result

    if schema_result:

        tables = schema_result.get("tables", [])

        st.metric("Database Tables", len(tables))

        for name, columns in schema_result.get(
            "schema", {}
        ).items():

            with st.expander(name):

                for column in columns:

                    pk = (
                        " [PK]"
                        if column.get("primary_key")
                        else ""
                    )

                    st.write(
                        f"{column.get('name')} — "
                        f"{column.get('type')}{pk}"
                    )

    st.divider()

    st.header("Architecture")

    for agent in [
        "orchestrator",
        "schema",
        "planner",
        "generate",
        "validate",
        "answer",
    ]:

        st.write(AGENT_LABELS[agent])

    st.caption(
        "Schema retrieval and rule validation "
        "include local, non-LLM operations."
    )


st.subheader("Natural Language Query")

st.selectbox(
    "Example Questions",
    ["Select an example"] + EXAMPLES,
    key="example",
    on_change=set_example,
)

with st.form("query_form"):

    question = st.text_area(
        "Ask your question",
        key="question",
        height=110,
        max_chars=1000,
        placeholder=(
            "Tamamlanmış sipariş sayısı kaçtır?"
        ),
    )

    submitted = st.form_submit_button(
        "Execute Query",
        type="primary",
        width="stretch",
    )


if submitted:

    st.session_state.last_result = None
    st.session_state.last_error = None

    try:

        with st.spinner(
            "Agents are processing your question..."
        ):

            st.session_state.last_result = (
                client.query(question)
            )

    except APIClientError as error:

        st.session_state.last_error = {
            "message": str(error),
            "code": error.code,
            "status_code": error.status_code,
            "retryable": error.retryable,
            "metrics": error.metrics,
        }


if st.button("Clear Results"):

    st.session_state.last_result = None
    st.session_state.last_error = None


if st.session_state.last_error:

    show_error(
        st.session_state.last_error
    )


if st.session_state.last_result:

    show_result(
        st.session_state.last_result
    )


st.divider()

st.caption(
    "Academic Text-to-SQL Research Prototype"
)
