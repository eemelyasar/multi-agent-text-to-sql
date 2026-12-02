import csv
import io
import json

import pandas as pd


AGENT_LABELS = {
    "orchestrator": "Orchestrator",
    "schema": "Schema / RAG",
    "planner": "Planner",
    "generate": "SQL Generator",
    "validate": "Validator",
    "answer": "Answer Agent",
    "failure": "Failure Handler",
    "answer_guard": "Answer Guard",
}


def unique_column_names(columns):

    names = []
    used = set()

    for column in columns:

        base = str(column)
        name = base
        index = 2

        while name in used:

            name = f"{base} ({index})"
            index += 1

        names.append(name)
        used.add(name)

    return names


def result_to_dataframe(query_result):

    columns = query_result.get("columns", [])
    rows = query_result.get("rows", [])

    if not isinstance(columns, list):

        raise ValueError("Invalid result columns")

    if not isinstance(rows, list):

        raise ValueError("Invalid result rows")

    if any(
        not isinstance(row, (list, tuple))
        or len(row) != len(columns)
        for row in rows
    ):

        raise ValueError("Invalid result shape")

    return pd.DataFrame(
        rows,
        columns=unique_column_names(columns),
        dtype=object,
    )


def safe_csv_cell(value):

    if isinstance(value, str):

        stripped = value.lstrip()

        if stripped.startswith(
            ("=", "+", "-", "@", "\t", "\r")
        ):

            return "'" + value

    return value


def result_to_csv(query_result):

    result_to_dataframe(query_result)

    buffer = io.StringIO(newline="")

    writer = csv.writer(buffer)

    writer.writerow([
        safe_csv_cell(column)
        for column in query_result.get("columns", [])
    ])

    for row in query_result.get("rows", []):

        writer.writerow([
            safe_csv_cell(value)
            for value in row
        ])

    return buffer.getvalue().encode("utf-8-sig")


def result_to_json(result):

    return json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def metrics_to_dataframe(metrics):

    rows = []

    for name, values in metrics.get(
        "agents", {}
    ).items():

        rows.append({
            "Agent": AGENT_LABELS.get(name, name),
            "Executions": values.get("executions", 0),
            "Prompt Tokens": values.get("prompt_tokens", 0),
            "Completion Tokens": values.get(
                "completion_tokens", 0
            ),
            "Total Tokens": values.get("total_tokens", 0),
            "LLM Calls": values.get("llm_calls", 0),
            "Failed Calls": values.get("failed_calls", 0),
            "Duration (s)": values.get("duration_seconds", 0),
        })

    return pd.DataFrame(
        rows,
        columns=[
            "Agent",
            "Executions",
            "Prompt Tokens",
            "Completion Tokens",
            "Total Tokens",
            "LLM Calls",
            "Failed Calls",
            "Duration (s)",
        ],
    )
