import csv
import io
import json

import pytest

from frontend.presentation import (
    unique_column_names,
    result_to_dataframe,
    result_to_csv,
    result_to_json,
    metrics_to_dataframe,
)


def test_duplicate_column_names():

    assert unique_column_names(
        ["id", "id", "id"]
    ) == ["id", "id (2)", "id (3)"]


def test_duplicate_column_collision():

    names = unique_column_names(
        ["id", "id", "id (2)", "id"]
    )

    assert len(set(names)) == 4


def test_dataframe_preserves_null():

    df = result_to_dataframe({
        "columns": ["id", "value"],
        "rows": [[1, None]],
    })

    assert df.iloc[0, 0] == 1
    assert df.iloc[0, 1] is None


def test_dataframe_preserves_duplicate_columns():

    df = result_to_dataframe({
        "columns": ["id", "id"],
        "rows": [[1, 2]],
    })

    assert df.shape == (1, 2)
    assert df.iloc[0].tolist() == [1, 2]


def test_empty_dataframe():

    df = result_to_dataframe({
        "columns": ["customer_name"],
        "rows": [],
    })

    assert df.empty
    assert list(df.columns) == ["customer_name"]


@pytest.mark.parametrize(
    "result",
    [
        {"columns": ["a"], "rows": [[1, 2]]},
        {"columns": ["a"], "rows": ["invalid"]},
        {"columns": "invalid", "rows": []},
        {"columns": [], "rows": None},
    ],
)
def test_invalid_result_shape(result):

    with pytest.raises(ValueError):

        result_to_dataframe(result)


def test_csv_preserves_turkish_characters():

    data = result_to_csv({
        "columns": ["Müşteri"],
        "rows": [["Ayşe Yılmaz"]],
    })

    text = data.decode("utf-8-sig")

    assert "Ayşe Yılmaz" in text


def test_csv_preserves_duplicate_headers():

    data = result_to_csv({
        "columns": ["id", "id"],
        "rows": [[1, 2]],
    })

    rows = list(csv.reader(
        io.StringIO(data.decode("utf-8-sig"))
    ))

    assert rows[0] == ["id", "id"]
    assert rows[1] == ["1", "2"]


@pytest.mark.parametrize(
    "value",
    [
        "=1+1",
        "+1+1",
        "-1+1",
        "@SUM(1)",
        "  =1+1",
    ],
)
def test_csv_formula_protection(value):

    data = result_to_csv({
        "columns": ["value"],
        "rows": [[value]],
    })

    rows = list(csv.reader(
        io.StringIO(data.decode("utf-8-sig"))
    ))

    assert rows[1][0] == "'" + value


def test_csv_preserves_negative_numbers():

    data = result_to_csv({
        "columns": ["value"],
        "rows": [[-100]],
    })

    rows = list(csv.reader(
        io.StringIO(data.decode("utf-8-sig"))
    ))

    assert rows[1][0] == "-100"


def test_json_preserves_result():

    result = {
        "success": True,
        "rows": [[1, None, "Türkçe"]],
    }

    assert json.loads(
        result_to_json(result)
    ) == result


def test_agent_metrics_dataframe():

    df = metrics_to_dataframe({
        "agents": {
            "generate": {
                "executions": 2,
                "total_tokens": 300,
                "duration_seconds": 1.2,
            }
        }
    })

    assert df.iloc[0]["Agent"] == "SQL Generator"
    assert df.iloc[0]["Executions"] == 2
    assert df.iloc[0]["Total Tokens"] == 300


def test_empty_metrics_dataframe():

    assert metrics_to_dataframe({}).empty
