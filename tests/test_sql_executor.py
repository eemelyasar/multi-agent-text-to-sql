import pytest
from backend.sql_executor import SQLExecutionError
from backend.sql_security import SQLSecurityError

from backend.sql_executor import execute_sql


def test_duplicate_column_names_preserve_values():
    result = execute_sql("SELECT 1 AS x, 2 AS x")

    assert result["success"] is True
    assert result["columns"] == ["x", "x"]
    assert result["rows"] == [[1, 2]]
    assert result["row_count"] == 1
    assert result["truncated"] is False


def test_normal_result_preserves_column_order():
    result = execute_sql("SELECT 10 AS a, 20 AS b")

    assert result["success"] is True
    assert result["columns"] == ["a", "b"]
    assert result["rows"] == [[10, 20]]
    assert result["row_count"] == 1


def test_null_value_is_preserved():
    result = execute_sql("SELECT NULL AS x, 2 AS y")

    assert result["success"] is True
    assert result["rows"] == [[None, 2]]


def make_rows_query(count):
    return f"""
        WITH RECURSIVE numbers(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1
            FROM numbers
            WHERE n < {count}
        )
        SELECT n FROM numbers ORDER BY n
    """


def test_result_below_row_limit():
    result = execute_sql(make_rows_query(199))

    assert result["success"] is True
    assert result["row_count"] == 199
    assert len(result["rows"]) == 199
    assert result["truncated"] is False


def test_result_exactly_at_row_limit():
    result = execute_sql(make_rows_query(200))

    assert result["success"] is True
    assert result["row_count"] == 200
    assert len(result["rows"]) == 200
    assert result["truncated"] is False


def test_result_above_row_limit():
    result = execute_sql(make_rows_query(201))

    assert result["success"] is True
    assert result["row_count"] == 200
    assert len(result["rows"]) == 200
    assert result["truncated"] is True
    assert result["rows"][0] == [1]
    assert result["rows"][-1] == [200]


def test_empty_result_is_preserved():
    result = execute_sql("SELECT 1 AS x WHERE 1 = 0")

    assert result["success"] is True
    assert result["columns"] == ["x"]
    assert result["rows"] == []
    assert result["row_count"] == 0
    assert result["truncated"] is False


def test_benchmark_returns_all_rows():
    result = execute_sql(
        make_rows_query(201),
        benchmark=True,
    )

    assert result["success"] is True
    assert result["row_count"] == 201
    assert len(result["rows"]) == 201
    assert result["truncated"] is False
    assert result["rows"][-1] == [201]


def test_benchmark_preserves_duplicate_columns():
    result = execute_sql(
        "SELECT 1 AS x, 2 AS x",
        benchmark=True,
    )

    assert result["success"] is True
    assert result["columns"] == ["x", "x"]
    assert result["rows"] == [[1, 2]]


def test_normal_mode_still_limits_rows():
    result = execute_sql(
        make_rows_query(201),
        benchmark=False,
    )

    assert result["row_count"] == 200
    assert result["truncated"] is True


def test_benchmark_exactly_at_safety_limit(monkeypatch):
    monkeypatch.setattr(
        "backend.sql_executor.BENCHMARK_MAX_ROWS",
        10,
    )

    result = execute_sql(
        make_rows_query(10),
        benchmark=True,
    )

    assert result["success"] is True
    assert result["row_count"] == 10
    assert result["truncated"] is False


def test_benchmark_above_safety_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(
        "backend.sql_executor.BENCHMARK_MAX_ROWS",
        10,
    )

    with pytest.raises(
        SQLExecutionError,
        match="Benchmark sonuc siniri asildi",
    ):
        execute_sql(
            make_rows_query(11),
            benchmark=True,
        )


def test_benchmark_does_not_bypass_sql_security():
    with pytest.raises(SQLSecurityError):
        execute_sql(
            "DELETE FROM orders",
            benchmark=True,
        )


def test_authorizer_allows_normal_select():
    result = execute_sql("SELECT ABS(-10) AS value")

    assert result["success"] is True
    assert result["rows"] == [[10]]


def test_authorizer_allows_recursive_cte():
    result = execute_sql(make_rows_query(5))

    assert result["success"] is True
    assert result["row_count"] == 5


def test_authorizer_blocks_attach(monkeypatch):
    monkeypatch.setattr(
        "backend.sql_executor.validate_sql",
        lambda sql: sql,
    )

    with pytest.raises(SQLExecutionError):
        execute_sql(
            "ATTACH DATABASE ':memory:' AS extra"
        )


def test_authorizer_blocks_pragma(monkeypatch):
    monkeypatch.setattr(
        "backend.sql_executor.validate_sql",
        lambda sql: sql,
    )

    with pytest.raises(SQLExecutionError):
        execute_sql("PRAGMA query_only")


@pytest.mark.parametrize("benchmark", [False, True])
def test_query_timeout_is_enforced(monkeypatch, benchmark):
    monkeypatch.setattr(
        "backend.sql_executor.QUERY_TIMEOUT_SECONDS",
        0,
    )

    sql = """
        WITH RECURSIVE numbers(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1
            FROM numbers
            WHERE n < 10000
        )
        SELECT SUM(n) FROM numbers
    """

    with pytest.raises(SQLExecutionError):
        execute_sql(sql, benchmark=benchmark)


def test_executor_works_after_timeout(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(
            "backend.sql_executor.QUERY_TIMEOUT_SECONDS",
            0,
        )

        sql = """
            WITH RECURSIVE numbers(n) AS (
                SELECT 1
                UNION ALL
                SELECT n + 1
                FROM numbers
                WHERE n < 10000
            )
            SELECT SUM(n) FROM numbers
        """

        with pytest.raises(SQLExecutionError):
            execute_sql(sql)

    result = execute_sql("SELECT 1 AS value")

    assert result["success"] is True
    assert result["rows"] == [[1]]


def test_small_text_result_is_allowed():
    result = execute_sql(
        "SELECT 'hello' AS value"
    )

    assert result["success"] is True
    assert result["rows"] == [["hello"]]


@pytest.mark.parametrize("benchmark", [False, True])
def test_oversized_cell_is_rejected(benchmark):
    with pytest.raises(SQLExecutionError):
        execute_sql(
            "SELECT zeroblob(2000000) AS large_value",
            benchmark=benchmark,
        )


@pytest.mark.parametrize("benchmark", [False, True])
def test_oversized_total_result_is_rejected(benchmark):
    sql = """
        WITH RECURSIVE numbers(n) AS (
            SELECT 1
            UNION ALL
            SELECT n + 1
            FROM numbers
            WHERE n < 20
        )
        SELECT hex(zeroblob(300000)) AS large_value
        FROM numbers
    """

    with pytest.raises(SQLExecutionError):
        execute_sql(sql, benchmark=benchmark)
