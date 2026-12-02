import pytest

from backend.sql_security import validate_sql, SQLSecurityError


def test_select_is_allowed():
    sql = validate_sql("SELECT * FROM customers")
    assert "SELECT" in sql.upper()


def test_delete_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql("DELETE FROM customers")


def test_drop_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql("DROP TABLE customers")


def test_update_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql("UPDATE customers SET customer_name = 'Test'")


def test_insert_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql(
            "INSERT INTO customers (customer_name) VALUES ('Test')"
        )


def test_multiple_statements_are_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql(
            "SELECT * FROM customers; DELETE FROM customers"
        )


def test_empty_sql_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql("")


def test_union_is_allowed():
    sql = validate_sql(
        "SELECT customer_id FROM customers "
        "UNION SELECT customer_id FROM customers"
    )
    assert "UNION" in sql.upper()


def test_read_only_cte_is_allowed():
    sql = validate_sql("""
        WITH selected_orders AS (
            SELECT order_id FROM orders
        )
        SELECT * FROM selected_orders
    """)

    assert "SELECT" in sql.upper()


def test_nested_select_is_allowed():
    sql = validate_sql("""
        SELECT *
        FROM (
            SELECT order_id FROM orders
        ) AS selected_orders
    """)

    assert "SELECT" in sql.upper()


def test_attach_database_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql(
            "ATTACH DATABASE ':memory:' AS extra"
        )


def test_pragma_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql("PRAGMA query_only = OFF")


def test_load_extension_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql(
            "SELECT load_extension('test')"
        )


@pytest.mark.parametrize(
    "function_name",
    [
        "LOAD_EXTENSION",
        "Load_Extension",
        "readfile",
        "writefile",
        "eval",
        "fts3_tokenizer",
    ],
)
def test_blocked_sql_functions(function_name):
    with pytest.raises(SQLSecurityError):
        validate_sql(
            f"SELECT {function_name}('test')"
        )


def test_nested_blocked_function_is_rejected():
    with pytest.raises(SQLSecurityError):
        validate_sql(
            "SELECT (SELECT load_extension('test'))"
        )


def test_safe_function_is_allowed():
    sql = validate_sql("SELECT ABS(-10)")
    assert "ABS" in sql.upper()


def test_function_name_as_text_is_allowed():
    sql = validate_sql("SELECT 'load_extension' AS label")
    assert "SELECT" in sql.upper()
