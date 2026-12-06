import sqlite3

import pytest

from backend.agents.validator import SQLValidatorAgent
from backend.sql_executor import execute_sql
from evaluation.database_context import use_database


@pytest.fixture
def controlled_database(tmp_path):

    database = tmp_path / "controlled.sqlite"

    connection = sqlite3.connect(database)

    try:

        connection.executescript("""
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL
        );

        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            unit_price REAL NOT NULL
        );

        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY(customer_id)
                REFERENCES customers(customer_id)
        );

        CREATE TABLE order_items (
            item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            FOREIGN KEY(order_id)
                REFERENCES orders(order_id),
            FOREIGN KEY(product_id)
                REFERENCES products(product_id)
        );

        INSERT INTO customers VALUES
            (1, 'Ayşe'),
            (2, 'Mehmet'),
            (3, 'Deniz');

        INSERT INTO products VALUES
            (1, 'Product A', 100),
            (2, 'Product B', 250),
            (3, 'Product C', 150);

        INSERT INTO orders VALUES
            (1, 1, '2026-01-31', 'completed'),
            (2, 1, '2026-02-01', 'pending'),
            (3, 2, '2026-02-28', 'cancelled'),
            (4, 2, '2026-03-01', 'completed');

        INSERT INTO order_items VALUES
            (1, 1, 1, 2),
            (2, 1, 2, 1),
            (3, 2, 3, 3),
            (4, 3, 1, 1);
        """)

        connection.commit()

    finally:

        connection.close()

    with use_database(database):

        yield database


def test_all_order_statuses(controlled_database):

    result = execute_sql(
        "SELECT COUNT(*) FROM orders"
    )

    assert result["success"]

    assert result["rows"] == [[4]]


def test_unrequested_status_changes_result(
    controlled_database,
):

    result = execute_sql(
        "SELECT COUNT(*) FROM orders "
        "WHERE status = 'completed'"
    )

    assert result["rows"] == [[2]]

    assert result["rows"] != [[4]]


def test_top_two_product_prices(
    controlled_database,
):

    result = execute_sql(
        "SELECT name, unit_price "
        "FROM products "
        "ORDER BY unit_price DESC LIMIT 2"
    )

    assert result["success"]

    assert result["row_count"] == 2

    assert result["rows"] == [
        ["Product B", 250],
        ["Product C", 150],
    ]


def test_wrong_limit_is_rejected(
    controlled_database,
):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT name, unit_price "
            "FROM products "
            "ORDER BY unit_price DESC LIMIT 3"
        ),
        question="En pahalı iki ürün",
        plan={
            "required_tables": ["products"],
            "required_operations": ["ORDER BY"],
            "filters": [],
            "limit": 2,
        },
    )

    assert not result["valid"]


def test_february_date_boundaries(
    controlled_database,
):

    result = execute_sql(
        "SELECT order_id FROM orders "
        "WHERE order_date >= '2026-02-01' "
        "AND order_date < '2026-03-01' "
        "ORDER BY order_id"
    )

    assert result["success"]

    assert result["rows"] == [[2], [3]]


def test_wrong_date_boundary_rejected(
    controlled_database,
):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT order_id FROM orders "
            "WHERE order_date >= '2026-02-01' "
            "AND order_date <= '2026-03-01'"
        ),
        question="Şubat 2026 siparişleri",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [
                "order_date >= '2026-02-01'",
                "order_date < '2026-03-01'",
            ],
            "limit": None,
        },
    )

    assert not result["valid"]


def test_customers_without_orders(
    controlled_database,
):

    result = execute_sql(
        "SELECT c.name FROM customers AS c "
        "WHERE NOT EXISTS ("
        "SELECT 1 FROM orders AS o "
        "WHERE o.customer_id = c.customer_id"
        ")"
    )

    assert result["success"]

    assert result["rows"] == [["Deniz"]]


def test_join_and_total(controlled_database):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT SUM(i.quantity * p.unit_price) "
            "FROM order_items AS i "
            "JOIN products AS p "
            "ON i.product_id = p.product_id"
        ),
        question="Toplam sipariş kalemi tutarı",
        plan={
            "required_tables": [
                "order_items", "products"
            ],
            "required_operations": ["JOIN", "SUM"],
            "filters": [],
            "limit": None,
        },
    )

    assert result["valid"]

    assert result["result"]["rows"] == [[1000]]


def test_wrong_join_key_rejected(
    controlled_database,
):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT SUM(i.quantity * p.unit_price) "
            "FROM order_items AS i "
            "JOIN products AS p "
            "ON i.order_id = p.product_id"
        ),
        question="Toplam sipariş kalemi tutarı",
        plan={
            "required_tables": [
                "order_items", "products"
            ],
            "required_operations": ["JOIN", "SUM"],
            "filters": [],
            "limit": None,
        },
    )

    assert not result["valid"]


def test_average_instead_of_sum_rejected(
    controlled_database,
):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT AVG(quantity) "
            "FROM order_items"
        ),
        question="Toplam miktar kaçtır?",
        plan={
            "required_tables": ["order_items"],
            "required_operations": ["SUM"],
            "filters": [],
            "limit": None,
        },
    )

    assert not result["valid"]


def test_empty_result_is_success(
    controlled_database,
):

    result = execute_sql(
        "SELECT order_id FROM orders "
        "WHERE order_date >= '2030-01-01'"
    )

    assert result["success"]

    assert result["rows"] == []

    assert result["row_count"] == 0


def test_invalid_column_is_rejected(
    controlled_database,
):

    result = SQLValidatorAgent().validate(
        sql=(
            "SELECT nonexistent_column "
            "FROM orders"
        ),
        question="Siparişleri göster",
        plan={},
    )

    assert not result["valid"]


def test_join_multiplication_detectable(
    controlled_database,
):

    correct = execute_sql(
        "SELECT COUNT(*) FROM orders"
    )

    multiplied = execute_sql(
        "SELECT COUNT(*) FROM orders AS o "
        "LEFT JOIN order_items AS i "
        "ON o.order_id = i.order_id"
    )

    assert correct["rows"] == [[4]]

    assert multiplied["rows"] == [[5]]

    assert correct["rows"] != multiplied["rows"]


def test_validator_rejects_unrequested_status_filter(
    controlled_database,
):

    plan = {
        "required_tables": ["orders"],
        "required_operations": ["COUNT"],
        "filters": [],
        "limit": None,
    }

    agent = SQLValidatorAgent()

    correct = agent.validate(
        sql="SELECT COUNT(*) FROM orders",
        question="Tüm siparişleri say",
        plan=plan,
    )

    incorrect = agent.validate(
        sql=(
            "SELECT COUNT(*) FROM orders "
            "WHERE status = 'completed'"
        ),
        question="Tüm siparişleri say",
        plan=plan,
    )

    assert correct["valid"]

    assert correct["result"]["rows"] == [[4]]

    assert not incorrect["valid"]
