from backend.agents.validator import SQLValidatorAgent


validator = SQLValidatorAgent()


def test_correct_filter_is_accepted():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'completed'
        """,
        question="Yalnızca tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is True


def test_wrong_filter_is_rejected():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'pending'
        """,
        question="Yalnızca tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is False
    assert "filtre" in result["error"].lower()


def test_missing_required_table_is_rejected():
    result = validator.validate(
        sql="SELECT customer_id FROM customers",
        question="Müşterilerin siparişlerini listele.",
        plan={
            "required_tables": ["customers", "orders"],
            "required_operations": ["JOIN"],
            "filters": [],
        },
    )

    assert result["valid"] is False
    assert "tablo" in result["error"].lower()


def test_missing_sum_is_rejected():
    result = validator.validate(
        sql="SELECT customer_id FROM customers",
        question="Müşterilere göre harcama değerlerini göster.",
        plan={
            "required_tables": ["customers"],
            "required_operations": ["SUM"],
            "filters": [],
        },
    )

    assert result["valid"] is False
    assert "SUM" in result["error"]


def test_missing_group_by_is_rejected():
    result = validator.validate(
        sql="""
            SELECT customer_id, SUM(quantity)
            FROM order_items
        """,
        question="Ürün miktarlarını topla.",
        plan={
            "required_tables": ["order_items"],
            "required_operations": ["GROUP BY"],
            "filters": [],
        },
    )

    assert result["valid"] is False
    assert "GROUP BY" in result["error"]


def test_or_bypass_filter_is_rejected():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'completed' OR 1 = 1
        """,
        question="Yalnızca tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is False


def test_unrequested_extra_filter_is_rejected():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'completed'
            AND order_id > 2
        """,
        question="Tüm tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is False


def test_date_range_is_accepted():
    result = validator.validate(
        sql="""
            SELECT order_id, order_date
            FROM orders
            WHERE order_date >= '2025-01-01'
            AND order_date < '2026-01-01'
        """,
        question="2025 yılına ait siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [
                "orders.order_date >= '2025-01-01'",
                "orders.order_date < '2026-01-01'",
            ],
        },
    )

    assert result["valid"] is True, result["error"]


def test_between_date_range_is_accepted():
    result = validator.validate(
        sql="""
            SELECT order_id, order_date
            FROM orders
            WHERE order_date BETWEEN '2025-01-01'
            AND '2025-12-31'
        """,
        question="2025 yılına ait siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [
                "orders.order_date BETWEEN '2025-01-01' AND '2025-12-31'",
            ],
        },
    )

    assert result["valid"] is True, result["error"]


def test_correct_limit_is_accepted():
    result = validator.validate(
        sql="SELECT order_id FROM orders ORDER BY order_id LIMIT 3",
        question="İlk 3 siparişi listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [],
            "limit": 3,
        },
    )

    assert result["valid"] is True, result["error"]


def test_wrong_limit_is_rejected():
    result = validator.validate(
        sql="SELECT order_id FROM orders ORDER BY order_id LIMIT 1",
        question="İlk 3 siparişi listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [],
            "limit": 3,
        },
    )

    assert result["valid"] is False


def test_missing_limit_is_rejected():
    result = validator.validate(
        sql="SELECT order_id FROM orders ORDER BY order_id",
        question="İlk 3 siparişi listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": [],
            "limit": 3,
        },
    )

    assert result["valid"] is False


def test_total_with_sum_is_accepted():
    result = validator.validate(
        sql="SELECT SUM(quantity) FROM order_items",
        question="Toplam ürün miktarını göster.",
        plan={
            "required_tables": ["order_items"],
            "required_operations": [],
            "filters": [],
        },
    )

    assert result["valid"] is True, result["error"]


def test_total_with_avg_is_rejected():
    result = validator.validate(
        sql="SELECT AVG(quantity) FROM order_items",
        question="Toplam ürün miktarını göster.",
        plan={
            "required_tables": ["order_items"],
            "required_operations": [],
            "filters": [],
        },
    )

    assert result["valid"] is False


def test_average_with_avg_is_accepted():
    result = validator.validate(
        sql="SELECT AVG(quantity) FROM order_items",
        question="Ortalama ürün miktarını göster.",
        plan={
            "required_tables": ["order_items"],
            "required_operations": ["AVG"],
            "filters": [],
        },
    )

    assert result["valid"] is True, result["error"]


def test_average_with_sum_is_rejected():
    result = validator.validate(
        sql="SELECT SUM(quantity) FROM order_items",
        question="Ortalama ürün miktarını göster.",
        plan={
            "required_tables": ["order_items"],
            "required_operations": ["AVG"],
            "filters": [],
        },
    )

    assert result["valid"] is False


def test_uppercase_filter_value_is_rejected():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'COMPLETED'
        """,
        question="Tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is False


def test_mixed_case_filter_value_is_rejected():
    result = validator.validate(
        sql="""
            SELECT order_id, status
            FROM orders
            WHERE status = 'Completed'
        """,
        question="Tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is False


def test_uppercase_column_name_is_accepted():
    result = validator.validate(
        sql="""
            SELECT ORDER_ID, STATUS
            FROM ORDERS
            WHERE STATUS = 'completed'
        """,
        question="Tamamlanmış siparişleri listele.",
        plan={
            "required_tables": ["orders"],
            "required_operations": [],
            "filters": ["orders.status = 'completed'"],
        },
    )

    assert result["valid"] is True, result["error"]


def test_correct_join_is_accepted():
    result = validator.validate(
        sql="""
            SELECT o.order_id, c.customer_name
            FROM orders AS o
            JOIN customers AS c
                ON o.customer_id = c.customer_id
        """,
        question="Siparişleri müşteri isimleriyle listele.",
        plan={
            "required_tables": ["orders", "customers"],
            "required_operations": ["JOIN"],
            "filters": [],
        },
    )

    assert result["valid"] is True, result["error"]


def test_wrong_join_key_is_rejected():
    result = validator.validate(
        sql="""
            SELECT o.order_id, c.customer_name
            FROM orders AS o
            JOIN customers AS c
                ON o.order_id = c.customer_id
        """,
        question="Siparişleri müşteri isimleriyle listele.",
        plan={
            "required_tables": ["orders", "customers"],
            "required_operations": ["JOIN"],
            "filters": [],
        },
    )

    assert result["valid"] is False


def test_cartesian_join_is_rejected():
    result = validator.validate(
        sql="""
            SELECT o.order_id, c.customer_name
            FROM orders AS o
            JOIN customers AS c ON 1 = 1
        """,
        question="Siparişleri müşteri isimleriyle listele.",
        plan={
            "required_tables": ["orders", "customers"],
            "required_operations": ["JOIN"],
            "filters": [],
        },
    )

    assert result["valid"] is False
