import sqlite3
from pathlib import Path

from backend.config import PROJECT_ROOT


DB_PATH = PROJECT_ROOT / "data" / "demo.db"


def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DB_PATH)

    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY,
            customer_name TEXT NOT NULL,
            city TEXT,
            segment TEXT
        );

        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT NOT NULL,
            category TEXT,
            unit_price REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            order_date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
        );

        CREATE TABLE IF NOT EXISTS order_items (
            order_item_id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            discount REAL DEFAULT 0,
            FOREIGN KEY (order_id)
                REFERENCES orders(order_id),
            FOREIGN KEY (product_id)
                REFERENCES products(product_id)
        );
        """
    )

    customer_count = connection.execute(
        "SELECT COUNT(*) FROM customers"
    ).fetchone()[0]

    if customer_count == 0:
        connection.executemany(
            """
            INSERT INTO customers
                (customer_id, customer_name, city, segment)
            VALUES (?, ?, ?, ?)
            """,
            [
                (1, "Ayşe Yılmaz", "İstanbul", "Bireysel"),
                (2, "Mehmet Demir", "Ankara", "Kurumsal"),
                (3, "Zeynep Kaya", "İzmir", "Bireysel"),
                (4, "Can Arslan", "Bursa", "Kurumsal"),
                (5, "Elif Çelik", "Antalya", "Bireysel"),
            ],
        )

    product_count = connection.execute(
        "SELECT COUNT(*) FROM products"
    ).fetchone()[0]

    if product_count == 0:
        connection.executemany(
            """
            INSERT INTO products
                (product_id, product_name, category, unit_price)
            VALUES (?, ?, ?, ?)
            """,
            [
                (1, "Laptop", "Elektronik", 25000),
                (2, "Telefon", "Elektronik", 18000),
                (3, "Kulaklık", "Aksesuar", 1500),
                (4, "Klavye", "Aksesuar", 900),
                (5, "Monitör", "Elektronik", 7000),
            ],
        )

    order_count = connection.execute(
        "SELECT COUNT(*) FROM orders"
    ).fetchone()[0]

    if order_count == 0:
        connection.executemany(
            """
            INSERT INTO orders
                (order_id, customer_id, order_date, status)
            VALUES (?, ?, ?, ?)
            """,
            [
                (1, 1, "2026-01-10", "completed"),
                (2, 2, "2026-01-15", "completed"),
                (3, 1, "2026-02-03", "completed"),
                (4, 3, "2026-02-12", "cancelled"),
                (5, 4, "2026-03-01", "completed"),
                (6, 5, "2026-03-05", "pending"),
            ],
        )

    item_count = connection.execute(
        "SELECT COUNT(*) FROM order_items"
    ).fetchone()[0]

    if item_count == 0:
        connection.executemany(
            """
            INSERT INTO order_items
                (order_item_id, order_id, product_id, quantity, discount)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (1, 1, 1, 1, 0),
                (2, 1, 3, 2, 0.05),
                (3, 2, 2, 1, 0),
                (4, 2, 4, 2, 0),
                (5, 3, 5, 1, 0.10),
                (6, 4, 1, 1, 0),
                (7, 5, 2, 2, 0.05),
                (8, 6, 3, 1, 0),
            ],
        )

    connection.commit()
    connection.close()

    print(f"Demo veritabanı oluşturuldu: {DB_PATH}")


if __name__ == "__main__":
    create_database()
