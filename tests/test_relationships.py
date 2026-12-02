import sqlite3
import pytest

from backend import db


def test_real_database_relationships():
    relationships = db.get_relationships()

    actual = {
        (
            relation["from_table"],
            relation["from_column"],
            relation["to_table"],
            relation["to_column"],
        )
        for relation in relationships
    }

    expected = {
        ("order_items", "product_id", "products", "product_id"),
        ("order_items", "order_id", "orders", "order_id"),
        ("orders", "customer_id", "customers", "customer_id"),
    }

    assert actual == expected


def test_relationship_metadata_is_preserved():
    relationships = db.get_relationships()

    required_fields = {
        "from_table",
        "from_column",
        "to_table",
        "to_column",
        "relationship_id",
        "sequence",
        "on_update",
        "on_delete",
    }

    for relation in relationships:
        assert required_fields.issubset(relation)


def test_relationships_close_connection(monkeypatch):
    connection = db.get_connection()

    monkeypatch.setattr(
        db,
        "get_connection",
        lambda: connection,
    )

    db.get_relationships()

    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_database_without_foreign_keys(monkeypatch):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row

    connection.execute(
        "CREATE TABLE sample (id INTEGER PRIMARY KEY)"
    )

    monkeypatch.setattr(
        db,
        "get_connection",
        lambda: connection,
    )

    assert db.get_relationships() == []


def test_composite_foreign_key_is_preserved(monkeypatch):
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row

    connection.execute(
        "CREATE TABLE parent ("
        "id INTEGER, "
        "region INTEGER, "
        "PRIMARY KEY (id, region))"
    )

    connection.execute(
        "CREATE TABLE child ("
        "parent_id INTEGER, "
        "parent_region INTEGER, "
        "FOREIGN KEY (parent_id, parent_region) "
        "REFERENCES parent (id, region))"
    )

    monkeypatch.setattr(
        db,
        "get_connection",
        lambda: connection,
    )

    relationships = db.get_relationships()

    assert len(relationships) == 2

    assert relationships[0]["relationship_id"] == (
        relationships[1]["relationship_id"]
    )

    assert {
        relation["sequence"]
        for relation in relationships
    } == {0, 1}

    assert {
        (
            relation["from_column"],
            relation["to_column"],
        )
        for relation in relationships
    } == {
        ("parent_id", "id"),
        ("parent_region", "region"),
    }
