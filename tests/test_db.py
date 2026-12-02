import sqlite3
import pytest

from backend import db


@pytest.fixture
def tracked_connections(monkeypatch):
    connections = []
    original_get_connection = db.get_connection

    def tracking_get_connection():
        connection = original_get_connection()
        connections.append(connection)
        return connection

    monkeypatch.setattr(
        db,
        "get_connection",
        tracking_get_connection,
    )

    yield connections

    for connection in connections:
        connection.close()


def assert_connections_closed(connections):
    assert connections

    for connection in connections:
        with pytest.raises(
            sqlite3.ProgrammingError,
            match="closed database",
        ):
            connection.execute("SELECT 1")


def test_get_tables_closes_connection(tracked_connections):
    tables = db.get_tables()

    assert "orders" in tables
    assert_connections_closed(tracked_connections)


def test_get_schema_closes_connections(tracked_connections):
    schema = db.get_schema()

    assert "orders" in schema
    assert_connections_closed(tracked_connections)
