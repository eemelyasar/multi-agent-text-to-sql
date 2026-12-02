import pytest

from backend.agents.schema_agent import expand_related_tables


@pytest.fixture
def tables():
    return [
        "customers",
        "orders",
        "order_items",
        "products",
    ]


@pytest.fixture
def relationships():
    return [
        {
            "from_table": "orders",
            "to_table": "customers",
        },
        {
            "from_table": "order_items",
            "to_table": "orders",
        },
        {
            "from_table": "order_items",
            "to_table": "products",
        },
    ]


def test_one_level_expansion(tables, relationships):
    assert expand_related_tables(
        ["customers"], relationships, tables, 1
    ) == ["orders"]


def test_two_level_expansion(tables, relationships):
    assert expand_related_tables(
        ["customers"], relationships, tables, 2
    ) == ["orders", "order_items"]


def test_three_level_expansion(tables, relationships):
    assert expand_related_tables(
        ["customers"], relationships, tables, 3
    ) == ["orders", "order_items", "products"]


def test_reverse_relationship_expansion(tables, relationships):
    assert expand_related_tables(
        ["products"], relationships, tables, 1
    ) == ["order_items"]


def test_multiple_initial_tables(tables, relationships):
    assert expand_related_tables(
        ["customers", "products"],
        relationships,
        tables,
        1,
    ) == ["order_items", "orders"]


def test_initial_tables_are_not_repeated(tables, relationships):
    result = expand_related_tables(
        ["customers", "orders"],
        relationships,
        tables,
        10,
    )

    assert "customers" not in result
    assert "orders" not in result
    assert len(result) == len(set(result))


def test_circular_relationships(tables, relationships):
    relationships.append({
        "from_table": "customers",
        "to_table": "products",
    })

    result = expand_related_tables(
        ["customers"],
        relationships,
        tables,
        100,
    )

    assert set(result) == {
        "orders",
        "order_items",
        "products",
    }

    assert len(result) == 3


def test_unknown_initial_table(tables, relationships):
    assert expand_related_tables(
        ["unknown_table"],
        relationships,
        tables,
        3,
    ) == []


def test_case_insensitive_expansion(tables, relationships):
    assert expand_related_tables(
        ["CUSTOMERS"],
        relationships,
        tables,
        1,
    ) == ["orders"]


def test_no_relationships(tables):
    assert expand_related_tables(
        ["customers"], [], tables, 3
    ) == []


@pytest.mark.parametrize("depth", [0, -1])
def test_nonpositive_depth(tables, relationships, depth):
    assert expand_related_tables(
        ["customers"],
        relationships,
        tables,
        depth,
    ) == []


def test_invalid_relationship_is_ignored(tables, relationships):
    relationships.append({
        "from_table": "customers",
        "to_table": "nonexistent_table",
    })

    assert expand_related_tables(
        ["customers"],
        relationships,
        tables,
        1,
    ) == ["orders"]


def test_empty_initial_tables(tables, relationships):
    assert expand_related_tables(
        [], relationships, tables, 3
    ) == []
