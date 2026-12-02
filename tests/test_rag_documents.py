from backend.db import get_schema, get_relationships
from backend.retrieval import documents


def test_all_tables_have_documents():
    schema = get_schema()
    result = documents.schema_to_documents()

    actual = {
        doc["table"]
        for doc in result
        if doc.get("document_type") == "table"
    }

    assert actual == set(schema.keys())


def test_all_columns_have_documents():
    schema = get_schema()
    result = documents.schema_to_documents()

    expected = {
        (table, column["name"])
        for table, columns in schema.items()
        for column in columns
    }

    actual = {
        (doc["table"], doc["column"])
        for doc in result
        if doc.get("document_type") == "column"
    }

    assert actual == expected


def test_document_ids_are_unique():
    result = documents.schema_to_documents()

    ids = [doc["id"] for doc in result]

    assert len(ids) == len(set(ids))


def test_documents_have_required_fields():
    result = documents.schema_to_documents()

    for doc in result:
        assert doc["id"].strip()
        assert doc["table"].strip()
        assert doc["text"].strip()

        assert doc["document_type"] in {
            "table",
            "column",
            "relationship",
            "business_rule",
        }


def test_column_documents_preserve_metadata():
    schema = get_schema()
    result = documents.schema_to_documents()

    for doc in result:
        if doc["document_type"] != "column":
            continue

        column = next(
            col for col in schema[doc["table"]]
            if col["name"] == doc["column"]
        )

        assert (
            f'{doc["table"]}.{doc["column"]}'
            in doc["text"]
        )

        assert (
            f'Veri tipi: {column["type"]}'
            in doc["text"]
        )

        if column["primary_key"]:
            assert "PRIMARY KEY" in doc["text"]

        if column["not_null"]:
            assert "NOT NULL" in doc["text"]


def test_real_foreign_keys_have_documents():
    relationships = get_relationships()
    result = documents.schema_to_documents()

    relationship_docs = [
        doc for doc in result
        if doc["document_type"] == "relationship"
    ]

    expected_groups = {
        (rel["from_table"], rel["relationship_id"])
        for rel in relationships
    }

    assert len(relationship_docs) == len(expected_groups)

    for rel in relationships:
        condition = (
            f'{rel["from_table"]}.{rel["from_column"]}'
            f' = '
            f'{rel["to_table"]}.{rel["to_column"]}'
        )

        assert any(
            condition in doc["text"]
            for doc in relationship_docs
        )


def test_composite_relationship_document(monkeypatch):
    relationships = [
        {
            "from_table": "child",
            "from_column": source,
            "to_table": "parent",
            "to_column": target,
            "relationship_id": 0,
            "sequence": sequence,
            "on_update": "NO ACTION",
            "on_delete": "NO ACTION",
        }
        for sequence, source, target in [
            (0, "parent_id", "id"),
            (1, "parent_region", "region"),
        ]
    ]

    monkeypatch.setattr(
        documents,
        "get_relationships",
        lambda: relationships,
    )

    monkeypatch.setattr(
        documents,
        "get_schema",
        lambda: {},
    )

    monkeypatch.setattr(
        documents,
        "load_data_dictionary",
        lambda: {},
    )

    result = documents.schema_to_documents()

    assert len(result) == 1
    assert result[0]["document_type"] == "relationship"

    assert (
        "child.parent_id = parent.id AND "
        "child.parent_region = parent.region"
        in result[0]["text"]
    )


def test_documents_without_data_dictionary(monkeypatch):
    monkeypatch.setattr(
        documents,
        "load_data_dictionary",
        lambda: {},
    )

    result = documents.schema_to_documents()

    types = {
        doc["document_type"]
        for doc in result
    }

    assert "table" in types
    assert "column" in types
    assert "relationship" in types
    assert "business_rule" not in types


def test_empty_database_produces_no_documents(monkeypatch):
    monkeypatch.setattr(
        documents,
        "get_schema",
        lambda: {},
    )

    monkeypatch.setattr(
        documents,
        "get_relationships",
        lambda: [],
    )

    monkeypatch.setattr(
        documents,
        "load_data_dictionary",
        lambda: {},
    )

    assert documents.schema_to_documents() == []
