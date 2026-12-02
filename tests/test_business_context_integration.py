import pytest

from backend.agents import schema_agent as sa
from backend import workflow


@pytest.fixture
def isolated_business_schema(monkeypatch):

    schema = {
        "students": [
            {
                "name": "student_id",
                "type": "INTEGER",
                "primary_key": True,
            },
            {
                "name": "name",
                "type": "TEXT",
            },
        ],
    }

    documents = [
        {
            "id": "table_students",
            "table": "students",
            "document_type": "table",
            "text": "Student records",
        },
        {
            "id": "database_business_rules",
            "table": "__business_rules__",
            "document_type": "business_rule",
            "text": "Active student database rule",
        },
    ]

    monkeypatch.setattr(
        sa,
        "get_schema",
        lambda: schema,
    )

    monkeypatch.setattr(
        sa,
        "get_relationships",
        lambda: [],
    )

    monkeypatch.setattr(
        sa,
        "schema_to_documents",
        lambda: documents,
    )

    monkeypatch.setattr(
        sa,
        "search_schema",
        lambda **kwargs: [documents[0]],
    )

    monkeypatch.setattr(
        sa,
        "hybrid_search_schema",
        lambda **kwargs: [documents[0]],
    )

    return documents


@pytest.mark.parametrize(
    "method",
    ["semantic", "hybrid", "hybrid_reranked"],
)
def test_schema_agent_includes_business_rules(
    isolated_business_schema,
    method,
):
    result = sa.SchemaAgent().retrieve(
        question="List students",
        retrieval_method=method,
        top_k=1,
    )

    rules = [
        doc
        for doc in result["retrieved_documents"]
        if doc.get("document_type") == "business_rule"
    ]

    assert len(rules) == 1
    assert rules[0]["retrieval_source"] == (
        "business_rule_context"
    )

    assert rules[0]["text"] == (
        "Active student database rule"
    )


def test_schema_agent_does_not_duplicate_rules(
    monkeypatch,
    isolated_business_schema,
):
    monkeypatch.setattr(
        sa,
        "search_schema",
        lambda **kwargs: isolated_business_schema,
    )

    result = sa.SchemaAgent().retrieve(
        question="List students",
        retrieval_method="semantic",
    )

    ids = [
        doc["id"]
        for doc in result["retrieved_documents"]
    ]

    assert ids.count("database_business_rules") == 1


def test_schema_agent_without_business_rules(
    isolated_business_schema,
):
    isolated_business_schema.pop()

    result = sa.SchemaAgent().retrieve(
        question="List students",
    )

    assert not any(
        doc.get("document_type") == "business_rule"
        for doc in result["retrieved_documents"]
    )


def test_business_rules_are_not_database_tables(
    isolated_business_schema,
):
    result = sa.SchemaAgent().retrieve(
        question="List students",
    )

    assert "__business_rules__" not in (
        result["selected_tables"]
    )


def test_business_rules_have_highest_priority():

    documents = [
        {
            "id": "semantic",
            "retrieval_source": "semantic_search",
        },
        {
            "id": "required",
            "retrieval_source": "required_table",
        },
        {
            "id": "business",
            "retrieval_source": "business_rule_context",
        },
    ]

    result = workflow.limit_retrieved_documents(
        documents
    )

    assert [doc["id"] for doc in result] == [
        "business",
        "required",
        "semantic",
    ]


def test_business_rules_survive_document_limit():

    documents = [
        {
            "id": f"semantic_{i}",
            "retrieval_source": "semantic_search",
        }
        for i in range(50)
    ]

    documents.append({
        "id": "business",
        "retrieval_source": "business_rule_context",
    })

    result = workflow.limit_retrieved_documents(
        documents,
        max_documents=1,
    )

    assert len(result) == 1
    assert result[0]["id"] == "business"


def test_business_rules_survive_character_limit():

    documents = [
        {
            "id": "semantic",
            "retrieval_source": "semantic_search",
            "text": "A" * 500,
        },
        {
            "id": "business",
            "retrieval_source": "business_rule_context",
            "text": "Important database rule",
        },
    ]

    result = workflow.limit_retrieved_documents(
        documents,
        max_characters=200,
    )

    assert len(result) == 1
    assert result[0]["id"] == "business"


def test_updated_business_rules_replace_previous_rules():

    previous = [{
        "id": "database_business_rules",
        "text": "Previous rule",
        "retrieval_source": "business_rule_context",
    }]

    current = [{
        "id": "database_business_rules",
        "text": "Updated rule",
        "retrieval_source": "business_rule_context",
    }]

    result = workflow.merge_retrieved_documents(
        previous,
        current,
    )

    assert len(result) == 1
    assert result[0]["text"] == "Updated rule"
