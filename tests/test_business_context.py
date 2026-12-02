from copy import deepcopy

import pytest

from backend.retrieval.business_context import (
    include_business_rules,
)


@pytest.fixture
def documents():
    return [
        {
            "id": "table_students",
            "table": "students",
            "document_type": "table",
            "text": "Student records",
        },
        {
            "id": "column_students.name",
            "table": "students",
            "document_type": "column",
            "text": "Student name",
        },
        {
            "id": "database_business_rules",
            "table": "__business_rules__",
            "document_type": "business_rule",
            "text": "Active database business rules",
        },
    ]


def test_business_rules_are_included(documents):
    result = include_business_rules(
        documents[:2],
        documents,
    )

    assert len(result) == 3
    assert result[-1]["id"] == "database_business_rules"


def test_existing_business_rules_are_not_duplicated(documents):
    result = include_business_rules(
        documents,
        documents,
    )

    assert len(result) == 3

    ids = [doc["id"] for doc in result]

    assert len(ids) == len(set(ids))


def test_business_rule_source(documents):
    result = include_business_rules(
        documents[:2],
        documents,
    )

    assert result[-1]["retrieval_source"] == (
        "business_rule_context"
    )


def test_business_rules_have_no_artificial_scores(documents):
    result = include_business_rules(
        documents[:2],
        documents,
    )

    assert result[-1]["similarity"] is None
    assert result[-1]["distance"] is None


def test_empty_retrieval_still_includes_rules(documents):
    result = include_business_rules(
        [],
        documents,
    )

    assert len(result) == 1

    assert result[0]["document_type"] == "business_rule"


def test_no_business_rules_available(documents):
    result = include_business_rules(
        documents[:2],
        documents[:2],
    )

    assert result == documents[:2]


def test_empty_inputs():
    assert include_business_rules([], []) == []


def test_stale_business_rule_is_removed(documents):
    stale = {
        "id": "old_business_rules",
        "document_type": "business_rule",
        "text": "Previous database rule",
    }

    result = include_business_rules(
        [documents[0], stale],
        documents,
    )

    ids = [doc["id"] for doc in result]

    assert "old_business_rules" not in ids
    assert "database_business_rules" in ids


def test_stale_rule_content_is_replaced(documents):
    stale = {
        "id": "database_business_rules",
        "document_type": "business_rule",
        "text": "Old sales database rule",
    }

    result = include_business_rules(
        [stale],
        documents,
    )

    assert len(result) == 1

    assert result[0]["text"] == (
        "Active database business rules"
    )


def test_previous_rules_removed_when_current_database_has_none(
    documents,
):
    result = include_business_rules(
        documents,
        documents[:2],
    )

    assert result == documents[:2]


def test_duplicate_retrieved_documents(documents):
    result = include_business_rules(
        [documents[0], documents[0]],
        documents,
    )

    assert len(result) == 2

    assert result[0]["id"] == "table_students"


def test_missing_document_ids_are_ignored(documents):
    result = include_business_rules(
        [{"text": "Invalid document"}],
        documents,
    )

    assert len(result) == 1

    assert result[0]["id"] == "database_business_rules"


def test_nonbusiness_documents_are_preserved(documents):
    retrieved = [{
        **documents[0],
        "rrf_score": 0.032,
        "retrieval_source": "hybrid_search",
    }]

    result = include_business_rules(
        retrieved,
        documents,
    )

    assert result[0] == retrieved[0]


def test_business_context_does_not_modify_inputs(documents):
    retrieved = deepcopy(documents[:2])
    available = deepcopy(documents)

    original_retrieved = deepcopy(retrieved)
    original_available = deepcopy(available)

    result = include_business_rules(
        retrieved,
        available,
    )

    result[0]["text"] = "Modified"
    result[-1]["text"] = "Modified rule"

    assert retrieved == original_retrieved
    assert available == original_available


def test_multiple_business_rule_documents():
    documents = [
        {
            "id": "rule_1",
            "document_type": "business_rule",
            "text": "First rule",
        },
        {
            "id": "rule_2",
            "document_type": "business_rule",
            "text": "Second rule",
        },
    ]

    result = include_business_rules(
        [],
        documents,
    )

    assert [doc["id"] for doc in result] == [
        "rule_1",
        "rule_2",
    ]


def test_business_context_is_deterministic(documents):
    first = include_business_rules(
        documents[:2],
        documents,
    )

    second = include_business_rules(
        documents[:2],
        documents,
    )

    assert first == second
