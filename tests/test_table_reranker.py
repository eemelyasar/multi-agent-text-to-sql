from copy import deepcopy

import pytest

from backend.retrieval.table_reranker import rerank_by_table


@pytest.fixture
def documents():
    return [
        {"id": "A", "table": "orders"},
        {"id": "B", "table": "orders"},
        {"id": "C", "table": "orders"},
        {"id": "D", "table": "customers"},
        {"id": "E", "table": "customers"},
        {"id": "F", "table": "products"},
    ]


def test_reranking_increases_table_diversity(documents):
    result = rerank_by_table(
        documents,
        top_k=5,
        max_per_table=2,
    )

    assert [doc["id"] for doc in result] == [
        "A", "B", "D", "E", "F"
    ]


def test_reranking_preserves_top_k(documents):
    result = rerank_by_table(
        documents,
        top_k=3,
    )

    assert len(result) == 3


def test_reranking_custom_table_limit(documents):
    result = rerank_by_table(
        documents,
        top_k=3,
        max_per_table=1,
    )

    assert [doc["id"] for doc in result] == [
        "A", "D", "F"
    ]


def test_reranking_fills_remaining_slots():
    documents = [
        {"id": str(i), "table": "orders"}
        for i in range(5)
    ]

    result = rerank_by_table(
        documents,
        top_k=5,
        max_per_table=2,
    )

    assert len(result) == 5

    assert [doc["id"] for doc in result] == [
        "0", "1", "2", "3", "4"
    ]


def test_relationship_counts_both_tables():
    documents = [
        {
            "id": "relation",
            "table": "orders",
            "related_table": "customers",
        },
        {
            "id": "customer_column",
            "table": "customers",
        },
        {
            "id": "product_column",
            "table": "products",
        },
    ]

    result = rerank_by_table(
        documents,
        top_k=2,
        max_per_table=1,
    )

    assert [doc["id"] for doc in result] == [
        "relation",
        "product_column",
    ]


def test_business_rules_do_not_consume_table_quota():
    documents = [
        {"id": "A", "table": "__business_rules__"},
        {"id": "B", "table": "__business_rules__"},
        {"id": "C", "table": "orders"},
    ]

    result = rerank_by_table(
        documents,
        top_k=3,
        max_per_table=1,
    )

    assert len(result) == 3


def test_reranking_removes_duplicate_ids(documents):
    documents.insert(1, dict(documents[0]))

    result = rerank_by_table(
        documents,
        top_k=10,
    )

    ids = [doc["id"] for doc in result]

    assert len(ids) == len(set(ids))


def test_reranking_ignores_missing_ids():
    documents = [
        {"table": "orders"},
        {"id": "", "table": "orders"},
        {"id": "valid", "table": "customers"},
    ]

    result = rerank_by_table(documents)

    assert len(result) == 1
    assert result[0]["id"] == "valid"


def test_reranking_empty_documents():
    assert rerank_by_table([]) == []


@pytest.mark.parametrize("top_k", [0, -1])
def test_reranking_nonpositive_top_k(documents, top_k):
    assert rerank_by_table(
        documents,
        top_k=top_k,
    ) == []


@pytest.mark.parametrize("limit", [0, -1])
def test_reranking_invalid_table_limit(documents, limit):
    with pytest.raises(ValueError):
        rerank_by_table(
            documents,
            max_per_table=limit,
        )


def test_reranking_preserves_original_metadata():
    documents = [
        {
            "id": "A",
            "table": "orders",
            "rrf_score": 0.032,
            "semantic_rank": 1,
            "lexical_rank": 2,
        }
    ]

    result = rerank_by_table(documents)

    assert result == documents


def test_reranking_does_not_modify_inputs(documents):
    original = deepcopy(documents)

    result = rerank_by_table(documents)

    result[0]["table"] = "modified"

    assert documents == original


def test_reranking_is_deterministic(documents):
    assert rerank_by_table(documents) == (
        rerank_by_table(documents)
    )
