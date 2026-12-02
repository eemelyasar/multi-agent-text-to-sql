from copy import deepcopy

import pytest

from backend.retrieval.rank_fusion import (
    reciprocal_rank_fusion,
)


@pytest.fixture
def semantic():
    return [
        {"id": "A", "similarity": 0.90, "distance": 0.10},
        {"id": "B", "similarity": 0.80, "distance": 0.20},
        {"id": "C", "similarity": 0.70, "distance": 0.30},
    ]


@pytest.fixture
def lexical():
    return [
        {"id": "B", "lexical_score": 4.5},
        {"id": "D", "lexical_score": 3.8},
        {"id": "A", "lexical_score": 3.1},
    ]


def test_rrf_expected_order(semantic, lexical):
    result = reciprocal_rank_fusion(
        semantic, lexical
    )

    assert [doc["id"] for doc in result] == [
        "B", "A", "D", "C"
    ]


def test_rrf_score_calculation(semantic, lexical):
    result = reciprocal_rank_fusion(
        semantic, lexical
    )

    assert result[0]["rrf_score"] == pytest.approx(
        1 / 62 + 1 / 61
    )


def test_rrf_preserves_original_scores(semantic, lexical):
    result = reciprocal_rank_fusion(
        semantic, lexical
    )

    first = result[0]

    assert first["similarity"] == 0.80
    assert first["distance"] == 0.20
    assert first["lexical_score"] == 4.5


def test_rrf_preserves_source_ranks(semantic, lexical):
    result = reciprocal_rank_fusion(
        semantic, lexical
    )

    assert result[0]["semantic_rank"] == 2
    assert result[0]["lexical_rank"] == 1


def test_rrf_semantic_only(semantic):
    result = reciprocal_rank_fusion(
        semantic, []
    )

    assert [doc["id"] for doc in result] == [
        "A", "B", "C"
    ]

    assert all(
        doc["lexical_rank"] is None
        for doc in result
    )


def test_rrf_lexical_only(lexical):
    result = reciprocal_rank_fusion(
        [], lexical
    )

    assert [doc["id"] for doc in result] == [
        "B", "D", "A"
    ]

    assert all(
        doc["similarity"] is None
        for doc in result
    )


def test_rrf_empty_results():
    assert reciprocal_rank_fusion([], []) == []


def test_rrf_top_k(semantic, lexical):
    result = reciprocal_rank_fusion(
        semantic, lexical, top_k=2
    )

    assert len(result) == 2

    assert [doc["id"] for doc in result] == [
        "B", "A"
    ]


def test_rrf_zero_top_k(semantic, lexical):
    assert reciprocal_rank_fusion(
        semantic, lexical, top_k=0
    ) == []


def test_rrf_duplicate_documents():
    semantic = [
        {"id": "A"},
        {"id": "A"},
    ]

    result = reciprocal_rank_fusion(
        semantic, []
    )

    assert len(result) == 1

    assert result[0]["rrf_score"] == pytest.approx(
        1 / 61
    )


def test_rrf_ignores_missing_ids():
    result = reciprocal_rank_fusion(
        [{"text": "Missing ID"}, {"id": "A"}],
        [{"id": ""}, {"id": "B"}],
    )

    assert {
        doc["id"]
        for doc in result
    } == {"A", "B"}


def test_rrf_deterministic_ties():
    result = reciprocal_rank_fusion(
        [{"id": "B"}],
        [{"id": "A"}],
    )

    assert [
        doc["id"]
        for doc in result
    ] == ["A", "B"]


@pytest.mark.parametrize("k", [0, -1])
def test_rrf_invalid_k(k):
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(
            [{"id": "A"}],
            [],
            k=k,
        )


def test_rrf_custom_k():
    result = reciprocal_rank_fusion(
        [{"id": "A"}],
        [{"id": "A"}],
        k=10,
    )

    assert result[0]["rrf_score"] == pytest.approx(
        2 / 11
    )


def test_rrf_does_not_modify_inputs(semantic, lexical):
    original_semantic = deepcopy(semantic)
    original_lexical = deepcopy(lexical)

    reciprocal_rank_fusion(
        semantic, lexical
    )

    assert semantic == original_semantic
    assert lexical == original_lexical


def test_rrf_preserves_document_metadata():
    semantic = [{
        "id": "column_orders.order_date",
        "table": "orders",
        "column": "order_date",
        "document_type": "column",
        "text": "Siparis tarihi",
        "similarity": 0.85,
    }]

    result = reciprocal_rank_fusion(
        semantic, []
    )[0]

    assert result["table"] == "orders"
    assert result["column"] == "order_date"
    assert result["document_type"] == "column"
    assert result["text"] == "Siparis tarihi"
    assert result["retrieval_source"] == "hybrid_search"
