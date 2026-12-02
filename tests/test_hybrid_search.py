import pytest

from backend.retrieval import hybrid_search as hs


@pytest.fixture
def isolated_search(monkeypatch):

    captured = {}

    documents = [
        {"id": "A", "text": "Customer"},
        {"id": "B", "text": "Orders"},
        {"id": "C", "text": "Products"},
    ]

    def fake_semantic(question, top_k):
        captured["semantic_question"] = question
        captured["semantic_top_k"] = top_k

        return [
            {"id": "A", "similarity": 0.9},
            {"id": "B", "similarity": 0.8},
        ]

    def fake_lexical(question, documents, top_k):
        captured["lexical_question"] = question
        captured["lexical_top_k"] = top_k
        captured["documents"] = documents

        return [
            {"id": "B", "lexical_score": 4.0},
            {"id": "C", "lexical_score": 3.0},
        ]

    monkeypatch.setattr(
        hs,
        "search_schema",
        fake_semantic,
    )

    monkeypatch.setattr(
        hs,
        "lexical_search",
        fake_lexical,
    )

    monkeypatch.setattr(
        hs,
        "schema_to_documents",
        lambda: documents,
    )

    return captured


def test_hybrid_combines_both_sources(isolated_search):
    result = hs.hybrid_search_schema(
        "Customer orders",
        top_k=3,
    )

    assert {doc["id"] for doc in result} == {
        "A", "B", "C"
    }

    assert result[0]["id"] == "B"


def test_hybrid_candidate_multiplier(isolated_search):
    hs.hybrid_search_schema(
        "Customer orders",
        top_k=5,
    )

    assert isolated_search["semantic_top_k"] == 10
    assert isolated_search["lexical_top_k"] == 10


def test_hybrid_custom_multiplier(isolated_search):
    hs.hybrid_search_schema(
        "Customer orders",
        top_k=5,
        candidate_multiplier=3,
    )

    assert isolated_search["semantic_top_k"] == 15
    assert isolated_search["lexical_top_k"] == 15


def test_hybrid_final_top_k(isolated_search):
    result = hs.hybrid_search_schema(
        "Customer orders",
        top_k=2,
    )

    assert len(result) == 2


def test_hybrid_preserves_original_question(isolated_search):
    question = "Müşterilerin siparişlerini listele."

    hs.hybrid_search_schema(question)

    assert isolated_search["semantic_question"] == question
    assert isolated_search["lexical_question"] == question


def test_hybrid_preserves_scores(isolated_search):
    result = hs.hybrid_search_schema(
        "Customer orders"
    )

    first = result[0]

    assert first["id"] == "B"
    assert first["similarity"] == 0.8
    assert first["lexical_score"] == 4.0
    assert first["semantic_rank"] == 2
    assert first["lexical_rank"] == 1
    assert first["rrf_score"] > 0


def test_hybrid_empty_question(isolated_search):
    assert hs.hybrid_search_schema("   ") == []

    assert isolated_search == {}


def test_hybrid_zero_top_k(isolated_search):
    assert hs.hybrid_search_schema(
        "Customer orders",
        top_k=0,
    ) == []

    assert isolated_search == {}


@pytest.mark.parametrize("multiplier", [0, -1])
def test_hybrid_invalid_multiplier(
    isolated_search,
    multiplier,
):
    with pytest.raises(ValueError):
        hs.hybrid_search_schema(
            "Customer orders",
            candidate_multiplier=multiplier,
        )


@pytest.mark.parametrize("rrf_k", [0, -1])
def test_hybrid_invalid_rrf_k(
    isolated_search,
    rrf_k,
):
    with pytest.raises(ValueError):
        hs.hybrid_search_schema(
            "Customer orders",
            rrf_k=rrf_k,
        )


def test_hybrid_custom_rrf_k(isolated_search):
    result = hs.hybrid_search_schema(
        "Customer orders",
        rrf_k=10,
    )

    assert result[0]["rrf_score"] == pytest.approx(
        1 / 12 + 1 / 11
    )


def test_hybrid_without_semantic_results(
    monkeypatch,
    isolated_search,
):
    monkeypatch.setattr(
        hs,
        "search_schema",
        lambda **kwargs: [],
    )

    result = hs.hybrid_search_schema(
        "Customer orders"
    )

    assert [doc["id"] for doc in result] == ["B", "C"]


def test_hybrid_without_lexical_results(
    monkeypatch,
    isolated_search,
):
    monkeypatch.setattr(
        hs,
        "lexical_search",
        lambda **kwargs: [],
    )

    result = hs.hybrid_search_schema(
        "Customer orders"
    )

    assert [doc["id"] for doc in result] == ["A", "B"]


def test_hybrid_unique_documents(isolated_search):
    result = hs.hybrid_search_schema(
        "Customer orders"
    )

    ids = [doc["id"] for doc in result]

    assert len(ids) == len(set(ids))
