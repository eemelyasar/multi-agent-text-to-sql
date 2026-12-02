import pytest

from backend.retrieval.text_normalizer import (
    normalize_text,
    tokenize_text,
    get_unique_tokens,
)

from backend.retrieval.lexical_search import lexical_search


@pytest.mark.parametrize(
    "original,expected",
    [
        ("Müşteri", "musteri"),
        ("Sipariş", "siparis"),
        ("Ürün", "urun"),
        ("İSTANBUL", "istanbul"),
        ("IŞIK", "isik"),
        ("ÇAĞRI", "cagri"),
    ],
)
def test_turkish_normalization(original, expected):
    assert normalize_text(original) == expected


def test_turkish_ascii_equivalence():
    assert normalize_text(
        "Müşterilerin siparişlerini listele."
    ) == normalize_text(
        "Musterilerin siparislerini listele."
    )


def test_sql_identifier_tokenization():
    assert tokenize_text(
        "order_items.product_id"
    ) == [
        "order",
        "items",
        "product",
        "id",
    ]


def test_normalization_removes_extra_spaces():
    assert normalize_text(
        "  Sipariş   tarihi!!! "
    ) == "siparis tarihi"


def test_empty_text_normalization():
    assert normalize_text("") == ""
    assert tokenize_text("   ") == []


def test_unique_tokens():
    assert get_unique_tokens(
        "Sipariş sipariş tarihi"
    ) == {"siparis", "tarihi"}


@pytest.fixture
def documents():
    return [
        {
            "id": "table_customers",
            "table": "customers",
            "text": "Müşteri müşteri adı",
        },
        {
            "id": "table_orders",
            "table": "orders",
            "text": "Sipariş sipariş tarihi",
        },
        {
            "id": "table_products",
            "table": "products",
            "text": "Ürün ürün fiyatı",
        },
    ]


def test_lexical_search_finds_relevant_document(documents):
    result = lexical_search(
        "Müşteri",
        documents,
        top_k=3,
    )

    assert result[0]["id"] == "table_customers"


def test_lexical_search_turkish_ascii_equivalence(documents):
    turkish = lexical_search(
        "Sipariş",
        documents,
    )

    ascii_result = lexical_search(
        "Siparis",
        documents,
    )

    assert turkish == ascii_result


def test_lexical_search_scores_are_positive(documents):
    result = lexical_search(
        "Müşteri sipariş ürün",
        documents,
    )

    assert len(result) == 3

    assert all(
        doc["lexical_score"] > 0
        for doc in result
    )


def test_lexical_search_orders_by_score(documents):
    result = lexical_search(
        "Sipariş tarihi müşteri",
        documents,
    )

    scores = [
        doc["lexical_score"]
        for doc in result
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )


def test_lexical_search_top_k(documents):
    result = lexical_search(
        "Müşteri sipariş ürün",
        documents,
        top_k=2,
    )

    assert len(result) == 2


def test_lexical_search_no_matching_terms(documents):
    assert lexical_search(
        "unknownword",
        documents,
    ) == []


def test_lexical_search_empty_question(documents):
    assert lexical_search(
        " ",
        documents,
    ) == []


def test_lexical_search_empty_documents():
    assert lexical_search(
        "Müşteri",
        [],
    ) == []


def test_lexical_search_zero_top_k(documents):
    assert lexical_search(
        "Müşteri",
        documents,
        top_k=0,
    ) == []


def test_lexical_search_empty_document_text():
    assert lexical_search(
        "Müşteri",
        [{"id": "empty", "text": ""}],
    ) == []


def test_lexical_search_preserves_metadata(documents):
    result = lexical_search(
        "Müşteri",
        documents,
    )[0]

    assert result["table"] == "customers"
    assert result["retrieval_source"] == "lexical_search"
    assert result["text"] == "Müşteri müşteri adı"


def test_lexical_search_does_not_modify_input(documents):
    lexical_search(
        "Müşteri",
        documents,
    )

    assert all(
        "lexical_score" not in doc
        for doc in documents
    )


def test_lexical_search_deterministic_ties():
    documents = [
        {"id": "b", "text": "Sipariş"},
        {"id": "a", "text": "Sipariş"},
    ]

    result = lexical_search(
        "Sipariş",
        documents,
    )

    assert [
        doc["id"]
        for doc in result
    ] == ["a", "b"]
