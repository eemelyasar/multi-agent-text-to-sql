from dataclasses import replace

import numpy as np
import pytest

from backend.retrieval import vector_store as vs


@pytest.fixture
def sample_documents():
    return [
        {
            "id": "table_customers",
            "table": "customers",
            "document_type": "table",
            "text": "Musteri bilgileri",
        },
        {
            "id": "column_orders.order_date",
            "table": "orders",
            "document_type": "column",
            "column": "order_date",
            "text": "Siparis tarihi",
        },
        {
            "id": "relationship_orders_0",
            "table": "orders",
            "document_type": "relationship",
            "related_table": "customers",
            "text": "Siparis musteri iliskisi",
        },
    ]


class FakeEmbeddingModel:

    def encode(self, texts, **kwargs):
        vectors = []

        for text in texts:
            if text == "Musteri bilgileri":
                vectors.append([1.0, 0.0])
            elif text == "Siparis tarihi":
                vectors.append([0.0, 1.0])
            elif text == "Siparis musteri iliskisi":
                vectors.append([0.6, 0.8])
            else:
                vectors.append([0.0, 1.0])

        return np.array(vectors, dtype=np.float32)


@pytest.fixture
def isolated_index(
    monkeypatch,
    tmp_path,
    sample_documents,
):
    index_path = tmp_path / "schema_index.npz"

    monkeypatch.setattr(
        vs,
        "INDEX_PATH",
        index_path,
    )

    monkeypatch.setattr(
        vs,
        "schema_to_documents",
        lambda: sample_documents,
    )

    monkeypatch.setattr(
        vs,
        "get_embedding_model",
        lambda: FakeEmbeddingModel(),
    )

    return index_path


def test_fingerprint_is_deterministic(sample_documents):
    first = vs.get_schema_fingerprint(sample_documents)
    second = vs.get_schema_fingerprint(sample_documents)

    assert first == second
    assert len(first) == 64


def test_fingerprint_is_order_independent(sample_documents):
    assert vs.get_schema_fingerprint(sample_documents) == (
        vs.get_schema_fingerprint(
            list(reversed(sample_documents))
        )
    )


def test_fingerprint_changes_with_document(sample_documents):
    first = vs.get_schema_fingerprint(sample_documents)

    sample_documents[0]["text"] = "Yeni tablo aciklamasi"

    second = vs.get_schema_fingerprint(sample_documents)

    assert first != second


def test_fingerprint_changes_with_model(
    monkeypatch,
    sample_documents,
):
    first = vs.get_schema_fingerprint(sample_documents)

    monkeypatch.setattr(
        vs,
        "settings",
        replace(
            vs.settings,
            embedding_model="test-alternative-model",
        ),
    )

    assert first != vs.get_schema_fingerprint(
        sample_documents
    )


def test_index_creation(isolated_index):
    count = vs.index_schema()

    assert count == 3
    assert isolated_index.exists()


def test_index_preserves_metadata(isolated_index):
    vs.index_schema()

    index = vs.load_index()

    assert index is not None
    assert len(index["ids"]) == 3

    assert list(index["document_types"]) == [
        "table",
        "column",
        "relationship",
    ]

    assert list(index["columns"]) == [
        "",
        "order_date",
        "",
    ]

    assert list(index["related_tables"]) == [
        "",
        "",
        "customers",
    ]


def test_old_index_is_rejected(isolated_index):
    np.savez_compressed(
        isolated_index,
        ids=np.array(["old"]),
        texts=np.array(["Old document"]),
        tables=np.array(["old_table"]),
        embeddings=np.array([[1.0, 0.0]]),
    )

    assert vs.load_index() is None


def test_stale_index_is_rejected(
    isolated_index,
    sample_documents,
):
    vs.index_schema()

    assert vs.load_index() is not None

    sample_documents[0]["text"] = "Updated description"

    assert vs.load_index() is None


def test_stale_index_is_rebuilt(
    isolated_index,
    sample_documents,
):
    vs.index_schema()

    sample_documents[0]["text"] = "Updated description"

    results = vs.search_schema(
        "Siparis tarihi",
        top_k=3,
    )

    assert len(results) == 3
    assert vs.load_index() is not None

    assert "Updated description" in list(
        vs.load_index()["texts"]
    )


def test_search_orders_by_similarity(isolated_index):
    results = vs.search_schema(
        "Siparis tarihi",
        top_k=3,
    )

    assert results[0]["id"] == "column_orders.order_date"
    assert results[1]["id"] == "relationship_orders_0"
    assert results[2]["id"] == "table_customers"

    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[0]["distance"] == pytest.approx(0.0)


def test_search_preserves_metadata(isolated_index):
    result = vs.search_schema(
        "Siparis tarihi",
        top_k=1,
    )[0]

    assert result["document_type"] == "column"
    assert result["table"] == "orders"
    assert result["column"] == "order_date"


def test_search_top_k_limit(isolated_index):
    assert len(
        vs.search_schema("Siparis tarihi", top_k=2)
    ) == 2

    assert len(
        vs.search_schema("Siparis tarihi", top_k=100)
    ) == 3


def test_empty_question_skips_index(isolated_index):
    assert vs.search_schema("   ") == []
    assert not isolated_index.exists()
