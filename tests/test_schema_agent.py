import pytest

from backend.agents import schema_agent as sa


@pytest.fixture
def isolated_schema(monkeypatch):
    schema = {
        "customers": [
            {"name": "customer_id", "type": "INTEGER"}
        ],
        "orders": [
            {"name": "order_id", "type": "INTEGER"}
        ],
        "products": [
            {"name": "product_id", "type": "INTEGER"}
        ],
    }

    documents = [
        {
            "id": f"table_{table}",
            "table": table,
            "document_type": "table",
            "text": f"Tablo: {table}",
        }
        for table in schema
    ]

    monkeypatch.setattr(
        sa,
        "get_schema",
        lambda: schema,
    )

    monkeypatch.setattr(
        sa,
        "schema_to_documents",
        lambda: documents,
    )

    monkeypatch.setattr(
        sa,
        "search_schema",
        lambda **kwargs: [
            {
                **documents[0],
                "similarity": 0.95,
                "distance": 0.05,
            }
        ],
    )

    monkeypatch.setattr(
        sa,
        "get_relationships",
        lambda: [],
    )

    return schema


def test_required_tables_are_resolved(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["orders", "products"],
    )

    assert result["required_tables"] == [
        "orders", "products"
    ]


def test_required_tables_case_insensitive(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["ORDERS", "Products"],
    )

    assert result["required_tables"] == [
        "orders", "products"
    ]


def test_required_tables_remove_duplicates(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=[
            "orders",
            "ORDERS",
            " orders ",
            "",
            " ",
        ],
    )

    assert result["required_tables"] == ["orders"]


def test_missing_required_tables_are_reported(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["orders", "unknown_table"],
    )

    assert result["required_tables"] == ["orders"]

    assert result["missing_required_tables"] == [
        "unknown_table"
    ]

    assert "unknown_table" not in result["schema"]


def test_required_documents_are_added(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["orders"],
    )

    document_ids = {
        doc["id"]
        for doc in result["retrieved_documents"]
    }

    assert "table_customers" in document_ids
    assert "table_orders" in document_ids


def test_required_documents_are_not_duplicated(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        required_tables=["customers"],
    )

    ids = [
        doc["id"]
        for doc in result["retrieved_documents"]
    ]

    assert ids.count("table_customers") == 1


def test_required_documents_have_no_fake_score(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["orders"],
    )

    document = next(
        doc for doc in result["retrieved_documents"]
        if doc["id"] == "table_orders"
    )

    assert document["similarity"] is None
    assert document["distance"] is None
    assert document["retrieval_source"] == "required_table"


def test_semantic_documents_preserve_scores(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        required_tables=["orders"],
    )

    document = next(
        doc for doc in result["retrieved_documents"]
        if doc["id"] == "table_customers"
    )

    assert document["similarity"] == 0.95
    assert document["distance"] == 0.05
    assert document["retrieval_source"] == "semantic_search"


def test_full_schema_is_preserved(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["orders"],
    )

    assert result["schema"] == isolated_schema

    assert set(result["table_names"]) == {
        "customers", "orders", "products"
    }


def test_retrieval_without_required_tables(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
    )

    assert result["required_tables"] == []
    assert result["missing_required_tables"] == []
    assert len(result["retrieved_documents"]) == 1


@pytest.fixture
def connected_schema(monkeypatch, isolated_schema):

    relationships = [
        {
            "from_table": "orders",
            "to_table": "customers",
        },
        {
            "from_table": "orders",
            "to_table": "products",
        },
    ]

    documents = [
        {
            "id": f"table_{table}",
            "table": table,
            "document_type": "table",
            "text": f"Tablo: {table}",
        }
        for table in isolated_schema
    ]

    documents.extend([
        {
            "id": "relationship_orders_customers",
            "table": "orders",
            "related_table": "customers",
            "document_type": "relationship",
            "text": "Orders customers JOIN",
        },
        {
            "id": "relationship_orders_products",
            "table": "orders",
            "related_table": "products",
            "document_type": "relationship",
            "text": "Orders products JOIN",
        },
    ])

    monkeypatch.setattr(
        sa,
        "get_relationships",
        lambda: relationships,
    )

    monkeypatch.setattr(
        sa,
        "schema_to_documents",
        lambda: documents,
    )

    return isolated_schema


def test_related_tables_are_discovered(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
    )

    assert result["semantic_tables"] == ["customers"]
    assert result["related_tables"] == ["orders"]

    assert result["selected_tables"] == [
        "customers", "orders"
    ]


def test_related_table_document_is_added(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
    )

    document = next(
        doc for doc in result["retrieved_documents"]
        if doc["id"] == "table_orders"
    )

    assert document["retrieval_source"] == (
        "relationship_expansion"
    )

    assert document["similarity"] is None
    assert document["distance"] is None


def test_foreign_key_context_is_added(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
    )

    document = next(
        doc for doc in result["retrieved_documents"]
        if doc["id"] == "relationship_orders_customers"
    )

    assert document["retrieval_source"] == (
        "foreign_key_context"
    )


def test_unselected_relationship_is_excluded(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
    )

    ids = {
        doc["id"]
        for doc in result["retrieved_documents"]
    }

    assert "relationship_orders_products" not in ids
    assert "table_products" not in ids


def test_two_level_retrieval(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        expansion_depth=2,
    )

    assert result["related_tables"] == [
        "orders", "products"
    ]

    assert set(result["selected_tables"]) == {
        "customers", "orders", "products"
    }


def test_expansion_can_be_disabled(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        expansion_depth=0,
    )

    assert result["related_tables"] == []
    assert result["selected_tables"] == ["customers"]


def test_required_tables_trigger_expansion(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        required_tables=["orders"],
    )

    assert result["required_tables"] == ["orders"]
    assert result["semantic_tables"] == ["customers"]
    assert result["related_tables"] == ["products"]


def test_expansion_documents_are_unique(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        required_tables=["orders", "products"],
        expansion_depth=3,
    )

    ids = [
        doc["id"]
        for doc in result["retrieved_documents"]
    ]

    assert len(ids) == len(set(ids))


def test_expansion_preserves_full_schema(connected_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        expansion_depth=1,
    )

    assert result["schema"] == connected_schema
    assert len(result["relationships"]) == 2
    assert result["expansion_depth"] == 1


@pytest.mark.parametrize(
    "complexity,attempt,expected_k,expected_depth",
    [
        ("simple", 0, 5, 1),
        ("simple", 1, 8, 2),
        ("simple", 2, 11, 3),
        ("moderate", 0, 8, 2),
        ("moderate", 1, 11, 3),
        ("moderate", 2, 14, 3),
        ("complex", 0, 12, 3),
        ("complex", 1, 15, 3),
        ("complex", 2, 18, 3),
    ],
)
def test_dynamic_retrieval_profiles(
    complexity,
    attempt,
    expected_k,
    expected_depth,
):
    parameters = sa.get_retrieval_parameters(
        complexity=complexity,
        retrieval_attempts=attempt,
    )

    assert parameters["top_k"] == expected_k
    assert parameters["expansion_depth"] == expected_depth


def test_retrieval_parameter_upper_limits():
    parameters = sa.get_retrieval_parameters(
        complexity="complex",
        retrieval_attempts=100,
    )

    assert parameters["top_k"] == 20
    assert parameters["expansion_depth"] == 3


def test_negative_retrieval_attempts():
    parameters = sa.get_retrieval_parameters(
        complexity="simple",
        retrieval_attempts=-5,
    )

    assert parameters["top_k"] == 5
    assert parameters["expansion_depth"] == 1


def test_unknown_complexity_uses_default():
    parameters = sa.get_retrieval_parameters(
        complexity="unknown",
        retrieval_attempts=0,
    )

    assert parameters["top_k"] == 5
    assert parameters["expansion_depth"] == 1


def test_schema_agent_passes_dynamic_top_k(
    monkeypatch,
    isolated_schema,
):
    captured = {}

    def fake_search(question, top_k):
        captured["question"] = question
        captured["top_k"] = top_k
        return []

    monkeypatch.setattr(
        sa,
        "search_schema",
        fake_search,
    )

    result = sa.SchemaAgent().retrieve(
        question="Siparis analizi",
        top_k=12,
        expansion_depth=2,
    )

    assert captured["top_k"] == 12
    assert captured["question"] == "Siparis analizi"
    assert result["top_k"] == 12
    assert result["expansion_depth"] == 2


@pytest.mark.parametrize(
    "top_k,depth,expected_k,expected_depth",
    [
        (100, 100, 20, 3),
        (0, -1, 1, 0),
    ],
)
def test_schema_agent_enforces_retrieval_limits(
    isolated_schema,
    top_k,
    depth,
    expected_k,
    expected_depth,
):
    result = sa.SchemaAgent().retrieve(
        question="Test sorusu",
        top_k=top_k,
        expansion_depth=depth,
    )

    assert result["top_k"] == expected_k
    assert result["expansion_depth"] == expected_depth


@pytest.fixture
def captured_hybrid(monkeypatch, isolated_schema):

    captured = {}

    def fake_hybrid(**kwargs):
        captured.update(kwargs)

        return [
            {
                "id": "table_orders",
                "table": "orders",
                "document_type": "table",
                "text": "Siparis bilgileri",
                "rrf_score": 0.032,
                "semantic_rank": 1,
                "lexical_rank": 2,
                "retrieval_source": "hybrid_search",
            }
        ]

    monkeypatch.setattr(
        sa,
        "hybrid_search_schema",
        fake_hybrid,
    )

    return captured


def test_schema_agent_semantic_method(isolated_schema):
    result = sa.SchemaAgent().retrieve(
        question="Musteriler",
        retrieval_method="semantic",
    )

    assert result["retrieval_method"] == "semantic"
    assert result["semantic_tables"] == ["customers"]
    assert result["retrieved_tables"] == ["customers"]


def test_schema_agent_hybrid_method(captured_hybrid):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method="hybrid",
        top_k=5,
    )

    assert result["retrieval_method"] == "hybrid"
    assert captured_hybrid["top_k"] == 5
    assert result["retrieved_tables"] == ["orders"]


def test_schema_agent_reranked_method(captured_hybrid):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method="hybrid_reranked",
        top_k=5,
    )

    assert result["retrieval_method"] == "hybrid_reranked"
    assert captured_hybrid["top_k"] == 10
    assert captured_hybrid["candidate_multiplier"] == 1


def test_schema_agent_passes_reranking_parameters(
    monkeypatch,
    captured_hybrid,
):
    captured = {}

    def fake_rerank(documents, top_k, max_per_table):
        captured["top_k"] = top_k
        captured["max_per_table"] = max_per_table
        return documents[:top_k]

    monkeypatch.setattr(
        sa,
        "rerank_by_table",
        fake_rerank,
    )

    sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method="hybrid_reranked",
        top_k=8,
    )

    assert captured["top_k"] == 8
    assert captured["max_per_table"] == 2


@pytest.mark.parametrize(
    "method",
    ["hybrid", "hybrid_reranked"],
)
def test_hybrid_preserves_required_tables(
    captured_hybrid,
    method,
):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        required_tables=["customers"],
        retrieval_method=method,
    )

    assert result["required_tables"] == ["customers"]

    assert set(result["selected_tables"]) == {
        "customers", "orders"
    }


@pytest.mark.parametrize(
    "method",
    ["hybrid", "hybrid_reranked"],
)
def test_hybrid_preserves_scores(
    captured_hybrid,
    method,
):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method=method,
    )

    document = result["retrieved_documents"][0]

    assert document["rrf_score"] == 0.032
    assert document["semantic_rank"] == 1
    assert document["lexical_rank"] == 2

    assert document["retrieval_source"] == (
        "hybrid_search"
    )


def test_hybrid_tables_are_not_reported_as_semantic(
    captured_hybrid,
):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method="hybrid",
    )

    assert result["semantic_tables"] == []
    assert result["retrieved_tables"] == ["orders"]


def test_hybrid_preserves_full_schema(captured_hybrid):
    result = sa.SchemaAgent().retrieve(
        question="Siparisler",
        retrieval_method="hybrid_reranked",
    )

    assert set(result["schema"]) == {
        "customers", "orders", "products"
    }


def test_invalid_retrieval_method(isolated_schema):
    with pytest.raises(ValueError):
        sa.SchemaAgent().retrieve(
            question="Test",
            retrieval_method="invalid",
        )
