import pytest

from backend import workflow


@pytest.fixture
def captured_retrieval(monkeypatch):
    captured = {}

    def fake_retrieve(**kwargs):
        captured.update(kwargs)

        return {
            "schema": {
                "orders": [],
                "customers": [],
            },
            "retrieved_documents": [
                {
                    "id": "table_orders",
                    "table": "orders",
                    "text": "Siparis bilgileri",
                }
            ],
            "relationships": [
                {
                    "from_table": "orders",
                    "to_table": "customers",
                }
            ],
        }

    monkeypatch.setattr(
        workflow.schema_agent,
        "retrieve",
        fake_retrieve,
    )

    return captured


@pytest.mark.parametrize(
    "complexity,expected_k,expected_depth",
    [
        ("simple", 5, 1),
        ("moderate", 8, 2),
        ("complex", 12, 3),
    ],
)
def test_workflow_uses_orchestrator_complexity(
    captured_retrieval,
    complexity,
    expected_k,
    expected_depth,
):
    state = workflow.create_initial_state(
        "Siparisleri analiz et."
    )

    state["orchestrator_plan"] = {
        "complexity": complexity,
    }

    workflow.schema_node(state)

    assert captured_retrieval["top_k"] == expected_k

    assert (
        captured_retrieval["expansion_depth"]
        == expected_depth
    )


def test_workflow_passes_required_entities(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Musteri siparislerini goster."
    )

    state["orchestrator_plan"] = {
        "required_entities": [
            "orders",
            "customers",
        ],
    }

    workflow.schema_node(state)

    assert captured_retrieval["required_tables"] == [
        "orders",
        "customers",
    ]


def test_workflow_expands_retrieval_on_retry(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Siparis analizi"
    )

    state["orchestrator_plan"] = {
        "complexity": "simple",
    }

    state["retrieval_attempts"] = 2
    state["decision"] = "retrieve_more"
    state["feedback"] = "Urun bilgilerini de arastir."

    result = workflow.schema_node(state)

    assert captured_retrieval["top_k"] == 11
    assert captured_retrieval["expansion_depth"] == 3

    assert (
        "Urun bilgilerini de arastir."
        in captured_retrieval["question"]
    )

    assert result["retrieval_attempts"] == 3


def test_workflow_stores_relationships(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Musteri siparisleri"
    )

    result = workflow.schema_node(state)

    assert result["relationships"] == [
        {
            "from_table": "orders",
            "to_table": "customers",
        }
    ]


def test_workflow_preserves_original_question(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Musterilerin siparislerini goster."
    )

    state["orchestrator_plan"] = {
        "retrieval_query": "Orders and customers",
        "required_entities": ["orders", "customers"],
        "constraints": ["Only active customers"],
    }

    workflow.schema_node(state)

    question = captured_retrieval["question"]

    assert "Musterilerin siparislerini goster." in question
    assert "Orders and customers" in question
    assert "orders, customers" in question
    assert "Only active customers" in question


def test_workflow_default_retrieval_parameters(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Test sorusu"
    )

    workflow.schema_node(state)

    assert captured_retrieval["top_k"] == 5
    assert captured_retrieval["expansion_depth"] == 1
    assert captured_retrieval["required_tables"] == []


def test_workflow_retrieval_history(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Test sorusu"
    )

    state["retrieval_attempts"] = 1
    state["agent_history"] = ["orchestrator"]

    result = workflow.schema_node(state)

    assert result["retrieval_attempts"] == 2

    assert result["agent_history"] == [
        "orchestrator",
        "schema",
    ]


def test_merge_preserves_previous_documents():
    previous = [{"id": "table_customers"}]
    new = [{"id": "table_orders"}]

    result = workflow.merge_retrieved_documents(
        previous, new
    )

    assert [doc["id"] for doc in result] == [
        "table_customers",
        "table_orders",
    ]


def test_merge_removes_duplicates():
    previous = [
        {"id": "table_orders"},
        {"id": "table_customers"},
    ]

    new = [
        {"id": "table_orders"},
        {"id": "table_products"},
    ]

    result = workflow.merge_retrieved_documents(
        previous, new
    )

    assert len(result) == 3

    ids = [doc["id"] for doc in result]

    assert len(ids) == len(set(ids))


def test_merge_uses_latest_document():
    previous = [
        {
            "id": "table_orders",
            "similarity": 0.65,
            "text": "Old description",
        }
    ]

    new = [
        {
            "id": "table_orders",
            "similarity": 0.90,
            "text": "New description",
        }
    ]

    result = workflow.merge_retrieved_documents(
        previous, new
    )

    assert len(result) == 1
    assert result[0]["similarity"] == 0.90
    assert result[0]["text"] == "New description"


def test_merge_preserves_documents_when_retry_is_empty():
    previous = [{"id": "table_customers"}]

    result = workflow.merge_retrieved_documents(
        previous, []
    )

    assert result == previous


def test_merge_handles_first_retrieval():
    new = [{"id": "table_orders"}]

    result = workflow.merge_retrieved_documents(
        [], new
    )

    assert result == new


def test_merge_handles_empty_inputs():
    assert workflow.merge_retrieved_documents(
        [], []
    ) == []


def test_merge_ignores_missing_document_ids():
    previous = [
        {"text": "Missing ID"},
        {"id": "table_customers"},
    ]

    new = [
        {"id": ""},
        {"id": "table_orders"},
    ]

    result = workflow.merge_retrieved_documents(
        previous, new
    )

    assert len(result) == 2

    assert [doc["id"] for doc in result] == [
        "table_customers",
        "table_orders",
    ]


def test_merge_does_not_modify_input_documents():
    previous = [
        {
            "id": "table_orders",
            "similarity": 0.60,
        }
    ]

    new = [
        {
            "id": "table_orders",
            "similarity": 0.95,
        }
    ]

    result = workflow.merge_retrieved_documents(
        previous, new
    )

    result[0]["similarity"] = 0.50

    assert previous[0]["similarity"] == 0.60
    assert new[0]["similarity"] == 0.95


@pytest.mark.parametrize(
    "decision",
    ["retrieve_more", "replan"],
)
def test_workflow_preserves_previous_retrieval(
    captured_retrieval,
    decision,
):
    state = workflow.create_initial_state(
        "Musterilerin siparislerini goster."
    )

    state["retrieved_documents"] = [
        {
            "id": "table_customers",
            "table": "customers",
            "text": "Musteri bilgileri",
        }
    ]

    state["retrieval_attempts"] = 1
    state["decision"] = decision
    state["feedback"] = "Siparisleri de arastir."

    result = workflow.schema_node(state)

    ids = {
        doc["id"]
        for doc in result["retrieved_documents"]
    }

    assert ids == {
        "table_customers",
        "table_orders",
    }

    assert result["retrieval_attempts"] == 2


def test_context_default_limits():
    assert workflow.MAX_RETRIEVAL_DOCUMENTS == 40
    assert workflow.MAX_RETRIEVAL_CHARACTERS == 24000


def test_context_document_count_limit():
    documents = [
        {"id": f"doc_{i}", "text": "Test"}
        for i in range(100)
    ]

    result = workflow.limit_retrieved_documents(documents)

    assert len(result) == 40


def test_context_character_limit():
    import json

    documents = [
        {"id": f"doc_{i}", "text": "A" * 1000}
        for i in range(100)
    ]

    result = workflow.limit_retrieved_documents(documents)

    assert len(result) > 0

    assert len(json.dumps(
        result,
        ensure_ascii=False,
        default=str,
    )) <= 24000


def test_context_prioritizes_required_tables():
    documents = [
        {
            "id": "semantic",
            "retrieval_source": "semantic_search",
        },
        {
            "id": "required",
            "retrieval_source": "required_table",
        },
    ]

    result = workflow.limit_retrieved_documents(
        documents,
        max_documents=1,
    )

    assert result[0]["id"] == "required"


def test_context_priority_order():
    documents = [
        {
            "id": "expanded",
            "retrieval_source": "relationship_expansion",
        },
        {
            "id": "semantic",
            "retrieval_source": "semantic_search",
        },
        {
            "id": "foreign_key",
            "retrieval_source": "foreign_key_context",
        },
        {
            "id": "required",
            "retrieval_source": "required_table",
        },
    ]

    result = workflow.limit_retrieved_documents(documents)

    assert [doc["id"] for doc in result] == [
        "required",
        "foreign_key",
        "semantic",
        "expanded",
    ]


def test_context_skips_oversized_document():
    documents = [
        {
            "id": "large",
            "text": "A" * 30000,
            "retrieval_source": "required_table",
        },
        {
            "id": "small",
            "text": "Test document",
        },
    ]

    result = workflow.limit_retrieved_documents(documents)

    assert len(result) == 1
    assert result[0]["id"] == "small"


def test_context_handles_empty_documents():
    assert workflow.limit_retrieved_documents([]) == []


def test_context_handles_zero_document_limit():
    assert workflow.limit_retrieved_documents(
        [{"id": "test"}],
        max_documents=0,
    ) == []


def test_context_handles_small_character_limit():
    assert workflow.limit_retrieved_documents(
        [{"id": "test"}],
        max_characters=1,
    ) == []


def test_context_does_not_modify_original_documents():
    documents = [
        {"id": "test", "text": "Original"}
    ]

    result = workflow.limit_retrieved_documents(documents)

    result[0]["text"] = "Modified"

    assert documents[0]["text"] == "Original"


def test_workflow_limits_merged_retrieval(
    captured_retrieval,
):
    import json

    state = workflow.create_initial_state("Test sorusu")

    state["retrieved_documents"] = [
        {
            "id": f"previous_{i}",
            "text": "A" * 1000,
        }
        for i in range(100)
    ]

    state["retrieval_attempts"] = 1
    state["decision"] = "retrieve_more"

    result = workflow.schema_node(state)

    documents = result["retrieved_documents"]

    assert 0 < len(documents) <= 40

    assert len(json.dumps(
        documents,
        ensure_ascii=False,
        default=str,
    )) <= 24000

    assert result["retrieval_attempts"] == 2


def test_workflow_uses_hybrid_reranked(
    captured_retrieval,
):
    state = workflow.create_initial_state(
        "Musteri siparisleri"
    )

    workflow.schema_node(state)

    assert captured_retrieval["retrieval_method"] == (
        "hybrid_reranked"
    )


def test_workflow_prioritizes_hybrid_documents():
    documents = [
        {
            "id": "expanded",
            "retrieval_source": "relationship_expansion",
        },
        {
            "id": "hybrid",
            "retrieval_source": "hybrid_search",
        },
        {
            "id": "required",
            "retrieval_source": "required_table",
        },
    ]

    result = workflow.limit_retrieved_documents(
        documents
    )

    assert [doc["id"] for doc in result] == [
        "required",
        "hybrid",
        "expanded",
    ]
