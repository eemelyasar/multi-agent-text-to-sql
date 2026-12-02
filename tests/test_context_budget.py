import copy

from backend.retrieval.context_budget import (
    compact_schema,
    is_large_schema,
    schema_column_count,
    schema_prompt_context,
    rag_character_budget,
    rag_document_budget,
    measure_schema_reduction,
)


def make_schema(count):

    return {
        "sample_table": [
            {
                "name": f"column_{i}",
                "type": "INTEGER",
                "primary_key": i == 0,
                "not_null": i == 0,
            }
            for i in range(count)
        ]
    }


def test_small_schema_unchanged():

    schema = make_schema(5)

    assert compact_schema(schema) == schema

    assert schema_prompt_context(schema) == schema


def test_large_schema_detected():

    assert is_large_schema(
        make_schema(60)
    )

    assert not is_large_schema(
        make_schema(59)
    )


def test_all_column_names_preserved():

    schema = make_schema(100)

    compact = compact_schema(schema)

    assert [
        item[0]
        for item in compact["sample_table"]
    ] == [
        item["name"]
        for item in schema["sample_table"]
    ]


def test_all_tables_preserved():

    schema = make_schema(100)

    schema["other_table"] = [
        {
            "name": "identifier",
            "type": "TEXT",
        }
    ]

    assert set(compact_schema(schema)) == set(schema)


def test_constraints_preserved():

    compact = compact_schema(
        make_schema(100)
    )

    entry = compact["sample_table"][0]

    assert entry[0] == "column_0"

    assert entry[1] == "INTEGER"

    assert "PK" in entry[2]

    assert "NOT NULL" in entry[2]


def test_schema_not_mutated():

    schema = make_schema(100)

    original = copy.deepcopy(schema)

    compact_schema(schema)

    assert schema == original


def test_small_schema_budget():

    schema = make_schema(20)

    assert rag_character_budget(schema) == 24000

    assert rag_document_budget(schema) == 40


def test_large_schema_budget():

    schema = make_schema(100)

    assert rag_character_budget(schema) == 8000

    assert rag_document_budget(schema) == 20


def test_column_count():

    assert schema_column_count(
        make_schema(80)
    ) == 80


def test_compact_schema_reduces_characters():

    report = measure_schema_reduction(
        make_schema(100)
    )

    assert report["compact_characters"] < (
        report["original_characters"]
    )

    assert report["reduction_pct"] > 0


def test_large_schema_format_explained():

    context = schema_prompt_context(
        make_schema(100)
    )

    assert "column_format" in context

    assert "tables" in context

    assert "sample_table" in context["tables"]
