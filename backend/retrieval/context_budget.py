import json


LARGE_SCHEMA_THRESHOLD = 60

LARGE_SCHEMA_RAG_CHARACTERS = 8000

LARGE_SCHEMA_RAG_DOCUMENTS = 20


def schema_column_count(schema):

    return sum(
        len(columns)
        for columns in schema.values()
    )


def is_large_schema(schema):

    return (
        schema_column_count(schema)
        >= LARGE_SCHEMA_THRESHOLD
    )


def compact_schema(schema):

    if not is_large_schema(schema):

        return schema

    compact = {}

    for table, columns in schema.items():

        entries = []

        for column in columns:

            entry = [
                column["name"],
                column.get("type", ""),
            ]

            flags = []

            if column.get("primary_key"):

                flags.append("PK")

            if column.get("not_null"):

                flags.append("NOT NULL")

            if flags:

                entry.append(
                    ", ".join(flags)
                )

            entries.append(entry)

        compact[table] = entries

    return compact


def schema_prompt_context(schema):

    if not is_large_schema(schema):

        return schema

    return {
        "column_format": (
            "[column_name, data_type, optional_constraints]"
        ),
        "tables": compact_schema(schema),
    }


def rag_character_budget(schema):

    if is_large_schema(schema):

        return LARGE_SCHEMA_RAG_CHARACTERS

    return 24000


def rag_document_budget(schema):

    if is_large_schema(schema):

        return LARGE_SCHEMA_RAG_DOCUMENTS

    return 40


def measure_schema_reduction(schema):

    original = json.dumps(
        schema,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    compact = json.dumps(
        schema_prompt_context(schema),
        ensure_ascii=False,
        separators=(",", ":"),
    )

    before = len(original)

    after = len(compact)

    return {
        "columns": schema_column_count(schema),
        "original_characters": before,
        "compact_characters": after,
        "reduction_pct": round(
            (1 - after / before) * 100,
            2,
        ) if before else 0,
    }
