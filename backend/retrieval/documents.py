import json
from pathlib import Path

from backend.config import PROJECT_ROOT
from backend.db import get_schema, get_relationships, get_database_path


DICTIONARY_PATH = PROJECT_ROOT / "data" / "data_dictionary.json"



def get_dictionary_path(
    database_path: Path | None = None,
) -> Path:

    active_database = Path(
        database_path
        if database_path is not None
        else get_database_path()
    ).resolve()

    demo_database = (
        PROJECT_ROOT / "data" / "demo.db"
    ).resolve()

    if active_database == demo_database:
        return DICTIONARY_PATH

    return active_database.with_name(
        active_database.name + ".dictionary.json"
    )


def load_data_dictionary() -> dict:

    dictionary_path = get_dictionary_path()

    if not dictionary_path.exists():
        return {}

    with dictionary_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        dictionary = json.load(file)

    if not isinstance(dictionary, dict):
        raise ValueError(
            "Data Dictionary bir JSON nesnesi olmalidir."
        )

    return dictionary


def schema_to_documents() -> list[dict[str, str]]:
    schema = get_schema()
    dictionary = load_data_dictionary()

    table_descriptions = dictionary.get("tables", {})
    documents = []

    for table_name, columns in schema.items():
        table_info = table_descriptions.get(table_name, {})
        table_description = table_info.get(
            "description",
            "Tablo açıklaması bulunamadı.",
        )

        column_descriptions = table_info.get("columns", {})

        column_lines = []

        for column in columns:
            column_name = column["name"]
            column_type = column["type"]

            description = column_descriptions.get(
                column_name,
                "Açıklama bulunamadı.",
            )

            column_lines.append(
                f"- {column_name} ({column_type}): {description}"
            )

        document_text = (
            f"Tablo: {table_name}\n"
            f"Açıklama: {table_description}\n"
            f"Kolonlar:\n"
            + "\n".join(column_lines)
        )

        documents.append(
            {
                "id": f"table_{table_name}",
                "document_type": "table",
                "table": table_name,
                "text": document_text,
            }
        )

        for column in columns:
            column_name = column["name"]
            column_type = column["type"]

            description = column_descriptions.get(
                column_name,
                "Aciklama bulunamadi.",
            )

            attributes = []

            if column.get("primary_key"):
                attributes.append("PRIMARY KEY")

            if column.get("not_null"):
                attributes.append("NOT NULL")

            column_text = "\n".join([
                f"Tablo: {table_name}",
                f"Tablo aciklamasi: {table_description}",
                f"Sutun: {column_name}",
                f"Tam sutun adi: {table_name}.{column_name}",
                f"Veri tipi: {column_type}",
                f"Aciklama: {description}",
                "Ozellikler: " + ", ".join(attributes),
            ])

            documents.append({
                "id": f"column_{table_name}.{column_name}",
                "table": table_name,
                "text": column_text,
                "document_type": "column",
                "column": column_name,
            })

    relationships = get_relationships()
    grouped_relationships = {}

    for relation in relationships:
        key = (
            relation["from_table"],
            relation["relationship_id"],
        )

        grouped_relationships.setdefault(key, []).append(relation)

    for key, relations in grouped_relationships.items():
        relations = sorted(
            relations,
            key=lambda item: item["sequence"],
        )

        first = relations[0]
        from_table = first["from_table"]
        to_table = first["to_table"]

        conditions = [
            f"{item['from_table']}.{item['from_column']} = "
            f"{item['to_table']}.{item['to_column']}"
            for item in relations
        ]

        join_condition = " AND ".join(conditions)

        relationship_text = "\n".join([
            "Gercek SQLite Foreign Key iliskisi",
            f"Kaynak tablo: {from_table}",
            f"Hedef tablo: {to_table}",
            f"JOIN kosulu: {join_condition}",
            f"Sutun eslesme sayisi: {len(relations)}",
            f"ON UPDATE: {first['on_update']}",
            f"ON DELETE: {first['on_delete']}",
        ])

        documents.append({
            "id": f"relationship_{key[0]}_{key[1]}",
            "table": from_table,
            "related_table": to_table,
            "document_type": "relationship",
            "text": relationship_text,
        })

    business_rules = dictionary.get("business_rules", [])

    if business_rules:
        documents.append(
            {
                "id": "database_business_rules",
                "document_type": "business_rule",
                "table": "__business_rules__",
                "text": (
                    "Veritabanı iş kuralları:\n"
                    + "\n".join(business_rules)
                ),
            }
        )

    return documents
