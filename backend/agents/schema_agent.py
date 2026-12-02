from backend.db import get_schema, get_relationships
from backend.retrieval.documents import schema_to_documents
from backend.retrieval.business_context import include_business_rules
from backend.retrieval.vector_store import search_schema
from backend.retrieval.hybrid_search import hybrid_search_schema
from backend.retrieval.table_reranker import rerank_by_table


def expand_related_tables(
    initial_tables: list[str],
    relationships: list[dict],
    available_tables: list[str],
    max_depth: int = 1,
) -> list[str]:

    lookup = {
        name.casefold(): name
        for name in available_tables
    }

    visited = {
        lookup[name.casefold()]
        for name in initial_tables
        if name.casefold() in lookup
    }

    frontier = set(visited)
    expanded = []

    for _ in range(max(0, max_depth)):

        next_frontier = set()

        for relation in relationships:

            source = lookup.get(
                relation["from_table"].casefold()
            )

            target = lookup.get(
                relation["to_table"].casefold()
            )

            if source is None or target is None:
                continue

            if source in frontier and target not in visited:
                next_frontier.add(target)

            if target in frontier and source not in visited:
                next_frontier.add(source)

        if not next_frontier:
            break

        expanded.extend(sorted(next_frontier))
        visited.update(next_frontier)
        frontier = next_frontier

    return expanded


def get_retrieval_parameters(
    complexity: str = "simple",
    retrieval_attempts: int = 0,
) -> dict:

    profiles = {
        "simple": (5, 1),
        "moderate": (8, 2),
        "complex": (12, 3),
    }

    base_top_k, base_depth = profiles.get(
        complexity,
        profiles["simple"],
    )

    previous_attempts = max(0, retrieval_attempts)

    return {
        "top_k": min(
            20,
            base_top_k + 3 * previous_attempts,
        ),
        "expansion_depth": min(
            3,
            base_depth + previous_attempts,
        ),
    }


class SchemaAgent:



    def retrieve(
        self,
        question: str,
        required_tables: list[str] | None = None,
        expansion_depth: int = 1,
        top_k: int = 5,
        retrieval_method: str = "semantic",
    ) -> dict:

        top_k = min(20, max(1, top_k))
        expansion_depth = min(3, max(0, expansion_depth))

        full_schema = get_schema()

        table_lookup = {
            name.casefold(): name
            for name in full_schema
        }

        resolved_tables = []
        missing_tables = []
        seen_tables = set()

        for requested_table in required_tables or []:

            requested_table = requested_table.strip()

            if not requested_table:
                continue

            normalized = requested_table.casefold()

            if normalized in seen_tables:
                continue

            seen_tables.add(normalized)

            actual_table = table_lookup.get(normalized)

            if actual_table is None:
                missing_tables.append(requested_table)
                continue

            resolved_tables.append(actual_table)

        if retrieval_method == "semantic":
            retrieved_documents = search_schema(
                question=question,
                top_k=top_k,
            )

        elif retrieval_method == "hybrid":
            retrieved_documents = hybrid_search_schema(
                question=question,
                top_k=top_k,
            )

        elif retrieval_method == "hybrid_reranked":
            candidates = hybrid_search_schema(
                question=question,
                top_k=top_k * 2,
                candidate_multiplier=1,
            )

            retrieved_documents = rerank_by_table(
                documents=candidates,
                top_k=top_k,
                max_per_table=2,
            )

        else:
            raise ValueError(
                f"Gecersiz arastirma yontemi: {retrieval_method}"
            )

        retrieved_documents = [
            dict(doc)
            for doc in retrieved_documents
        ]

        document_ids = {
            doc["id"]
            for doc in retrieved_documents
        }

        if resolved_tables:

            for doc in schema_to_documents():

                if doc["document_type"] != "table":
                    continue

                if doc["table"] not in resolved_tables:
                    continue

                if doc["id"] in document_ids:
                    continue

                retrieved_documents.append({
                    **doc,
                    "similarity": None,
                    "distance": None,
                    "retrieval_source": "required_table",
                })

                document_ids.add(doc["id"])


        relationships = get_relationships()

        semantic_tables = set()

        for doc in retrieved_documents:

            if doc.get("retrieval_source") == "required_table":
                continue

            for field in ("table", "related_table"):

                name = doc.get(field)

                if not name:
                    continue

                actual = table_lookup.get(name.casefold())

                if actual is not None:
                    semantic_tables.add(actual)

        initial_tables = sorted(
            semantic_tables | set(resolved_tables)
        )

        related_tables = expand_related_tables(
            initial_tables=initial_tables,
            relationships=relationships,
            available_tables=list(full_schema.keys()),
            max_depth=expansion_depth,
        )

        selected_tables = set(
            initial_tables + related_tables
        )

        if selected_tables:

            for doc in schema_to_documents():

                if doc["id"] in document_ids:
                    continue

                document_type = doc.get("document_type")
                source = None

                if (
                    document_type == "table"
                    and doc["table"] in related_tables
                ):
                    source = "relationship_expansion"

                elif (
                    document_type == "relationship"
                    and doc["table"] in selected_tables
                    and doc.get("related_table") in selected_tables
                ):
                    source = "foreign_key_context"

                if source is not None:

                    retrieved_documents.append({
                        **doc,
                        "similarity": None,
                        "distance": None,
                        "retrieval_source": source,
                    })

                    document_ids.add(doc["id"])

        for doc in retrieved_documents:
            doc.setdefault(
                "retrieval_source",
                "semantic_search",
            )


        retrieved_documents = include_business_rules(
            retrieved_documents=retrieved_documents,
            available_documents=schema_to_documents(),
        )

        return {
            "schema": full_schema,
            "retrieved_documents": retrieved_documents,
            "table_names": list(full_schema.keys()),
            "required_tables": resolved_tables,
            "missing_required_tables": missing_tables,
            "semantic_tables": (
                sorted(semantic_tables)
                if retrieval_method == "semantic"
                else []
            ),
            "retrieved_tables": sorted(semantic_tables),
            "retrieval_method": retrieval_method,
            "related_tables": related_tables,
            "selected_tables": sorted(selected_tables),
            "relationships": relationships,
            "expansion_depth": expansion_depth,
            "top_k": top_k,
        }
