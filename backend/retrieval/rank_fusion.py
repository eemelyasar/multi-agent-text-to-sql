def reciprocal_rank_fusion(
    semantic_results: list[dict],
    lexical_results: list[dict],
    top_k: int = 5,
    k: int = 60,
) -> list[dict]:

    if k <= 0:
        raise ValueError("RRF k pozitif olmalidir.")

    if top_k <= 0:
        return []

    merged = {}

    rankings = [
        ("semantic", semantic_results),
        ("lexical", lexical_results),
    ]

    for source, documents in rankings:

        seen = set()

        for rank, document in enumerate(documents, 1):

            document_id = document.get("id")

            if not document_id or document_id in seen:
                continue

            seen.add(document_id)

            if document_id not in merged:

                merged[document_id] = {
                    **document,
                    "rrf_score": 0.0,
                    "semantic_rank": None,
                    "lexical_rank": None,
                    "similarity": None,
                    "distance": None,
                    "lexical_score": None,
                }

            item = merged[document_id]

            item["rrf_score"] += 1.0 / (k + rank)

            item[f"{source}_rank"] = rank

            if source == "semantic":

                item["similarity"] = document.get(
                    "similarity"
                )

                item["distance"] = document.get(
                    "distance"
                )

            else:

                item["lexical_score"] = document.get(
                    "lexical_score"
                )

            item["retrieval_source"] = "hybrid_search"

    results = sorted(
        merged.values(),
        key=lambda doc: (
            -doc["rrf_score"],
            doc["id"],
        ),
    )

    return results[:top_k]
