from collections import Counter


def rerank_by_table(
    documents: list[dict],
    top_k: int = 5,
    max_per_table: int = 2,
) -> list[dict]:

    if top_k <= 0:
        return []

    if max_per_table <= 0:
        raise ValueError(
            "Tablo basina dokuman siniri pozitif olmalidir."
        )

    selected = []
    deferred = []
    table_counts = Counter()
    seen_ids = set()

    for document in documents:

        document_id = document.get("id")

        if not document_id or document_id in seen_ids:
            continue

        seen_ids.add(document_id)

        table = document.get("table", "")

        related_table = document.get("related_table", "")

        document_tables = {
            name
            for name in [table, related_table]
            if name and not name.startswith("__")
        }

        exceeds_limit = any(
            table_counts[name] >= max_per_table
            for name in document_tables
        )

        if exceeds_limit:
            deferred.append(dict(document))
            continue

        selected.append(dict(document))

        for name in document_tables:
            table_counts[name] += 1

        if len(selected) >= top_k:
            break

    if len(selected) < top_k:

        remaining = top_k - len(selected)

        selected.extend(deferred[:remaining])

    return selected[:top_k]
