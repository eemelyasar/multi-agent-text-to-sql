def include_business_rules(
    retrieved_documents: list[dict],
    available_documents: list[dict],
) -> list[dict]:

    business_documents = {
        document["id"]: {
            **document,
            "retrieval_source": "business_rule_context",
            "similarity": None,
            "distance": None,
        }
        for document in available_documents
        if document.get("id")
        and document.get("document_type") == "business_rule"
    }

    results = []
    seen_ids = set()

    for document in retrieved_documents:

        document_id = document.get("id")

        if not document_id or document_id in seen_ids:
            continue

        if document.get("document_type") == "business_rule":

            if document_id not in business_documents:
                continue

            item = {
                **document,
                **business_documents[document_id],
            }

        else:
            item = dict(document)

        results.append(item)
        seen_ids.add(document_id)

    for document_id, document in business_documents.items():

        if document_id not in seen_ids:

            results.append(dict(document))
            seen_ids.add(document_id)

    return results
