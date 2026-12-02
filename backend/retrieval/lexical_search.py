import math
from collections import Counter

from backend.retrieval.text_normalizer import tokenize_text


def lexical_search(
    question: str,
    documents: list[dict],
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:

    query_tokens = set(tokenize_text(question))

    if not query_tokens or not documents or top_k <= 0:
        return []

    tokenized_documents = [
        tokenize_text(doc.get("text", ""))
        for doc in documents
    ]

    document_count = len(tokenized_documents)

    document_lengths = [
        len(tokens)
        for tokens in tokenized_documents
    ]

    average_length = (
        sum(document_lengths) / document_count
    )

    if average_length == 0:
        return []

    document_frequency = Counter()

    for tokens in tokenized_documents:
        document_frequency.update(set(tokens))

    results = []

    for document, tokens in zip(
        documents,
        tokenized_documents,
    ):

        frequencies = Counter(tokens)
        document_length = len(tokens)

        score = 0.0

        for term in sorted(query_tokens):

            term_frequency = frequencies.get(term, 0)

            if term_frequency == 0:
                continue

            df = document_frequency[term]

            idf = math.log(
                1 + (
                    document_count - df + 0.5
                ) / (
                    df + 0.5
                )
            )

            denominator = term_frequency + k1 * (
                1 - b
                + b * document_length / average_length
            )

            score += idf * (
                term_frequency * (k1 + 1)
            ) / denominator

        if score > 0:

            results.append({
                **document,
                "lexical_score": float(score),
                "retrieval_source": "lexical_search",
            })

    results.sort(
        key=lambda doc: (
            -doc["lexical_score"],
            doc["id"],
        )
    )

    return results[:top_k]
