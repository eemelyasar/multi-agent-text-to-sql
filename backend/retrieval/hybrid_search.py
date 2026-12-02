from backend.retrieval.documents import schema_to_documents
from backend.retrieval.vector_store import search_schema
from backend.retrieval.lexical_search import lexical_search
from backend.retrieval.rank_fusion import reciprocal_rank_fusion


def hybrid_search_schema(
    question: str,
    top_k: int = 5,
    candidate_multiplier: int = 2,
    rrf_k: int = 60,
) -> list[dict]:

    if not question.strip() or top_k <= 0:
        return []

    if candidate_multiplier < 1:
        raise ValueError(
            "Candidate multiplier en az 1 olmalidir."
        )

    if rrf_k <= 0:
        raise ValueError("RRF k pozitif olmalidir.")

    candidate_count = top_k * candidate_multiplier

    semantic_results = search_schema(
        question=question,
        top_k=candidate_count,
    )

    lexical_results = lexical_search(
        question=question,
        documents=schema_to_documents(),
        top_k=candidate_count,
    )

    return reciprocal_rank_fusion(
        semantic_results=semantic_results,
        lexical_results=lexical_results,
        top_k=top_k,
        k=rrf_k,
    )
