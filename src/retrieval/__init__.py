from langchain_chroma import Chroma

from src.config import RETRIEVAL_TOP_K


def retrieve_documents(
    query: str,
    vector_store: Chroma,
    k: int = RETRIEVAL_TOP_K,
) -> list[tuple]:

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    results = vector_store.similarity_search_with_score(
        query=query,
        k=k,
    )

    return results