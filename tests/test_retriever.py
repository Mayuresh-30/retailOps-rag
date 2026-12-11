from unittest.mock import Mock

import pytest

from src.retrieval.retriever import retrieve_documents


@pytest.mark.parametrize("query", ["", " ", "\n\t"])
def test_rejects_blank_query(query: str) -> None:
    with pytest.raises(ValueError, match="Query cannot be empty"):
        retrieve_documents(query, vector_store=Mock())


@pytest.mark.parametrize("k", [0, -1])
def test_rejects_non_positive_k(k: int) -> None:
    with pytest.raises(ValueError, match="k must be greater than zero"):
        retrieve_documents("return policy", vector_store=Mock(), k=k)


def test_passes_query_and_k_to_vector_store() -> None:
    expected_results = [(object(), 0.25)]
    vector_store = Mock()
    vector_store.similarity_search_with_score.return_value = expected_results

    results = retrieve_documents(
        "  return policy  ",
        vector_store=vector_store,
        k=3,
    )

    vector_store.similarity_search_with_score.assert_called_once_with(
        query="  return policy  ",
        k=3,
    )
    assert results is expected_results
