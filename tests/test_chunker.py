import hashlib

import pytest
from langchain_core.documents import Document

from src.ingestion.chunker import (
    chunk_documents,
    create_text_splitter,
)


def test_empty_document_list_returns_no_chunks() -> None:
    assert chunk_documents([]) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (8, -1),
        (8, 8),
    ],
)
def test_rejects_invalid_chunk_configuration(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        create_text_splitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def test_chunks_preserve_source_metadata_and_add_chunk_metadata() -> None:
    document = Document(
        page_content="Mayure knows how the retail store operates each day.",
        metadata={"source": "operations/store.md", "category": "operations"},
    )
    splitter = create_text_splitter(chunk_size=15, chunk_overlap=3)

    chunks = chunk_documents([document], splitter=splitter)

    assert len(chunks) > 1
    for index, chunk in enumerate(chunks):
        assert chunk.metadata["source"] == "operations/store.md"
        assert chunk.metadata["category"] == "operations"
        assert chunk.metadata["chunk_index"] == index
        assert isinstance(chunk.metadata["start_index"], int)
        assert chunk.metadata["start_index"] >= 0
        assert chunk.metadata["chunk_size"] == len(chunk.page_content)
        assert chunk.metadata["chunk_hash"] == hashlib.sha256(
            chunk.page_content.encode("utf-8")
        ).hexdigest()
        assert len(chunk.metadata["chunk_id"]) == 64


def test_repeated_input_produces_stable_chunk_ids() -> None:
    document = Document(
        page_content="A stable source document split into several chunks.",
        metadata={"source": "products/device.md"},
    )
    splitter = create_text_splitter(chunk_size=14, chunk_overlap=2)

    first_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunk_documents([document], splitter=splitter)
    ]
    second_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunk_documents([document], splitter=splitter)
    ]

    assert first_ids
    assert first_ids == second_ids
