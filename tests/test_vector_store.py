import pytest
from langchain_core.documents import Document

from src.ingestion.vector_store import (
    delete_source,
    remove_missing_sources,
    upsert_source_chunks,
)


class FakeVectorStore:
    def __init__(
        self,
        documents: list[tuple[str, Document]] | None = None,
    ) -> None:
        self.documents = dict(documents or [])
        self.add_calls: list[tuple[list[Document], list[str]]] = []
        self.delete_calls: list[list[str]] = []

    def get(
        self,
        where: dict[str, str] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, list]:
        records = self.documents.items()
        if where is not None:
            records = [
                (record_id, document)
                for record_id, document in records
                if all(
                    document.metadata.get(key) == value
                    for key, value in where.items()
                )
            ]

        ids = [record_id for record_id, _ in records]
        metadatas = [
            document.metadata for _, document in records
        ]
        return {"ids": ids, "metadatas": metadatas}

    def add_documents(
        self,
        documents: list[Document],
        ids: list[str],
    ) -> None:
        self.add_calls.append((documents, ids))
        self.documents.update(zip(ids, documents))

    def delete(self, ids: list[str]) -> None:
        self.delete_calls.append(ids)
        for record_id in ids:
            self.documents.pop(record_id, None)


def make_chunk(
    chunk_id: str | None,
    source: str = "products/phone.md",
    content: str = "chunk",
) -> Document:
    metadata = {"source": source}
    if chunk_id is not None:
        metadata["chunk_id"] = chunk_id
    return Document(page_content=content, metadata=metadata)


def test_upsert_adds_chunks_and_removes_stale_chunks() -> None:
    store = FakeVectorStore(
        [
            ("stale", make_chunk("stale")),
            ("keep", make_chunk("keep", content="old content")),
        ]
    )
    chunks = [
        make_chunk("keep", content="updated content"),
        make_chunk("new", content="new content"),
    ]

    count = upsert_source_chunks(store, chunks, "products/phone.md")

    assert count == 2
    assert set(store.documents) == {"keep", "new"}
    assert store.documents["keep"].page_content == "updated content"
    assert store.add_calls == [(chunks, ["keep", "new"])]
    assert store.delete_calls == [["stale"]]


@pytest.mark.parametrize(
    ("chunks", "message"),
    [
        (
            [make_chunk("duplicate"), make_chunk("duplicate")],
            "Duplicate chunk IDs",
        ),
        ([make_chunk(None)], "must have a chunk_id"),
        (
            [make_chunk("wrong-source", source="policies/returns.md")],
            "must belong to the supplied source",
        ),
    ],
)
def test_upsert_rejects_invalid_chunks(
    chunks: list[Document],
    message: str,
) -> None:
    store = FakeVectorStore()

    with pytest.raises(ValueError, match=message):
        upsert_source_chunks(store, chunks, "products/phone.md")

    assert not store.add_calls
    assert not store.delete_calls


def test_delete_source_removes_and_counts_all_source_chunks() -> None:
    store = FakeVectorStore(
        [
            ("phone-1", make_chunk("phone-1")),
            ("phone-2", make_chunk("phone-2")),
            (
                "return-policy",
                make_chunk("return-policy", source="policies/returns.md"),
            ),
        ]
    )

    deleted_count = delete_source(store, "products/phone.md")

    assert deleted_count == 2
    assert set(store.documents) == {"return-policy"}
    assert set(store.delete_calls[0]) == {"phone-1", "phone-2"}


def test_delete_missing_source_returns_zero_without_deleting() -> None:
    store = FakeVectorStore()

    assert delete_source(store, "products/missing.md") == 0
    assert not store.delete_calls


def test_remove_missing_sources_deletes_obsolete_and_unattributed_chunks() -> None:
    store = FakeVectorStore(
        [
            ("active", make_chunk("active", source="products/phone.md")),
            ("obsolete", make_chunk("obsolete", source="products/old.md")),
            (
                "unattributed",
                Document(page_content="unknown", metadata={}),
            ),
        ]
    )

    removed_count = remove_missing_sources(
        store,
        active_sources={"products/phone.md"},
    )

    assert removed_count == 2
    assert set(store.documents) == {"active"}
    assert set(store.delete_calls[0]) == {"obsolete", "unattributed"}
