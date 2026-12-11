
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import CHROMA_DB_DIR


COLLECTION_NAME = "retailops_knowledge_base"


def create_vector_store(
    embeddings: Embeddings,
    persist_directory: Path = CHROMA_DB_DIR,
    collection_name: str = COLLECTION_NAME,
) -> Chroma:
    """
    Create or load a persistent Chroma collection.

    Existing collections are reused instead of recreated.
    """

    persist_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )


def get_collection_count(
    vector_store: Chroma,
) -> int:
    """
    Return the number of records in the collection.
    """

    result = vector_store.get()

    return len(result["ids"])


def get_existing_source_ids(
    vector_store: Chroma,
    source: str,
) -> list[str]:
    """
    Retrieve existing chunk IDs for a particular source.
    """

    result = vector_store.get(
        where={"source": source},
    )

    return result["ids"]


def upsert_source_chunks(
    vector_store: Chroma,
    chunks: list[Document],
    source: str,
) -> int:
    """
    Insert or update chunks belonging to one source document.

    Existing records are updated when their IDs match.
    Stale chunks from the same source are removed.

    Returns the number of chunks stored for the source.
    """

    if not chunks:
        return 0

    for chunk in chunks:
        if chunk.metadata.get("source") != source:
            raise ValueError(
                "All chunks must belong to the supplied source."
            )

        if not chunk.metadata.get("chunk_id"):
            raise ValueError(
                "Every chunk must have a chunk_id."
            )

    existing_ids = set(
        get_existing_source_ids(
            vector_store,
            source,
        )
    )

    new_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    if len(new_ids) != len(set(new_ids)):
        raise ValueError(
            f"Duplicate chunk IDs detected for {source}."
        )

    # Upsert new/changed chunks first.
    vector_store.add_documents(
        documents=chunks,
        ids=new_ids,
    )

    new_ids_set = set(new_ids)

    stale_ids = existing_ids - new_ids_set

    # Remove old chunks that are no longer part of this source.
    if stale_ids:
        vector_store.delete(
            ids=list(stale_ids),
        )

    return len(chunks)


def delete_source(
    vector_store: Chroma,
    source: str,
) -> int:
    """
    Delete all chunks belonging to a source document.

    Returns the number of records removed.
    """

    existing_ids = get_existing_source_ids(
        vector_store,
        source,
    )

    if existing_ids:
        vector_store.delete(
            ids=existing_ids,
        )

    return len(existing_ids)



def remove_missing_sources(
    vector_store: Chroma,
    active_sources: set[str],
) -> int:
    """
    Remove indexed documents that no longer exist
    in the active knowledge base.

    Returns the number of removed chunks.
    """

    collection_data = vector_store.get(
        include=["metadatas"],
    )

    existing_ids = collection_data["ids"]
    existing_metadatas = collection_data["metadatas"] or []

    obsolete_ids = []

    for record_id, metadata in zip(
        existing_ids,
        existing_metadatas,
    ):

        source = metadata.get("source")

        if source not in active_sources:
            obsolete_ids.append(record_id)

    if obsolete_ids:
        vector_store.delete(
            ids=obsolete_ids,
        )

    return len(obsolete_ids)
