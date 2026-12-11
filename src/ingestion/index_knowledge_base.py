
from collections import defaultdict

from src.ingestion.loader import load_markdown_documents
from src.ingestion.vector_store import remove_missing_sources
from src.ingestion.chunker import chunk_documents
from src.ingestion.embeddings import create_embedding_model
from src.ingestion.vector_store import (
    create_vector_store,
    upsert_source_chunks,
    get_collection_count,
)


def index_knowledge_base() -> dict:
    """
    Load, chunk, embed and persist the knowledge base.

    Documents are grouped by source so each source can be
    independently updated in the vector database.
    """

    print("Loading knowledge base...")

    documents = load_markdown_documents()

    if not documents:
         raise ValueError(
        "No knowledge base documents found. "
        "Indexing aborted to protect existing vector data."
    )

    print(f"Documents loaded: {len(documents)}")

    print(f"Documents loaded: {len(documents)}")

    print("Chunking documents...")

    chunks = chunk_documents(documents)

    print(f"Chunks generated: {len(chunks)}")

    chunks_by_source = defaultdict(list)

    for chunk in chunks:
        source = chunk.metadata["source"]
        chunks_by_source[source].append(chunk)

    print("Initializing embedding model...")

    embeddings = create_embedding_model()

    print("Connecting to ChromaDB...")

    vector_store = create_vector_store(
        embeddings=embeddings,
    )

    source_results = {}

    print("Indexing documents...")

    for source, source_chunks in chunks_by_source.items():

        stored_count = upsert_source_chunks(
            vector_store=vector_store,
            chunks=source_chunks,
            source=source,
        )

        source_results[source] = stored_count

        print(
            f"Indexed {source}: "
            f"{stored_count} chunks"
        )

    active_sources = set(chunks_by_source.keys())

    removed_chunks = remove_missing_sources(
         vector_store=vector_store,
         active_sources=active_sources,
    )

    print(f"Removed obsolete chunks: {removed_chunks}")

    total_count = get_collection_count(
        vector_store,
    )

    result = {
        "documents_loaded": len(documents),
        "chunks_generated": len(chunks),
        "sources_indexed": len(source_results),
        "chunks_stored": sum(source_results.values()),
        "collection_total": total_count,
        "source_results": source_results,
    }

    print("\nIndexing completed.")

    print(f"Documents loaded: {result['documents_loaded']}")
    print(f"Chunks generated: {result['chunks_generated']}")
    print(f"Sources indexed: {result['sources_indexed']}")
    print(f"Chunks stored this run: {result['chunks_stored']}")
    print(f"Total collection records: {result['collection_total']}")

    return result


if __name__ == "__main__":
    index_knowledge_base()
