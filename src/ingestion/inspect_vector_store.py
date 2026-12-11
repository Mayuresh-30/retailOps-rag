
from src.ingestion.embeddings import create_embedding_model
from src.ingestion.vector_store import (
    create_vector_store,
    get_collection_count,
)


def main():

    print("Loading embedding model...")

    embeddings = create_embedding_model()

    vector_store = create_vector_store(
        embeddings=embeddings,
    )

    print("\nVector database inspection")

    print(
        "Total stored chunks:",
        get_collection_count(vector_store),
    )

    data = vector_store.get(
        include=["documents", "metadatas"],
    )

    print("\nStored records:\n")

    for index, record_id in enumerate(data["ids"]):

        metadata = data["metadatas"][index]

        document = data["documents"][index]

        print("-" * 50)

        print("ID:", record_id[:20])

        print("Source:", metadata["source"])

        print("Category:", metadata["category"])

        print("Chunk index:", metadata["chunk_index"])

        print("Content:", document[:250])


if __name__ == "__main__":
    main()
