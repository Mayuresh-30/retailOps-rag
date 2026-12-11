from src.ingestion.embeddings import create_embedding_model
from src.ingestion.vector_store import create_vector_store
from src.retrieval.retriever import retrieve_documents


def main():

    print("Initializing embedding model...")

    embeddings = create_embedding_model()

    print("Connecting to vector database...")

    vector_store = create_vector_store(
        embeddings=embeddings,
    )

    queries = [
        "My delivery tracking has not updated for three days. What should I do?",
        "Can I return my phone after 12 days?",
        "Which smartphone has 256 GB storage?",
        "What should warehouse staff do when stock arrives damaged?",
        "Which products have a 12-month warranty?",
    ]

    for query in queries:

        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = retrieve_documents(
            query=query,
            vector_store=vector_store,
        )

        for rank, (document, score) in enumerate(results, start=1):

            print(f"\nRank: {rank}")
            print(f"Distance: {score:.4f}")
            print(f"Source: {document.metadata.get('source')}")
            print(f"Chunk: {document.metadata.get('chunk_index')}")

            print("\nRetrieved content:")
            print(document.page_content)

            print("-" * 60)


if __name__ == "__main__":
    main()