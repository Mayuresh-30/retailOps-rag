
from src.ingestion.embeddings import create_embedding_model
from src.ingestion.vector_store import create_vector_store
from src.pipeline.rag_chain import answer_question


def main():

    print("Initializing embedding model...")
    embeddings = create_embedding_model()

    print("Connecting to ChromaDB...")
    vector_store = create_vector_store(
        embeddings=embeddings
    )

    question = "Can I return my phone after 12 days?"

    print("\nQuestion:", question)
    print("\nGenerating answer...\n")

    result = answer_question(
        question=question,
        vector_store=vector_store,
    )

    print("=" * 70)
    print("ANSWER")
    print("=" * 70)
    print(result["answer"])

    print("\n" + "=" * 70)
    print("SOURCES")
    print("=" * 70)

    for source in result["sources"]:
        print(
            f'{source["source"]} '
            f'(Chunk: {source["chunk_index"]})'
        )

    print("\nRetrieved chunks:", result["retrieved_count"])


if __name__ == "__main__":
    main()
