
from src.ingestion.loader import load_markdown_documents
from src.ingestion.chunker import chunk_documents


def main():

    documents = load_markdown_documents()

    chunks = chunk_documents(documents)

    print("=" * 60)
    print("RETAILOPS CHUNK INSPECTION")
    print("=" * 60)

    print(f"\nOriginal documents: {len(documents)}")
    print(f"Generated chunks: {len(chunks)}")

    for chunk in chunks:

        print("\n" + "-" * 60)

        print(
            f"Source: {chunk.metadata['source']}"
        )

        print(
            f"Category: {chunk.metadata['category']}"
        )

        print(
            f"Chunk index: {chunk.metadata['chunk_index']}"
        )

        print(
            f"Chunk size: {chunk.metadata['chunk_size']}"
        )

        print(
            f"Start index: {chunk.metadata.get('start_index')}"
        )

        print(
            f"Chunk ID: {chunk.metadata['chunk_id'][:16]}..."
        )

        print("\nCONTENT:\n")

        print(chunk.page_content)

    print("\n" + "=" * 60)
    print("CHUNK INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
