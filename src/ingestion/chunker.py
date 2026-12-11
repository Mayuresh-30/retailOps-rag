
import hashlib
from collections import defaultdict

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_SIZE, CHUNK_OVERLAP


def create_text_splitter(
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """
    Create a configurable recursive text splitter.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
        strip_whitespace=True,
    )


def generate_chunk_id(
    source: str,
    chunk_index: int,
    content: str,
) -> str:
    """
    Generate a deterministic ID for each document chunk.
    """

    unique_content = (
        f"{source}:{chunk_index}:{content}"
    )

    return hashlib.sha256(
        unique_content.encode("utf-8")
    ).hexdigest()


def chunk_documents(
    documents: list[Document],
    splitter: RecursiveCharacterTextSplitter | None = None,
) -> list[Document]:
    """
    Split loaded documents into smaller chunks.

    Preserves original metadata and adds:
    - chunk_index
    - start_index
    - chunk_id
    - chunk_hash
    - chunk_size
    """

    if not documents:
        return []

    for document in documents:

        if not isinstance(document, Document):
            raise TypeError(
                "Every input must be a LangChain Document."
            )

        if not document.page_content.strip():
            raise ValueError(
                "Cannot chunk an empty document."
            )

    if splitter is None:
        splitter = create_text_splitter()

    split_documents = splitter.split_documents(documents)

    chunked_documents: list[Document] = []

    source_counters: dict[str, int] = defaultdict(int)

    for document in split_documents:

        source = document.metadata.get(
            "source",
            "unknown",
        )

        chunk_index = source_counters[source]

        source_counters[source] += 1

        content = document.page_content

        chunk_hash = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()

        chunk_id = generate_chunk_id(
            source=source,
            chunk_index=chunk_index,
            content=content,
        )

        metadata = {
            **document.metadata,
            "chunk_index": chunk_index,
            "chunk_id": chunk_id,
            "chunk_hash": chunk_hash,
            "chunk_size": len(content),
        }

        chunked_document = Document(
            page_content=content,
            metadata=metadata,
        )

        chunked_documents.append(chunked_document)

    return chunked_documents
