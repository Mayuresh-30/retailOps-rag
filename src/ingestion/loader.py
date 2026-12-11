
from pathlib import Path
import hashlib

from langchain_core.documents import Document

from src.config import KNOWLEDGE_BASE_DIR


class KnowledgeBaseError(Exception):
    """Base exception for knowledge-base loading errors."""


class DocumentLoadError(KnowledgeBaseError):
    """Raised when one or more documents cannot be loaded."""


def discover_markdown_files(
    knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR,
) -> list[Path]:
    """
    Discover Markdown files recursively in the knowledge base.

    Returns:
        A deterministically sorted list of Markdown file paths.

    Raises:
        FileNotFoundError: If the knowledge-base directory is missing.
        NotADirectoryError: If the supplied path is not a directory.
        KnowledgeBaseError: If no Markdown files are found.
    """

    if not knowledge_base_dir.exists():
        raise FileNotFoundError(
            f"Knowledge base directory does not exist: "
            f"{knowledge_base_dir}"
        )

    if not knowledge_base_dir.is_dir():
        raise NotADirectoryError(
            f"Expected a directory, got: {knowledge_base_dir}"
        )

    markdown_files = [
        path
        for path in knowledge_base_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".md"
    ]

    markdown_files.sort(
        key=lambda path: path.relative_to(
            knowledge_base_dir
        ).as_posix().casefold()
    )

    if not markdown_files:
        raise KnowledgeBaseError(
            f"No Markdown documents found in: {knowledge_base_dir}"
        )

    return markdown_files


def validate_document_content(
    content: str,
    file_path: Path,
) -> None:
    """
    Validate the extracted document content.

    Currently checks whether the document is empty.
    """

    if not content or not content.strip():
        raise ValueError(
            f"Document is empty: {file_path.name}"
        )


def build_document_metadata(
    file_path: Path,
    knowledge_base_dir: Path,
    content: str,
) -> dict[str, str]:
    """
    Build metadata associated with a loaded document.
    """

    relative_path = file_path.relative_to(
        knowledge_base_dir
    )

    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    category = (
        relative_path.parts[0]
        if len(relative_path.parts) > 1
        else "general"
    )

    return {
        "source": relative_path.as_posix(),
        "file_name": file_path.name,
        "category": category,
        "file_type": file_path.suffix.lower(),
        "content_hash": content_hash,
    }


def load_markdown_documents(
    knowledge_base_dir: Path = KNOWLEDGE_BASE_DIR,
) -> list[Document]:
    """
    Load, validate and convert Markdown files into
    LangChain Document objects.

    If any document fails validation or reading,
    the operation fails with details of all failures.
    """

    markdown_files = discover_markdown_files(
        knowledge_base_dir
    )

    documents: list[Document] = []
    errors: list[str] = []

    for file_path in markdown_files:

        try:
            content = file_path.read_text(
                encoding="utf-8"
            )

            validate_document_content(
                content,
                file_path,
            )

            metadata = build_document_metadata(
                file_path,
                knowledge_base_dir,
                content,
            )

            document = Document(
                page_content=content,
                metadata=metadata,
            )

            documents.append(document)

        except (OSError, UnicodeError, ValueError) as exc:
            errors.append(
                f"{file_path.name}: {exc}"
            )

    if errors:
        error_details = "\n".join(
            f"- {error}" for error in errors
        )

        raise DocumentLoadError(
            "Failed to load one or more documents:\n"
            f"{error_details}"
        )

    return documents
