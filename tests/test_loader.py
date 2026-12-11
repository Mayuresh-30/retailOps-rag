import hashlib
from pathlib import Path

import pytest

from src.ingestion.loader import (
    DocumentLoadError,
    KnowledgeBaseError,
    discover_markdown_files,
    load_markdown_documents,
)


def test_discovers_markdown_files_recursively_in_deterministic_order(
    tmp_path: Path,
) -> None:
    paths = [
        tmp_path / "products" / "zebra.md",
        tmp_path / "policies" / "nested" / "returns.MD",
        tmp_path / "policies" / "shipping.md",
        tmp_path / "readme.txt",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("content", encoding="utf-8")

    discovered = discover_markdown_files(tmp_path)

    assert [path.relative_to(tmp_path).as_posix() for path in discovered] == [
        "policies/nested/returns.MD",
        "policies/shipping.md",
        "products/zebra.md",
    ]


def test_loads_document_with_relative_source_and_content_metadata(
    tmp_path: Path,
) -> None:
    content = "# Return policy\nItems can be returned within 30 days."
    source_path = tmp_path / "policies" / "returns.md"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(content, encoding="utf-8")

    [document] = load_markdown_documents(tmp_path)

    assert document.page_content == content
    assert document.metadata == {
        "source": "policies/returns.md",
        "file_name": "returns.md",
        "category": "policies",
        "file_type": ".md",
        "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
    }


def test_missing_directory_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_markdown_files(tmp_path / "missing")


def test_directory_without_markdown_files_raises_knowledge_base_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.txt").write_text("not markdown", encoding="utf-8")

    with pytest.raises(KnowledgeBaseError, match="No Markdown documents"):
        load_markdown_documents(tmp_path)


def test_empty_markdown_content_raises_document_load_error(
    tmp_path: Path,
) -> None:
    (tmp_path / "empty.md").write_text(" \n\t", encoding="utf-8")

    with pytest.raises(DocumentLoadError, match="empty.md"):
        load_markdown_documents(tmp_path)


def test_read_failure_raises_document_load_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "unreadable.md"
    source_path.write_text("content", encoding="utf-8")
    original_read_text = Path.read_text

    def fail_for_target(
        path: Path,
        *args: object,
        **kwargs: object,
    ) -> str:
        if path == source_path:
            raise OSError("simulated read failure")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_for_target)

    with pytest.raises(DocumentLoadError, match="simulated read failure"):
        load_markdown_documents(tmp_path)
