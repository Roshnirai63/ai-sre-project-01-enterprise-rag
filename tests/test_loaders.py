"""Tests for document loaders using real temp files."""

import pytest

from enterprise_rag.ingestion.loaders import (
    UnsupportedFileType,
    iter_supported_files,
    load_document,
)


def test_load_txt(tmp_path):
    f = tmp_path / "doc.txt"
    f.write_text("hello plain text", encoding="utf-8")
    doc = load_document(f)
    assert "hello plain text" in doc.text
    assert doc.metadata["extension"] == ".txt"
    assert doc.metadata["filename"] == "doc.txt"


def test_load_markdown(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("# Title\n\nBody text", encoding="utf-8")
    doc = load_document(f)
    assert "Body text" in doc.text


def test_load_html_strips_tags_and_scripts(tmp_path):
    f = tmp_path / "page.html"
    f.write_text(
        "<html><head><style>.x{}</style></head>"
        "<body><script>var a=1;</script><p>Visible</p></body></html>",
        encoding="utf-8",
    )
    doc = load_document(f)
    assert "Visible" in doc.text
    assert "var a=1" not in doc.text
    assert ".x{}" not in doc.text


def test_unsupported_extension_raises(tmp_path):
    f = tmp_path / "data.xyz"
    f.write_text("nope", encoding="utf-8")
    with pytest.raises(UnsupportedFileType):
        load_document(f)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.txt")


def test_iter_supported_files(tmp_path):
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.md").write_text("b", encoding="utf-8")
    (tmp_path / "c.xyz").write_text("c", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "d.html").write_text("<p>d</p>", encoding="utf-8")

    found = [p.name for p in iter_supported_files(tmp_path)]
    assert set(found) == {"a.txt", "b.md", "d.html"}
