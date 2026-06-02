"""Document loaders.

Each loader extracts plain text from a source file and returns a
``LoadedDocument``. Dispatch is by file extension; unsupported types raise
``UnsupportedFileType``.
"""

from __future__ import annotations

from pathlib import Path

from enterprise_rag.models import LoadedDocument

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".html", ".htm", ".pdf"}


class UnsupportedFileType(ValueError):
    """Raised when a file's extension has no registered loader."""


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _load_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


_LOADERS = {
    ".txt": _load_text,
    ".md": _load_text,
    ".markdown": _load_text,
    ".html": _load_html,
    ".htm": _load_html,
    ".pdf": _load_pdf,
}


def load_document(path: str | Path) -> LoadedDocument:
    """Load a single file into a ``LoadedDocument``.

    Raises:
        FileNotFoundError: if the path does not exist.
        UnsupportedFileType: if the extension has no loader.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    ext = path.suffix.lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    text = loader(path)
    return LoadedDocument(
        source=str(path),
        text=text,
        metadata={"filename": path.name, "extension": ext},
    )


def iter_supported_files(directory: str | Path):
    """Yield supported files under ``directory`` (recursive), sorted."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path
