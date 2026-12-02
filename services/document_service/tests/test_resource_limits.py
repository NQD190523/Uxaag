"""Tests for document-service resource limits.

Run from ``services/document_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
Covers: the front-matter title read cap, the save/create body cap (schema), the room file
and byte quotas (overwrite does not count as a new file), and the PDF page cap plus the
upload cleanup. PyMuPDF is replaced by a fake document; no real PDF is built.
"""

import asyncio
import io
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from starlette.datastructures import UploadFile

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from schemas.document import SaveMarkdownRequest  # noqa: E402
from services import document_converter as converter_mod  # noqa: E402
from services.markdown_store import MarkdownFileStore  # noqa: E402


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Point both the store and the converter at a temp storage root."""
    monkeypatch.setenv("DOCUMENT_STORAGE_ROOT", str(tmp_path / "storage"))
    monkeypatch.delenv("MAX_FILES_PER_ROOM", raising=False)
    monkeypatch.delenv("ROOM_STORAGE_MAX_BYTES", raising=False)
    return tmp_path / "storage"


# --- title read cap -----------------------------------------------------------------


def test_title_is_read_from_front_matter(storage):
    """A ``title:`` in the front matter is used as the display name."""
    store = MarkdownFileStore()
    path = store.root / "1" / "note.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("---\ntitle: My Title\n---\nbody", encoding="utf-8")
    assert store._markdown_title(path) == "My Title"


def test_title_search_stops_at_read_cap(storage):
    """A ``title:`` beyond the first 4096 bytes is not read; the file stem is used."""
    store = MarkdownFileStore()
    path = store.root / "1" / "big.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    filler = "---\n" + ("x" * 5000) + "\ntitle: Hidden\n"
    path.write_text(filler, encoding="utf-8")
    assert store._markdown_title(path) == "big"


# --- body cap (schema) ---------------------------------------------------------------


def test_save_body_over_cap_is_rejected():
    """A save body over MAX_MARKDOWN_CHARS fails validation (422 at the HTTP layer)."""
    from schemas import document as schema_mod

    with pytest.raises(ValidationError):
        SaveMarkdownRequest(content="x" * (schema_mod.MAX_MARKDOWN_CHARS + 1))
    assert SaveMarkdownRequest(content="ok").content == "ok"


# --- room quotas ---------------------------------------------------------------------


def test_file_count_limit_blocks_new_file_only(storage, monkeypatch):
    """At MAX_FILES_PER_ROOM a new file gets 409, but overwriting an existing one is allowed."""
    monkeypatch.setenv("MAX_FILES_PER_ROOM", "2")
    store = MarkdownFileStore()
    store.write_markdown(1, "a.md", "A")
    store.write_markdown(1, "b.md", "B")
    with pytest.raises(HTTPException) as exc:
        store.write_markdown(1, "c.md", "C")
    assert exc.value.status_code == 409
    # Overwrite does not count as a new file.
    store.write_markdown(1, "a.md", "A2")
    assert (store.root / "1" / "a.md").read_text(encoding="utf-8") == "A2"


def test_file_count_limit_applies_to_create(storage, monkeypatch):
    """The create path enforces the same file cap."""
    monkeypatch.setenv("MAX_FILES_PER_ROOM", "1")
    store = MarkdownFileStore()
    store.write_markdown(2, "only.md", "x")
    with pytest.raises(HTTPException) as exc:
        store.create_markdown_in_folder(2, folder="", filename="next.md", content="y")
    assert exc.value.status_code == 409


def test_room_storage_limit_returns_413_and_overwrite_uses_old_size(storage, monkeypatch):
    """The byte cap counts the room total; overwriting releases the old file's bytes."""
    monkeypatch.setenv("ROOM_STORAGE_MAX_BYTES", "100")
    store = MarkdownFileStore()
    store.write_markdown(3, "a.md", "x" * 60)
    with pytest.raises(HTTPException) as exc:
        store.write_markdown(3, "b.md", "y" * 50)  # 60 + 50 > 100
    assert exc.value.status_code == 413
    # Replacing a.md (60 bytes) with 90 bytes gives a room total of 90: allowed.
    store.write_markdown(3, "a.md", "z" * 90)
    assert (store.root / "3" / "a.md").stat().st_size == 90


def test_invalid_quota_env_falls_back_to_default(storage, monkeypatch):
    """A non-numeric limit uses the default instead of breaking writes."""
    from services.room_quota import max_files_per_room, room_storage_max_bytes

    monkeypatch.setenv("MAX_FILES_PER_ROOM", "many")
    monkeypatch.setenv("ROOM_STORAGE_MAX_BYTES", "-5")
    assert max_files_per_room() == 500
    assert room_storage_max_bytes() == 52_428_800


# --- PDF page cap and cleanup --------------------------------------------------------


class _FakePage:
    """Page stand-in: returns fixed text."""

    def __init__(self, text: str) -> None:
        """Store the text."""
        self.text = text

    def get_text(self, mode: str) -> str:
        """Return the page text regardless of mode."""
        return self.text


class _FakeDoc:
    """PyMuPDF document stand-in that records whether its pages were iterated."""

    def __init__(self, pages: list) -> None:
        """Keep the pages; start with zero iterations."""
        self._pages = pages
        self.page_count = len(pages)
        self.iterated = 0

    def __enter__(self):
        """Context manager entry (PyMuPDF documents support ``with``)."""
        return self

    def __exit__(self, *exc):
        """Context manager exit; never suppresses exceptions."""
        return False

    def __iter__(self):
        """Record that extraction started, then iterate the pages."""
        self.iterated += 1
        return iter(self._pages)


class _FakeFitz:
    """Replaces the ``fitz`` module: ``open`` returns a fixed document."""

    def __init__(self, pages: list) -> None:
        """Remember the pages each opened document will have."""
        self._pages = pages
        self.last_doc: _FakeDoc | None = None

    def open(self, path: str) -> _FakeDoc:
        """Return a fresh fake document and remember it for assertions."""
        self.last_doc = _FakeDoc(self._pages)
        return self.last_doc


def _upload(name: str = "report.pdf") -> UploadFile:
    """Build a small in-memory upload (content is irrelevant to the fake fitz)."""
    return UploadFile(file=io.BytesIO(b"%PDF-1.4 fake"), filename=name)


def test_page_cap_rejects_before_extraction(storage, monkeypatch):
    """Over MAX_PDF_PAGES: PdfPageLimitError, no page is extracted, and the PDF is removed."""
    monkeypatch.setenv("MAX_PDF_PAGES", "3")
    fake = _FakeFitz([_FakePage("t")] * 4)
    monkeypatch.setattr(converter_mod, "fitz", fake)
    conv = converter_mod.LightweightPdfMarkdownConverter()

    with pytest.raises(converter_mod.PdfPageLimitError) as exc:
        asyncio.run(conv.convert_pdf_to_markdown(chat_room_id=9, upload_file=_upload()))

    assert exc.value.page_count == 4 and exc.value.max_pages == 3
    assert fake.last_doc is not None and fake.last_doc.iterated == 0
    # The stored PDF is removed after the refusal; no orphan file is left in the room.
    room = storage / "9"
    assert not list(room.glob("*.pdf"))


def test_convert_within_cap_writes_markdown(storage, monkeypatch):
    """A PDF within the page cap is converted and its markdown file is written."""
    monkeypatch.setenv("MAX_PDF_PAGES", "5")
    monkeypatch.setattr(
        converter_mod, "fitz", _FakeFitz([_FakePage("Hello"), _FakePage("World")])
    )
    conv = converter_mod.LightweightPdfMarkdownConverter()

    result = asyncio.run(
        conv.convert_pdf_to_markdown(chat_room_id=8, upload_file=_upload("doc.pdf"))
    )

    assert "Hello" in result.markdown and "World" in result.markdown
    assert Path(result.markdown_path).is_file()
    assert Path(result.source_pdf_path).is_file()


def test_unreadable_pdf_error_does_not_echo_details(storage, monkeypatch):
    """A PyMuPDF open failure returns a generic 400 detail (no exception text)."""

    class _BrokenFitz:
        """``open`` always fails with a message containing a path."""

        def open(self, path):
            raise RuntimeError(f"cannot open {path} secret-detail")

    monkeypatch.setattr(converter_mod, "fitz", _BrokenFitz())
    conv = converter_mod.LightweightPdfMarkdownConverter()

    with pytest.raises(HTTPException) as exc:
        asyncio.run(conv.convert_pdf_to_markdown(chat_room_id=7, upload_file=_upload()))
    assert exc.value.status_code == 400
    assert "secret-detail" not in exc.value.detail
