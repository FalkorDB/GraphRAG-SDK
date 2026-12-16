"""Tests for ingestion/loaders/ — TextLoader and PdfLoader."""

from __future__ import annotations

import logging
import zlib

import pytest

from graphrag_sdk.core.exceptions import LoaderError
from graphrag_sdk.ingestion.loaders.pdf_loader import PdfLoader, read_pdf_pages
from graphrag_sdk.ingestion.loaders.text_loader import TextLoader


def _shared_stream_pdf(path, pages: int, lines: int) -> int:
    """A PDF whose ``pages`` pages all draw one compressed content stream of
    ``lines`` lines of text: a small file that extracts to far more text.
    Returns its size in bytes."""
    line = b"(The quick brown fox jumps over the lazy dog again) '\n"
    # 3-point text, 4 points apart, from y=830: up to 200 lines stay on the page,
    # which PyMuPDF requires (it leaves out text drawn off the page).
    body = zlib.compress(b"BT /F1 3 Tf 10 830 Td 4 TL\n" + line * lines + b"ET", 9)
    objs = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        4: b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(body) + body + b"\nendstream",
    }
    for i in range(pages):
        objs[5 + i] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>"
        )
    kids = b" ".join(b"%d 0 R" % (5 + i) for i in range(pages))
    objs[2] = b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % pages
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for oid in sorted(objs):
        offsets[oid] = len(out)
        out += b"%d 0 obj\n" % oid + objs[oid] + b"\nendobj\n"
    xref, size = len(out), max(objs) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % size
    out += b"".join(b"%010d 00000 n \n" % offsets[oid] for oid in range(1, size))
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (size, xref)
    path.write_bytes(bytes(out))
    return len(out)


class TestTextLoader:
    async def test_load_text_file(self, ctx, tmp_path):
        file = tmp_path / "test.txt"
        file.write_text("Hello, GraphRAG!")
        loader = TextLoader()
        result = await loader.load(str(file), ctx)
        assert result.text == "Hello, GraphRAG!"
        assert result.document_info.path == str(file)
        assert result.document_info.metadata["loader"] == "text"

    async def test_load_markdown_file(self, ctx, tmp_path):
        file = tmp_path / "doc.md"
        file.write_text("# Title\n\nSome content here.")
        loader = TextLoader()
        result = await loader.load(str(file), ctx)
        assert "# Title" in result.text
        assert result.document_info.metadata["suffix"] == ".md"

    async def test_file_not_found(self, ctx):
        loader = TextLoader()
        with pytest.raises(LoaderError, match="File not found"):
            await loader.load("/nonexistent/path.txt", ctx)

    async def test_metadata_has_size(self, ctx, tmp_path):
        file = tmp_path / "sized.txt"
        content = "X" * 42
        file.write_text(content)
        loader = TextLoader()
        result = await loader.load(str(file), ctx)
        assert result.document_info.metadata["size_bytes"] == 42

    async def test_empty_file(self, ctx, tmp_path):
        file = tmp_path / "empty.txt"
        file.write_text("")
        loader = TextLoader()
        result = await loader.load(str(file), ctx)
        assert result.text == ""

    async def test_custom_encoding(self, ctx, tmp_path):
        file = tmp_path / "latin.txt"
        file.write_bytes("café".encode())
        loader = TextLoader(encoding="utf-8")
        result = await loader.load(str(file), ctx)
        assert "café" in result.text

    async def test_document_info_has_uid(self, ctx, tmp_path):
        file = tmp_path / "uid.txt"
        file.write_text("content")
        loader = TextLoader()
        result = await loader.load(str(file), ctx)
        assert result.document_info.uid  # non-empty UUID

    async def test_read_failure_is_logged_and_typed(self, ctx, tmp_path, monkeypatch, caplog):
        file = tmp_path / "unreadable.txt"
        file.write_text("content")
        loader = TextLoader()

        def fail_read_text(*args, **kwargs):
            raise PermissionError("denied")

        monkeypatch.setattr("pathlib.Path.read_text", fail_read_text)
        with caplog.at_level(logging.ERROR, logger="graphrag_sdk.ingestion.loaders.text_loader"):
            with pytest.raises(LoaderError, match="Failed to read"):
                await loader.load(str(file), ctx)
        assert "Failed to read text file" in caplog.text


class TestPdfLoader:
    """PDF loader tests — skipped if no PDF backend is installed."""

    @pytest.fixture
    def pdf_available(self):
        try:
            import pypdf  # noqa: F401
        except ImportError:
            try:
                import fitz  # noqa: F401
            except ImportError:
                pytest.skip("no PDF backend installed (pypdf or pymupdf)")

    async def test_file_not_found(self, ctx, pdf_available):
        from graphrag_sdk.ingestion.loaders.pdf_loader import PdfLoader

        loader = PdfLoader()
        with pytest.raises(LoaderError, match="PDF file not found"):
            await loader.load("/nonexistent.pdf", ctx)

    async def test_prefers_pymupdf_when_available(self, ctx, tmp_path, monkeypatch):
        """When both backends are wired, PyMuPDF path runs and metadata reflects it."""
        from graphrag_sdk.core.models import DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.loaders import pdf_loader as pdf_mod

        file = tmp_path / "stub.pdf"
        file.write_bytes(b"%PDF-stub")
        calls: dict[str, int] = {"pymupdf": 0, "pypdf": 0}

        def fake_pymupdf(self, path):
            calls["pymupdf"] += 1
            return DocumentOutput(
                text="pymupdf-text",
                document_info=DocumentInfo(
                    path=str(path),
                    metadata={"page_count": 1, "loader": "pdf", "pdf_backend": "pymupdf"},
                ),
            )

        def fake_pypdf(self, path):
            calls["pypdf"] += 1
            raise AssertionError("pypdf should not be used when pymupdf succeeds")

        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pymupdf", fake_pymupdf)
        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pypdf", fake_pypdf)

        result = await pdf_mod.PdfLoader().load(str(file), ctx)
        assert result.document_info.metadata["pdf_backend"] == "pymupdf"
        assert calls == {"pymupdf": 1, "pypdf": 0}

    async def test_falls_back_to_pypdf_when_pymupdf_missing(self, ctx, tmp_path, monkeypatch):
        """If PyMuPDF raises ImportError, loader falls back to pypdf and marks backend."""
        from graphrag_sdk.core.models import DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.loaders import pdf_loader as pdf_mod

        file = tmp_path / "stub.pdf"
        file.write_bytes(b"%PDF-stub")

        def fake_pymupdf(self, path):
            raise ImportError("fitz not installed")

        def fake_pypdf(self, path):
            return DocumentOutput(
                text="pypdf-text",
                document_info=DocumentInfo(
                    path=str(path),
                    metadata={"page_count": 1, "loader": "pdf", "pdf_backend": "pypdf"},
                ),
            )

        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pymupdf", fake_pymupdf)
        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pypdf", fake_pypdf)

        result = await pdf_mod.PdfLoader().load(str(file), ctx)
        assert result.document_info.metadata["pdf_backend"] == "pypdf"

    async def test_pymupdf_open_failure_is_logged_and_typed(
        self, ctx, tmp_path, monkeypatch, caplog
    ):
        from graphrag_sdk.ingestion.loaders import pdf_loader as pdf_mod

        file = tmp_path / "corrupt.pdf"
        file.write_bytes(b"%PDF-corrupt")

        class FakeFitz:
            @staticmethod
            def open(path):
                raise RuntimeError("corrupt pdf")

        monkeypatch.setitem(__import__("sys").modules, "fitz", FakeFitz)
        with caplog.at_level(logging.ERROR, logger="graphrag_sdk.ingestion.loaders.pdf_loader"):
            with pytest.raises(LoaderError, match="Failed to read PDF"):
                await pdf_mod.PdfLoader().load(str(file), ctx)
        assert "Failed to read PDF" in caplog.text
        assert "PyMuPDF" in caplog.text

    async def test_raises_when_no_backend_installed(self, ctx, tmp_path, monkeypatch):
        """With neither backend available, a clear install message is raised."""
        from graphrag_sdk.ingestion.loaders import pdf_loader as pdf_mod

        file = tmp_path / "stub.pdf"
        file.write_bytes(b"%PDF-stub")

        def missing(self, path):
            raise ImportError("not installed")

        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pymupdf", missing)
        monkeypatch.setattr(pdf_mod.PdfLoader, "_load_with_pypdf", missing)

        with pytest.raises(ImportError, match=r"graphrag-sdk\[pdf"):
            await pdf_mod.PdfLoader().load(str(file), ctx)

    async def test_a_small_pdf_that_expands_is_stopped_at_the_limits(
        self, ctx, tmp_path, pdf_available
    ):
        path = tmp_path / "expands.pdf"
        size = _shared_stream_pdf(path, pages=50, lines=200)
        doc = await PdfLoader().load(str(path), ctx)
        assert len(doc.text) > 50 * size  # within the default limits
        assert doc.document_info.metadata["page_count"] == 50
        with pytest.raises(LoaderError, match=r"more than max_chars=100,000 .* of 50\)\.$"):
            await PdfLoader(max_chars=100_000).load(str(path), ctx)
        with pytest.raises(LoaderError, match=r"has 50 pages, over max_pages=49\.$"):
            await PdfLoader(max_pages=49).load(str(path), ctx)


class TestPdfLimits:
    def test_too_many_pages_are_refused_before_a_page_is_read(self):
        read: list[int] = []
        with pytest.raises(LoaderError, match=r"^PDF 'a.pdf' has 5 pages, over max_pages=4\.$"):
            read_pdf_pages(range(5), 5, read.append, name="a.pdf", max_pages=4)
        assert read == []

    def test_reading_stops_at_the_page_that_passes_max_chars(self):
        read: list[int] = []

        def page(i: int) -> str:
            read.append(i)
            return " \n" * 200  # blank text counts too

        with pytest.raises(LoaderError, match=r"max_chars=1,000 .*\(passed on page 3 of 100\)"):
            read_pdf_pages(range(100), 100, page, name="a.pdf", max_chars=1000)
        assert read == [0, 1, 2]

    def test_none_lifts_a_limit(self):
        texts = read_pdf_pages(range(3), 3, str, name="a.pdf", max_pages=None, max_chars=None)
        assert texts == ["0", "1", "2"]
        assert read_pdf_pages([1], 1, lambda _: None, name="a.pdf") == [""]

    def test_limits_must_be_positive_whole_numbers(self):
        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="max_pages"):
                PdfLoader(max_pages=bad)
            with pytest.raises(ValueError, match="max_chars"):
                PdfLoader(max_chars=bad)
        loader = PdfLoader(max_pages=None, max_chars=None)
        assert loader.max_pages is None and loader.max_chars is None


class TestMarkdownLoader:
    async def test_load_markdown_structure(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        file = tmp_path / "struct.md"
        content = (
            "# Main Title\n"
            "Intro paragraph.\n\n"
            "## Section 1\n"
            "Section 1 details.\n\n"
            "### Subsection 1.1\n"
            "Deep details."
        )
        file.write_text(content)
        loader = MarkdownLoader()
        result = await loader.load(str(file), ctx)

        elements = result.elements
        assert elements is not None
        assert len(elements) == 6  # 3 headers, 3 paragraphs

        # Verify first header
        assert elements[0].type == "header"
        assert elements[0].level == 1
        assert elements[0].content == "Main Title"
        assert elements[0].breadcrumbs == ["Main Title"]

        # Verify first paragraph
        assert elements[1].type == "paragraph"
        assert elements[1].content == "Intro paragraph."
        assert elements[1].breadcrumbs == ["Main Title"]

        # Verify H2
        assert elements[2].type == "header"
        assert elements[2].level == 2
        assert elements[2].content == "Section 1"
        assert elements[2].breadcrumbs == ["Main Title", "Section 1"]

        # Verify deeply nested paragraph
        assert elements[5].type == "paragraph"
        assert elements[5].content == "Deep details."
        assert elements[5].breadcrumbs == ["Main Title", "Section 1", "Subsection 1.1"]

    async def test_file_not_found(self, ctx):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        loader = MarkdownLoader()
        with pytest.raises(LoaderError, match="File not found"):
            await loader.load("/nonexistent.md", ctx)

    async def test_undecodable_file_raises_loader_error(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        f = tmp_path / "bad.md"
        f.write_bytes(b"# Title\n\xff\xfe not utf-8\n")

        loader = MarkdownLoader()
        with pytest.raises(LoaderError, match="Failed to read"):
            await loader.load(str(f), ctx)

    async def test_utf16_without_bom_raises_loader_error(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        f = tmp_path / "bad.md"
        f.write_bytes(b"A\x00B\x00")

        with pytest.raises(LoaderError, match="Failed to read") as exc:
            await MarkdownLoader(encoding="utf-16").load(str(f), ctx)
        assert isinstance(exc.value.__cause__, UnicodeError)

    async def test_raises_when_markdown_it_missing(self, ctx, tmp_path, monkeypatch):
        """When markdown-it-py is not installed, a clear install message is raised and not hidden by LoaderError."""
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        file = tmp_path / "struct.md"
        file.write_text("# Main Title\nIntro.")

        loader = MarkdownLoader()

        def fake_parse_markdown(self, text):
            raise ImportError(
                "Markdown parsing requires 'markdown-it-py'. Install with:\n  pip install graphrag-sdk[markdown]"
            )

        monkeypatch.setattr(MarkdownLoader, "_parse_markdown", fake_parse_markdown)

        with pytest.raises(ImportError, match=r"graphrag-sdk\[markdown\]"):
            await loader.load(str(file), ctx)

    async def test_markdown_complex_structures(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        file = tmp_path / "complex.md"
        content = (
            "# Data\n\n"
            "| ID | Name |\n"
            "|---|---|\n"
            "| 1 | Alice |\n\n"
            "Some list:\n"
            "- Item 1\n"
            "  - Subitem\n"
            "\n"
            "- Item 2\n\n"
            "Code:\n"
            "```python\n"
            "def foo():\n"
            "    return 42\n"
            "```\n"
        )
        file.write_text(content)
        loader = MarkdownLoader()
        result = await loader.load(str(file), ctx)

        elements = result.elements
        assert elements is not None

        # Verify table
        assert elements[1].type == "table"
        assert "| 1 | Alice |" in elements[1].content

        # Verify paragraph
        assert elements[2].type == "paragraph"
        assert elements[2].content == "Some list:"

        # Verify list
        assert elements[3].type == "list"
        assert "- Item 1" in elements[3].content
        assert "- Item 2" in elements[3].content

        # Verify code block
        assert elements[5].type == "code"
        assert "def foo():" in elements[5].content

    async def test_html_block_text_reaches_structural_chunks(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        file = tmp_path / "staff.md"
        file.write_text(
            "# Staff\n\n"
            "<div>Alice Smith is the CTO of Initech.</div>\n\n"
            "Bob Jones runs the sales team.\n"
        )
        result = await MarkdownLoader().load(str(file), ctx)

        assert [(e.type, e.content) for e in result.elements] == [
            ("header", "Staff"),
            ("html", "<div>Alice Smith is the CTO of Initech.</div>"),
            ("paragraph", "Bob Jones runs the sales team."),
        ]
        assert result.elements[1].breadcrumbs == ["Staff"]

        chunks = await StructuralChunking().chunk_document(result, ctx)
        chunk_text = "\n".join(c.text for c in chunks.chunks)
        assert "Alice Smith is the CTO of Initech." in chunk_text
        assert "Bob Jones runs the sales team." in chunk_text
