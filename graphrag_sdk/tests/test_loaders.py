"""Tests for ingestion/loaders/ — TextLoader and PdfLoader."""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import sys
import textwrap
import time
import tracemalloc
import zlib

import pytest

from graphrag_sdk.core.exceptions import LoaderError
from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import StructuralChunking
from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader
from graphrag_sdk.ingestion.loaders.pdf_loader import (
    PdfLoader,
    PdfTooLargeError,
    join_pdf_pages,
    read_pdf_isolated,
    read_pdf_pages,
    sample_pdf_isolated,
)
from graphrag_sdk.ingestion.loaders.text_loader import TextLoader


@contextlib.contextmanager
def _peak_traced():
    """A callable giving the peak bytes allocated in the block so far, or None
    when a trace was already running: its numbers hold what came before, and
    it is not this test's to stop."""
    if tracemalloc.is_tracing():
        yield lambda: None
        return
    tracemalloc.start()
    try:
        yield lambda: tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_memory_checks_leave_a_running_trace_alone():
    # Started here only when no trace runs already (python -X tracemalloc),
    # so this test does not stop one either.
    ours = not tracemalloc.is_tracing()
    if ours:
        tracemalloc.start()
    try:
        with _peak_traced() as peak:
            assert peak() is None
        assert tracemalloc.is_tracing()
    finally:
        if ours:
            tracemalloc.stop()
    if ours:
        with _peak_traced() as peak:
            assert peak() is not None
        assert not tracemalloc.is_tracing()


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

    async def test_byte_order_mark_is_not_part_of_the_text(self, ctx, tmp_path):
        file = tmp_path / "notes.txt"
        file.write_bytes("Café notes".encode("utf-8-sig"))
        result = await TextLoader().load(str(file), ctx)
        assert result.text == "Café notes"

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

    @pytest.mark.parametrize("isolated", [False, True])
    async def test_a_small_pdf_that_expands_is_stopped_at_the_limits(
        self, ctx, tmp_path, pdf_available, isolated
    ):
        path = tmp_path / "expands.pdf"
        size = _shared_stream_pdf(path, pages=50, lines=200)
        doc = await PdfLoader(isolated=isolated).load(str(path), ctx)
        assert len(doc.text) > 50 * size  # within the default limits
        assert doc.document_info.metadata["page_count"] == 50
        if isolated:  # the same document as an in-process read
            same = await PdfLoader().load(str(path), ctx)
            assert doc.text == same.text
            assert doc.document_info.metadata == same.document_info.metadata
        with pytest.raises(LoaderError, match=r"more than max_chars=100,000 .* of 50\)\.$"):
            await PdfLoader(max_chars=100_000, isolated=isolated).load(str(path), ctx)
        with pytest.raises(LoaderError, match=r"has 50 pages, over max_pages=49\.$"):
            await PdfLoader(max_pages=49, isolated=isolated).load(str(path), ctx)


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


class TestIsolatedPdf:
    """``read_pdf_isolated`` reads a PDF in a child process that is stopped
    when it runs too long or uses too much memory: a page's text is read
    whole, so a small PDF can make a parser take any amount of both."""

    _PAGES = """
        class _Page:
            def __init__(self, i):
                self.i = i

            def get_text(self, sort=False):
                print("noise from the library")
                return TEXT(self.i)

        class _Doc:
            def __len__(self):
                return COUNT

            def __getitem__(self, i):
                return _Page(i)

        def open(*args, **kwargs):
            print("noise from open")
            return _Doc()
    """

    def fake_pages(self, fake_pdf_library, count, text):
        fake_pdf_library(fitz=f"COUNT = {count}\nTEXT = {text}\n" + textwrap.dedent(self._PAGES))

    def test_a_reader_that_runs_too_long_is_stopped(self, tmp_path, fake_pdf_library):
        pid_file = tmp_path / "pid"
        fake_pdf_library(
            fitz=f"""
            import builtins, os, time

            def open(*args, **kwargs):
                with builtins.open({str(pid_file)!r}, "w") as fh:
                    fh.write(str(os.getpid()))
                time.sleep(120)
            """
        )
        start = time.monotonic()
        with pytest.raises(
            LoaderError,
            match=r"^PDF 'slow.pdf' took more than 2 s to read; its reader was stopped\.$",
        ):
            read_pdf_isolated(b"%PDF-1.4", name="slow.pdf", seconds=2)
        assert time.monotonic() - start < 30
        if os.name == "posix":  # the reader is gone, not left running
            with pytest.raises(ProcessLookupError):
                os.kill(int(pid_file.read_text()), 0)

    @pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is enforced on Linux only")
    def test_a_reader_over_the_memory_limit_is_stopped(self, fake_pdf_library):
        fake_pdf_library(
            fitz="""
            def open(*args, **kwargs):
                return bytearray(1 << 30)
            """
        )
        with pytest.raises(LoaderError, match=r"^PDF 'big.pdf' needs more than 256 MiB of memory"):
            read_pdf_isolated(b"%PDF-1.4", name="big.pdf", memory_bytes=256 * 2**20)
        # MuPDF reports a failed allocation as a RuntimeError, not a MemoryError.
        fake_pdf_library(
            fitz="""
            def open(*args, **kwargs):
                raise RuntimeError("code=2: calloc (4104 x 1 bytes) failed")
            """
        )
        with pytest.raises(LoaderError, match=r"^PDF 'big.pdf' needs more than 256 MiB of memory"):
            read_pdf_isolated(b"%PDF-1.4", name="big.pdf", memory_bytes=256 * 2**20)

    @pytest.mark.skipif(os.name != "posix", reason="signals are POSIX")
    def test_a_reader_that_dies_is_reported(self, fake_pdf_library):
        fake_pdf_library(
            fitz="""
            import os, signal

            def open(*args, **kwargs):
                os.kill(os.getpid(), signal.SIGTERM)
            """
        )
        with pytest.raises(
            LoaderError,
            match=r"^PDF 'dies.pdf' could not be read: its reader stopped on SIGTERM\.$",
        ):
            read_pdf_isolated(b"%PDF-1.4", name="dies.pdf")

    @pytest.mark.skipif(os.name != "posix", reason="signals are POSIX")
    def test_why_a_reader_stopped(self):
        from graphrag_sdk.ingestion.loaders.pdf_loader import _stopped

        assert _stopped(-signal.SIGXCPU, 5) == (
            "its reader used more than 5 s of CPU time and was stopped"
        )
        assert "out of memory" in _stopped(-signal.SIGKILL, 5)
        assert _stopped(3, 5) == "its reader exited with code 3"

    def test_pages_come_back_whatever_the_library_prints(self, fake_pdf_library):
        self.fake_pages(fake_pdf_library, 3, "lambda i: f'page {i} \\u00e9\\udcff'")
        texts, count, backend = read_pdf_isolated(b"%PDF", name="a.pdf")
        assert (count, backend) == (3, "pymupdf")
        assert texts == [f"page {i} \u00e9\udcff" for i in range(3)]  # any text survives

    def test_a_sample_reads_middle_pages_until_it_is_full(self, fake_pdf_library):
        self.fake_pages(fake_pdf_library, 100, "lambda i: f'{i:03d}' + 'x' * 397")
        texts, lengths, count = sample_pdf_isolated(b"%PDF", name="r.pdf", max_chars=500, pages=3)
        assert [t[:3] for t in texts] == ["050", "051"] and count == 100
        assert lengths == [400, 400]

    def test_a_sampled_page_that_expands_is_cut_in_the_reader(self, fake_pdf_library):
        # Page 50 expands to 5,000,000 characters: only its middle comes back,
        # with its length, and the sample stops there.
        self.fake_pages(
            fake_pdf_library, 100, "lambda i: 'a' * 2_499_000 + 'm' * 2_000 + 'z' * 2_499_000"
        )
        texts, lengths, count = sample_pdf_isolated(b"%PDF", name="r.pdf", max_chars=500, pages=3)
        assert texts == ["m" * 500] and lengths == [5_000_000] and count == 100

    def test_the_limits_are_those_of_an_in_process_read(self, fake_pdf_library):
        self.fake_pages(fake_pdf_library, 5, "lambda i: 'x' * 10")
        with pytest.raises(LoaderError, match=r"^PDF 'a.pdf' has 5 pages, over max_pages=4\.$"):
            read_pdf_isolated(b"%PDF", name="a.pdf", max_pages=4)
        with pytest.raises(
            LoaderError,
            match=r"^PDF 'a.pdf' has more than max_chars=25 characters of text "
            r"\(passed on page 3 of 5\)\.$",
        ):
            read_pdf_isolated(b"%PDF", name="a.pdf", max_chars=25)
        assert len(read_pdf_isolated(b"%PDF", name="a.pdf", max_pages=None, max_chars=None)[0]) == 5

    def test_a_parser_error_is_a_loader_error(self, fake_pdf_library):
        fake_pdf_library(
            fitz="""
            def open(*args, **kwargs):
                raise RuntimeError("cannot open broken document")
            """
        )
        with pytest.raises(
            LoaderError, match=r"^Failed to read PDF 'bad.pdf': cannot open broken document$"
        ):
            read_pdf_isolated(b"not a pdf", name="bad.pdf")

    def test_no_pdf_library_is_an_import_error(self, fake_pdf_library):
        fake_pdf_library(fitz="raise ImportError('no fitz')", pypdf="raise ImportError('no pypdf')")
        with pytest.raises(ImportError, match="A PDF library is required"):
            read_pdf_isolated(b"%PDF", name="a.pdf")

    def test_a_sampled_page_is_cut_between_words(self, fake_pdf_library):
        # The middle 1,000 characters of 150 "alphabet"s began "habet" and
        # ended "alph", and the sample kept them: it fit, so was not cut again.
        self.fake_pages(fake_pdf_library, 1, "lambda i: 'alphabet ' * 150")
        texts, lengths, _ = sample_pdf_isolated(b"%PDF", name="r.pdf", max_chars=1_000, pages=3)
        words = texts[0].split(" ")
        assert set(words) == {"alphabet"} and len(texts[0]) <= 1_000
        assert len(words) == 110 and lengths == [1_350]

    def test_a_sampled_page_of_mostly_spaces_still_gives_text(self, fake_pdf_library):
        # Its middle 500 characters are all layout spaces: cut before the
        # whitespace was collapsed, the sample was empty.
        self.fake_pages(
            fake_pdf_library, 1, "lambda i: 'a ' * 100 + ' ' * 5_000 + 'b ' * 100 + '\\n' * 1_000"
        )
        texts, lengths, _ = sample_pdf_isolated(b"%PDF", name="r.pdf", max_chars=500, pages=3)
        assert texts == [" ".join(["a"] * 100 + ["b"] * 100)] and lengths == [6_400]

    @pytest.mark.skipif(sys.platform == "win32", reason="needs a directory symlink")
    def test_a_path_through_a_link_reads_the_file_it_names(self, tmp_path, monkeypatch):
        # ws/link/../report.pdf is other/report.pdf: abspath made it
        # ws/report.pdf, and the reader opened that one.
        pytest.importorskip("pypdf")
        from pathlib import Path

        (tmp_path / "other" / "sub").mkdir(parents=True)
        (tmp_path / "ws").mkdir()
        (tmp_path / "ws" / "link").symlink_to(tmp_path / "other" / "sub")
        _shared_stream_pdf(tmp_path / "ws" / "report.pdf", pages=2, lines=1)
        _shared_stream_pdf(tmp_path / "other" / "report.pdf", pages=3, lines=1)
        monkeypatch.chdir(tmp_path)
        for path in (Path("ws/link/../report.pdf"), tmp_path / "ws/link/../report.pdf"):
            assert read_pdf_isolated(path, name="report.pdf")[1] == 3

        def gone():
            raise FileNotFoundError("the working directory was removed")

        # An absolute path does not need it.
        monkeypatch.setattr(os, "getcwd", gone)
        assert read_pdf_isolated(tmp_path / "ws/link/../report.pdf", name="report.pdf")[1] == 3

    @pytest.mark.parametrize("bad", [0, -1, True, 2.5])
    def test_a_memory_limit_is_positive_or_none(self, monkeypatch, bad):
        # 0 set no limit: the reader then read the PDF without one.
        from graphrag_sdk.ingestion.loaders import pdf_loader

        with pytest.raises(ValueError, match="positive whole number or None"):
            read_pdf_isolated(b"%PDF", name="a.pdf", memory_bytes=bad)
        monkeypatch.setattr(pdf_loader, "PDF_PARSE_MEMORY_BYTES", bad)
        with pytest.raises(ValueError, match="positive whole number or None"):
            sample_pdf_isolated(b"%PDF", name="a.pdf", max_chars=10, pages=1)

    def test_a_reader_that_cannot_limit_memory_does_not_take_the_pdf(self, monkeypatch):
        from graphrag_sdk.ingestion.loaders import _pdf_worker

        class Unread:
            def read(self, *args):
                raise AssertionError("the PDF was read without its memory limit")

        refusal = {"error": "no_memory_limit"}
        monkeypatch.setattr(_pdf_worker, "_apply_limits", lambda opts: (None, refusal))
        assert _pdf_worker._result({"mode": "all"}, Unread()) == refusal

    def test_running_out_of_memory_taking_the_pdf_is_reported(self, monkeypatch):
        from graphrag_sdk.ingestion.loaders import _pdf_worker

        class TooBig:
            def read(self, *args):
                raise MemoryError

        monkeypatch.setattr(_pdf_worker, "_apply_limits", lambda opts: (1000, None))
        assert _pdf_worker._result({"mode": "all"}, TooBig()) == {"error": "memory", "limit": 1000}

    async def test_the_loader_hands_the_reader_a_path(self, ctx, tmp_path, monkeypatch):
        """``PdfLoader(isolated=True)`` never reads the file in this process."""
        pytest.importorskip("pypdf")
        from pathlib import Path

        path = tmp_path / "expands.pdf"
        _shared_stream_pdf(path, pages=3, lines=20)
        expected = read_pdf_isolated(path.read_bytes(), name="expands.pdf")

        def read_here(self):
            raise AssertionError(f"{self} was read in this process")

        monkeypatch.setattr(Path, "read_bytes", read_here)
        assert read_pdf_isolated(path, name="expands.pdf") == expected
        doc = await PdfLoader(isolated=True).load(str(path), ctx)
        assert doc.text == join_pdf_pages(expected[0], expected[2])
        with pytest.raises(LoaderError, match=r"^Failed to read PDF 'gone.pdf': "):
            read_pdf_isolated(tmp_path / "gone.pdf", name="gone.pdf")

    #: A PDF library whose one page is the bytes it was given.
    _ECHO_FITZ = """
        class _Page:
            def __init__(self, text):
                self.text = text

            def get_text(self, sort=False):
                return self.text

        class _Doc:
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return 1

            def __getitem__(self, i):
                return _Page(self.data.decode())

        def open(*args, stream=None, **kwargs):
            return _Doc(stream)
        """

    @pytest.mark.skipif(os.name != "posix", reason="an open file is passed on only on POSIX")
    def test_a_sample_reader_reads_the_open_file_itself(self, tmp_path, fake_pdf_library):
        """This process passes the open file on and reads none of it."""
        fake_pdf_library(fitz=self._ECHO_FITZ)
        path = tmp_path / "a.pdf"
        path.write_bytes(b"%PDF-1.4 hello")
        with path.open("rb") as fh:

            class NotHere:
                def fileno(self):
                    return fh.fileno()

                def read(self, *args):
                    raise AssertionError("the PDF was read in this process")

            sample = sample_pdf_isolated(NotHere(), name="a.pdf", max_chars=100, pages=1)
            assert sample[0] == ["%PDF-1.4 hello"]
            fh.seek(5)  # read from its start, wherever the file stands
            assert sample_pdf_isolated(fh, name="a.pdf", max_chars=100, pages=1)[0] == [
                "%PDF-1.4 hello"
            ]

    def test_a_sample_over_max_bytes_is_refused_before_it_is_parsed(
        self, tmp_path, fake_pdf_library
    ):
        fake_pdf_library(fitz="def open(*args, **kwargs):\n    raise AssertionError('parsed')\n")
        path = tmp_path / "grew.pdf"
        path.write_bytes(b"%PDF-1.4" + b"x" * 92)
        with path.open("rb") as fh:
            with pytest.raises(PdfTooLargeError, match="holds 100 bytes, over 10") as exc:
                sample_pdf_isolated(fh, name="grew.pdf", max_chars=100, pages=1, max_bytes=10)
        assert (exc.value.size, exc.value.max_bytes) == (100, 10)
        with pytest.raises(PdfTooLargeError):
            sample_pdf_isolated(
                path.read_bytes(), name="grew.pdf", max_chars=1, pages=1, max_bytes=10
            )

    @pytest.mark.parametrize("limit", [2, None])
    def test_at_most_pdf_max_readers_run_at_once(self, monkeypatch, limit):
        """Every caller in the process shares the places: more wait their turn."""
        import json
        import threading

        from graphrag_sdk.ingestion.loaders import pdf_loader

        callers = 6
        running = peak = 0
        lock = threading.Lock()
        # Each reader waits for others to run with it: as many as the limit allows.
        together = threading.Barrier(limit or callers, timeout=10)

        class Reader:
            returncode = 0

            def __init__(self, *args, **kwargs):
                pass

            def communicate(self, data=None, timeout=None):
                nonlocal running, peak
                with lock:
                    running += 1
                    peak = max(peak, running)
                try:
                    together.wait()
                    time.sleep(0.01)
                finally:
                    with lock:
                        running -= 1
                result = {"texts": [], "lengths": [], "count": 0, "backend": "pypdf"}
                return json.dumps(result).encode(), b""

            def poll(self):
                return 0

        monkeypatch.setattr(pdf_loader.subprocess, "Popen", Reader)
        monkeypatch.setattr(pdf_loader, "PDF_MAX_READERS", limit)
        results = []

        def call():
            try:
                results.append(sample_pdf_isolated(b"%PDF", name="a.pdf", max_chars=10, pages=1))
            except Exception as exc:  # reported below
                results.append(exc)

        threads = [threading.Thread(target=call) for _ in range(callers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        assert results == [([], [], 0)] * callers
        assert peak == (limit or callers)
        assert pdf_loader._readers_running == 0

    @pytest.mark.parametrize("bad", [0, -1, True, 2.5])
    def test_the_reader_limit_is_positive_or_none(self, monkeypatch, bad):
        from graphrag_sdk.ingestion.loaders import pdf_loader

        monkeypatch.setattr(pdf_loader, "PDF_MAX_READERS", bad)
        with pytest.raises(ValueError, match="PDF_MAX_READERS"):
            read_pdf_isolated(b"%PDF", name="a.pdf")

    def test_a_frozen_app_does_not_start_itself_as_the_reader(self, monkeypatch):
        from graphrag_sdk.ingestion.loaders import pdf_loader

        def started(*args, **kwargs):
            raise AssertionError("the app was started as the reader")

        monkeypatch.setattr(sys, "frozen", True, raising=False)
        monkeypatch.setattr(pdf_loader.subprocess, "Popen", started)
        with pytest.raises(LoaderError, match="frozen app has no Python interpreter"):
            read_pdf_isolated(b"%PDF", name="a.pdf")

    @pytest.mark.parametrize(
        ("inherited", "value", "extra", "expected"),
        [
            (("inf", "inf"), 1000, 0, (1000, 1000)),
            ((500, "inf"), 1000, 0, (500, 500)),  # a stricter soft limit stays
            (("inf", 700), 1000, 0, (700, 700)),
            ((2000, "inf"), 1000, 0, (1000, 1000)),
            ((30, "inf"), 60, 5, (30, 35)),
            (("inf", 62), 60, 5, (60, 62)),
        ],
    )
    def test_the_reader_keeps_a_stricter_inherited_limit(
        self, monkeypatch, inherited, value, extra, expected
    ):
        import sys
        from types import SimpleNamespace

        from graphrag_sdk.ingestion.loaders import _pdf_worker

        inf = -1
        limits = [inf if v == "inf" else v for v in inherited]
        set_to = []
        fake = SimpleNamespace(
            RLIM_INFINITY=inf,
            RLIMIT_X=9,
            getrlimit=lambda kind: tuple(limits),
            setrlimit=lambda kind, new: set_to.append(new),
        )
        monkeypatch.setitem(sys.modules, "resource", fake)
        assert _pdf_worker._set_limit("RLIMIT_X", value, extra=extra) == expected[0]
        assert set_to == [expected]

    @pytest.mark.parametrize(
        ("platform", "memory", "fails", "expected"),
        [
            ("linux", 1000, True, (None, {"error": "no_memory_limit"})),
            ("linux", 1000, False, (1000, None)),
            ("linux", 0, False, (None, {"error": "no_memory_limit"})),  # sets none
            ("linux", None, True, (None, None)),  # no limit asked for
            ("darwin", 1000, True, (None, None)),  # not enforced there
        ],
    )
    def test_a_reader_that_cannot_limit_its_memory_reads_nothing(
        self, monkeypatch, platform, memory, fails, expected
    ):
        import sys
        from types import SimpleNamespace

        from graphrag_sdk.ingestion.loaders import _pdf_worker

        def setrlimit(kind, limits):
            if fails:
                raise OSError(1, "Operation not permitted")

        fake = SimpleNamespace(
            RLIM_INFINITY=-1,
            RLIMIT_AS=9,
            RLIMIT_CPU=0,
            getrlimit=lambda kind: (-1, -1),
            setrlimit=setrlimit,
        )
        monkeypatch.setitem(sys.modules, "resource", fake)
        monkeypatch.setattr(sys, "platform", platform)
        assert _pdf_worker._apply_limits({"memory_bytes": memory, "seconds": 60}) == expected

    def test_a_reader_s_memory_errors_are_explained(self, tmp_path, monkeypatch):
        import json

        from graphrag_sdk.ingestion.loaders import pdf_loader

        worker = tmp_path / "worker.py"

        def answer(result):
            worker.write_text(
                f"import sys\nsys.stdin.buffer.read()\nsys.stdout.write({json.dumps(result)!r})\n"
            )

        monkeypatch.setattr(pdf_loader, "_WORKER", worker)
        answer({"error": "no_memory_limit"})
        with pytest.raises(LoaderError, match=r"not read: its reader could not limit its memory to 256 MiB"):
            read_pdf_isolated(b"%PDF", name="a.pdf", memory_bytes=256 * 2**20)
        # PDF_PARSE_MEMORY_BYTES = None reads without the limit: a MemoryError
        # then has no limit to name.
        monkeypatch.setattr(pdf_loader, "PDF_PARSE_MEMORY_BYTES", None)
        answer({"error": "memory", "limit": None})
        with pytest.raises(LoaderError, match=r"^PDF 'a.pdf' ran out of memory to read"):
            read_pdf_isolated(b"%PDF", name="a.pdf")

    @pytest.mark.skipif(sys.platform != "linux", reason="the memory limit is Linux only")
    def test_a_pdf_is_not_read_when_its_reader_cannot_limit_memory(self, fake_pdf_library):
        if "resource" in sys.builtin_module_names:
            pytest.skip("resource is built in, so a fake cannot replace it")
        self.fake_pages(fake_pdf_library, 3, "lambda i: 'x'")
        fake_pdf_library(
            resource="""
            RLIM_INFINITY = -1
            RLIMIT_AS, RLIMIT_CPU = 9, 0

            def getrlimit(kind):
                return (-1, -1)

            def setrlimit(kind, limits):
                raise OSError(1, "Operation not permitted")
            """
        )
        with pytest.raises(LoaderError, match="not read: its reader could not limit its memory"):
            read_pdf_isolated(b"%PDF", name="a.pdf")

    def test_a_real_pdf_reads_the_same_as_in_process(self, tmp_path):
        pytest.importorskip("pypdf")
        path = tmp_path / "expands.pdf"
        _shared_stream_pdf(path, pages=3, lines=20)
        texts, count, backend = read_pdf_isolated(path.read_bytes(), name="expands.pdf")
        assert count == 3 and backend in ("pymupdf", "pypdf")
        assert "quick brown fox" in texts[0]
        with pytest.raises(LoaderError, match=r"^Failed to read PDF 'bad.pdf': "):
            read_pdf_isolated(b"not a pdf", name="bad.pdf")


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

    async def test_byte_order_mark_does_not_hide_the_first_heading(self, ctx, tmp_path):
        """A file saved as "UTF-8 with BOM" gives the same document as plain UTF-8."""
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        text = "# Handbook\n\nIntro.\n\n## Leave\n\nTwenty days.\n"
        plain, marked = tmp_path / "plain.md", tmp_path / "marked.md"
        plain.write_bytes(text.encode("utf-8"))
        marked.write_bytes(text.encode("utf-8-sig"))

        expected = await MarkdownLoader().load(str(plain), ctx)
        result = await MarkdownLoader().load(str(marked), ctx)

        assert result.text == text
        assert result.elements == expected.elements
        assert result.elements[-1].breadcrumbs == ["Handbook", "Leave"]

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


class TestMarkdownReferenceDefinitions:
    """The parser makes no token for ``[docs]: https://...``, so its URL was lost."""

    @staticmethod
    def _elements(text):
        return [(e.type, e.content, e.breadcrumbs) for e in MarkdownLoader()._parse_markdown(text)]

    def test_a_definition_keeps_its_place_and_section(self):
        text = (
            "# One\n\nRead the [guide][docs].\n\n[docs]: https://example.com/guide\n\n"
            "# Two\n\nMore.\n\n[end]: https://example.com/end\n"
        )
        assert self._elements(text) == [
            ("header", "One", ["One"]),
            ("paragraph", "Read the [guide][docs].", ["One"]),
            ("paragraph", "[docs]: https://example.com/guide", ["One"]),
            ("header", "Two", ["Two"]),
            ("paragraph", "More.", ["Two"]),
            ("paragraph", "[end]: https://example.com/end", ["Two"]),
        ]

    def test_adjacent_and_repeated_definitions_are_kept(self):
        text = "[a]: /a\n[b]: /b 'a\ntitle'\nText.\n\n[a]: /other\n"
        assert self._elements(text) == [
            ("paragraph", "[a]: /a\n[b]: /b 'a\ntitle'", []),
            ("paragraph", "Text.", []),
            ("paragraph", "[a]: /other", []),
        ]

    def test_a_definition_inside_a_block_is_not_repeated(self):
        text = "> [q]: /q\n> quote\n\n- item\n\n  [l]: /l\n\n```\n[c]: /c\n```\n"
        assert self._elements(text) == [
            ("blockquote", "> [q]: /q\n> quote", []),
            ("list", "- item\n\n  [l]: /l", []),
            ("code", "```\n[c]: /c\n```", []),
        ]

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("[a]: /a\n> [b]: /b\n", [("paragraph", "[a]: /a"), ("blockquote", "> [b]: /b")]),
            ("[a]: /a\n- [b]: /b\n", [("paragraph", "[a]: /a"), ("list", "- [b]: /b")]),
            ("> [q]: /q\n[r]: /r\n", [("blockquote", "> [q]: /q"), ("paragraph", "[r]: /r")]),
            (
                "> [q]: /q\n[r]: /r\n[s]: /s\n",
                [("blockquote", "> [q]: /q"), ("paragraph", "[r]: /r\n[s]: /s")],
            ),
        ],
    )
    def test_a_definition_next_to_a_block_is_kept_once(self, text, expected):
        assert [(kind, content) for kind, content, _ in self._elements(text)] == expected

    def test_definitions_count_toward_the_token_budget(self):
        # No parser tokens, but one element each: 50 of them pass a budget of 49.
        text = "".join(f"[r{n}]: /{n}\n\n" for n in range(50))
        assert len(MarkdownLoader(max_tokens=50)._parse_markdown(text)) == 50
        assert MarkdownLoader(max_tokens=49)._parse_markdown(text) == []

    async def test_the_url_reaches_the_structural_chunks(self, ctx, tmp_path):
        path = tmp_path / "links.md"
        path.write_text("Read the [guide][docs].\n\n[docs]: https://example.com/guide\n")
        document = await MarkdownLoader().load(str(path), ctx)
        chunks = await StructuralChunking().chunk_document(document, ctx)
        assert "https://example.com/guide" in "\n".join(c.text for c in chunks.chunks)


class TestMarkdownFrontMatter:
    """``title: ...`` above the closing ``---`` is a heading to the Markdown
    parser, so the front matter was put before every element below it."""

    @staticmethod
    def _elements(text):
        return [(e.type, e.content, e.breadcrumbs) for e in MarkdownLoader()._parse_markdown(text)]

    def test_front_matter_is_an_element_of_its_own(self):
        front_matter = "---\ntitle: Refund policy\nauthor: Dana\n---"
        text = (
            f"{front_matter}\n\nRefunds take five days.\n\n"
            "### Cash\n\nPaid at the desk.\n\n[desk]: https://example.com/desk\n"
        )
        assert self._elements(text) == [
            ("front_matter", front_matter, []),
            ("paragraph", "Refunds take five days.", []),
            ("header", "Cash", ["Cash"]),
            ("paragraph", "Paid at the desk.", ["Cash"]),
            ("paragraph", "[desk]: https://example.com/desk", ["Cash"]),
        ]

    @pytest.mark.parametrize(
        "front_matter",
        [
            "---\ntitle: A\n...",
            "--- \ntitle: A\n---\t",
            "---\n# a comment\ntitle: A\n\ndate: 2026-01-02\n---",
            "---\ntags:\n- one\n- two\nauthors:\n  - name: Dana\n---",
            "---\ntags: [\n  one,\n]\nog:title: A\n---",
            "---\ntags: # all of them\n\n- one\n# not this\n- two\n---",
            "---\ntext: |\n  one\n  ---\n  # two\n---",
        ],
    )
    def test_the_whole_block_is_kept_as_written(self, front_matter):
        assert self._elements(f"{front_matter}\n# Title\n") == [
            ("front_matter", front_matter, []),
            ("header", "Title", ["Title"]),
        ]

    def test_windows_line_endings(self):
        assert self._elements("---\r\ntitle: A\r\n---\r\n# Title\r\n") == [
            ("front_matter", "---\ntitle: A\n---", []),
            ("header", "Title", ["Title"]),
        ]

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            # Text and lists between two horizontal rules
            ("---\n\nIntro.\n\n---\n", [("paragraph", "Intro.", [])]),
            ("---\n- one\n\n---\n", [("list", "- one", [])]),
            (
                "---\nStatus: draft\n\nAsk Dana first.\n\n---\n",
                [("paragraph", "Status: draft", []), ("paragraph", "Ask Dana first.", [])],
            ),
            # A list cannot follow a key that already has a value
            (
                "---\nNeeds: Install these first.\n\n# Setup\n- Python\n\n---\n### Run\n",
                [
                    ("paragraph", "Needs: Install these first.", []),
                    ("header", "Setup", ["Setup"]),
                    ("list", "- Python", ["Setup"]),
                    ("header", "Run", ["Setup", "Run"]),
                ],
            ),
            # A heading underlined with ---
            ("---\nSetup\n---\n", [("header", "Setup", ["Setup"])]),
            # Nothing inside, never closed, and not at the top of the file
            ("---\n---\nText.\n", [("paragraph", "Text.", [])]),
            ("---\ntitle: A\n", [("paragraph", "title: A", [])]),
            ("\n---\ntitle: A\n---\n", [("header", "title: A", ["title: A"])]),
        ],
    )
    def test_other_text_is_read_as_before(self, text, expected):
        assert self._elements(text) == expected

    async def test_structural_chunks_hold_it_once(self, ctx, tmp_path):
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        file = tmp_path / "refunds.md"
        text = "---\ntitle: Refund policy\n---\n\n" + "\n\n".join(
            f"Rule {i} of the shop." for i in range(40)
        )
        file.write_text(text)
        result = await MarkdownLoader().load(str(file), ctx)
        assert result.text == text

        chunks = (await StructuralChunking(max_tokens=60).chunk_document(result, ctx)).chunks
        assert len(chunks) > 1
        assert [c.text.count("title: Refund policy") for c in chunks] == [1] + [0] * (
            len(chunks) - 1
        )


class TestMarkdownLimits:
    """A Markdown file is parsed for its structure only within line and
    parser-token budgets; past them it is read as plain text (no elements)."""

    @staticmethod
    def parse(text, **limits):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        return MarkdownLoader(**limits)._parse_markdown(text)

    def test_many_headings_are_read_as_plain_text(self, caplog):
        # 300,000 tokens' worth of headings: 600+ MiB of parser state before.
        with caplog.at_level(logging.WARNING):
            assert self.parse("# x\n" * 100_000) == []
        assert "parser tokens" in caplog.text
        assert len(self.parse("# x\n" * 100)) == 100

    def test_a_wide_table_is_refused_before_it_is_parsed(self):
        # 400 columns x 200 rows: 160 KiB that makes 240,000 tokens.
        table = "|" + "a|" * 400 + "\n|" + "-|" * 400 + "\n" + ("|" + "x|" * 400 + "\n") * 200
        assert self.parse(table) == []
        # A header of 70,000 columns alone makes 210,000: refused before the
        # parser builds it (that takes 65 MiB).
        header = "|" + "a|" * 70_000 + "\n|" + "-|" * 70_000 + "\n"
        with _peak_traced() as peak:
            assert self.parse(header) == []
            used = peak()
        assert used is None or used < 16 * 2**20
        small = "| a | b |\n|---|:-:|\n| 1 | 2 |\n"
        assert [e.type for e in self.parse(small)] == ["table"]

    def test_the_token_budget_counts_blocks_and_tables(self):
        from markdown_it import MarkdownIt

        text = "# t\n\n" + "para\n\n" * 20 + "| a | b |\n|---|---|\n" + "| 1 | 2 |\n" * 10
        made = len(MarkdownIt("commonmark").enable("table").disable("inline").parse(text))
        assert made == 63 + 94  # 21 blocks of 3 tokens, then the table
        assert len(self.parse(text, max_tokens=None)) == 22
        assert len(self.parse(text, max_tokens=made + 2)) == 22
        assert self.parse(text, max_tokens=made - 1) == []
        assert self.parse(text, max_tokens=60) == []  # stopped before the table
        # The table is counted before it is parsed: 63 tokens so far is under
        # 100, but the table would take them past it.
        assert self.parse(text, max_tokens=100) == []

    def test_too_many_lines_are_read_as_plain_text(self, caplog):
        text = "# t\n" + "line\n" * 9
        assert len(self.parse(text, max_lines=10)) == 2
        assert len(self.parse(text.rstrip("\n"), max_lines=10)) == 2
        with caplog.at_level(logging.WARNING):
            assert self.parse(text + "one more\n", max_lines=10) == []
        assert "more than 10 lines" in caplog.text

    def test_carriage_returns_end_lines_as_the_parser_reads_them(self):
        # A bare CR ends a line for the parser: a million of them were counted
        # as one line, and parsed past the line limit.
        assert self.parse("# A\n# B\n" + "\r" * 1_000_001) == []
        text = "# t\r" + "line\r" * 9
        assert len(self.parse(text, max_lines=10)) == 2
        assert self.parse(text + "one more\r", max_lines=10) == []
        got = [(e.type, e.content) for e in self.parse("# T\r\n\r\nbody\rmore\r\n")]
        assert got == [("header", "T"), ("paragraph", "body\nmore")]

    def test_a_list_of_empty_items_stops_at_the_budget(self):
        # An empty item starts no block, so the budget was checked only after
        # the parse: 500,000 of them made 1,000,002 tokens (360 MiB) first.
        with _peak_traced() as peak:
            assert self.parse("-\n" * 50_000, max_tokens=1_000) == []
            used = peak()
        assert used is None or used < 16 * 2**20  # 36 MiB before
        assert len(self.parse("-\n" * 100)) == 1  # a list within the budget

    def test_a_long_heading_is_cut_in_the_breadcrumbs(self):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MAX_BREADCRUMB_CHARS

        title = "T" * 5_000
        head, para = self.parse(f"# {title}\n\nbody\n")
        assert head.content == title  # the heading keeps all of it
        (crumb,) = para.breadcrumbs
        assert len(crumb) == MAX_BREADCRUMB_CHARS and crumb.endswith("\u2026")
        assert self.parse("# Short\n\nbody\n")[1].breadcrumbs == ["Short"]

    async def test_long_headings_do_not_multiply_the_chunk_text(self, ctx):
        """Every element's text starts with its breadcrumbs, so six long
        headings over many short paragraphs made chunk text of the headings'
        size times the paragraph count (150 MiB from a 100 KiB file)."""
        from graphrag_sdk.ingestion.chunking_strategies import StructuralChunking
        from graphrag_sdk.tools.files import document_from_bytes

        text = "".join(f"{'#' * (i + 1)} {'T' * 16_384}\n\n" for i in range(6)) + "x\n\n" * 200
        doc = document_from_bytes("a.md", text.encode())
        chunks = await StructuralChunking().chunk_document(doc, ctx)
        # About 0.33 MiB: each paragraph's text starts with ~1.2 KB of cut
        # breadcrumbs. It was 19 MiB, and grows with the headings' length.
        assert sum(len(c.text) for c in chunks.chunks) < 2**19

    def test_a_table_ends_where_the_parser_ends_it(self):
        from markdown_it import MarkdownIt

        def made(text):
            return len(MarkdownIt("commonmark").enable("table").disable("inline").parse(text))

        # A heading ends the table: it is not counted as a row of it.
        text = "| a | b |\n|---|---|\n| 1 | 2 |\n# h\n"
        assert made(text) == 25
        assert [e.type for e in self.parse(text, max_tokens=25)] == ["table", "header"]
        assert self.parse(text, max_tokens=24) == []
        # A table of only a header has no tbody tokens.
        header_only = "| a | b |\n|---|---|\n"
        assert made(header_only) == 12
        assert [e.type for e in self.parse(header_only, max_tokens=12)] == ["table"]
        assert self.parse(header_only, max_tokens=11) == []
        # Far under the default budget, so its structure stays.
        many = "| a | b |\n|---|---|\n| 1 | 2 |\n" + "# h\n" * 30_000
        assert len(self.parse(many)) == 30_001

    def test_wide_body_rows_and_a_cut_table_stay_within_the_budget(self):
        from markdown_it import MarkdownIt

        def made(text):
            return len(MarkdownIt("commonmark").enable("table").disable("inline").parse(text))

        # A body row makes one cell per header column, however many it has.
        wide = "| a |\n| - |\n" + ("|" + "x|" * 100_000 + "\n") * 5
        assert made(wide) == 36
        assert [e.type for e in self.parse(wide, max_tokens=36)] == ["table"]
        assert self.parse(wide, max_tokens=35) == []
        # A table cut short by the budget stops the parse: its other rows are
        # not read as a paragraph, the whole file is read as plain text.
        rows = "| a | b |\n| - | - |\n" + "| 1 | 2 |\n" * 100 + "\nafter\n"
        assert made(rows) == 817
        assert [e.type for e in self.parse(rows, max_tokens=817)] == ["table", "paragraph"]
        for budget in range(700, 817):
            assert self.parse(rows, max_tokens=budget) == [], budget

    @pytest.mark.parametrize(
        "rows",
        [
            "| a | b |\n|---|---|\n",
            "a | b\n--- | :-:\n",
            "|a|b|c\n| :-- |---:|  ---  |\n",
            "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 |\n",
        ],
    )
    def test_a_tables_tokens_are_counted_as_the_parser_makes_them(self, rows):
        from markdown_it import MarkdownIt

        made = len(MarkdownIt("commonmark").enable("table").disable("inline").parse(rows))
        assert [e.type for e in self.parse(rows, max_tokens=made)] == ["table"]
        assert self.parse(rows, max_tokens=made - 1) == []

    def test_rejected_table_candidates_are_read_once(self):
        # Each "| x | y" + "---" pair looks like a table to a scan but is a
        # heading to the parser: rescanning the rest of the file at each one
        # took minutes here, and wrongly passed the budget.
        start = time.perf_counter()
        elements = self.parse("| x | y\n---\n# h\n" * 12_000)
        assert len(elements) == 24_000
        assert time.perf_counter() - start < 5

    def test_a_budget_leaves_nested_tables_as_they_were(self):
        text = (
            "# T\n\n- item\n\n  | a | b |\n  |---|---|\n  | 1 | 2 |\n\n"
            "> | c |\n> |---|\n> | 3 |\n> | 4 |\n\npara | x\n\n| d |\n|:-:|\n"
        )

        def parsed(**limits):
            return [(e.type, e.content) for e in self.parse(text, **limits)]

        assert parsed() == parsed(max_tokens=None) == parsed(max_tokens=200)
        assert ("table", "| d |\n|:-:|") in parsed()

    def test_normal_markdown_is_unchanged(self):
        text = (
            "# Title\n\nIntro with *emphasis* and a [link](http://x).\n\n"
            "## Part\n\n- one\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
            "> quote\n\n```py\ncode\n```\n"
        )
        got = [(e.type, e.content, e.breadcrumbs) for e in self.parse(text)]
        assert got == [
            ("header", "Title", ["Title"]),
            ("paragraph", "Intro with *emphasis* and a [link](http://x).", ["Title"]),
            ("header", "Part", ["Title", "Part"]),
            ("list", "- one\n- two", ["Title", "Part"]),
            ("table", "| a | b |\n|---|---|\n| 1 | 2 |", ["Title", "Part"]),
            ("blockquote", "> quote", ["Title", "Part"]),
            ("code", "```py\ncode\n```", ["Title", "Part"]),
        ]

    def test_limits_must_be_positive_whole_numbers(self):
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        for bad in (0, -1, 1.5, True):
            with pytest.raises(ValueError, match="max_lines"):
                MarkdownLoader(max_lines=bad)
            with pytest.raises(ValueError, match="max_tokens"):
                MarkdownLoader(max_tokens=bad)
        loader = MarkdownLoader(max_lines=None, max_tokens=None)
        assert loader.max_lines is None and loader.max_tokens is None


class TestMarkdownExtensions:
    @pytest.mark.parametrize("name", ["team.md", "team.markdown", "TEAM.MARKDOWN"])
    def test_default_loaders_use_markdown_loader(self, name):
        from graphrag_sdk.api.main import GraphRAG
        from graphrag_sdk.discovery.pipeline import _default_loader_for
        from graphrag_sdk.ingestion.loaders.markdown_loader import MarkdownLoader

        assert isinstance(GraphRAG._default_loader_for(name), MarkdownLoader)
        assert isinstance(_default_loader_for(name), MarkdownLoader)

    @pytest.mark.parametrize("name", ["team.md", "team.markdown", "TEAM.MARKDOWN"])
    def test_files_tool_parses_markdown_structure(self, name):
        from graphrag_sdk.tools.files import document_from_bytes

        output = document_from_bytes(name, b"# Staff\n\nAlice leads the team.\n")

        assert output.document_info.metadata["loader"] == "markdown"
        assert [e.type for e in output.elements] == ["header", "paragraph"]
