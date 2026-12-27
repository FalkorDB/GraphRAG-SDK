# GraphRAG SDK — Ingestion: PDF Loader

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.exceptions import LoaderError
from graphrag_sdk.core.models import DocumentInfo, DocumentOutput
from graphrag_sdk.ingestion.loaders.base import LoaderStrategy

logger = logging.getLogger(__name__)

#: Most pages a PDF may have: one with more is refused before a page is read.
MAX_PDF_PAGES = 10_000
#: Most characters of text a PDF may yield. Reading stops at the page that
#: passes it, so a small file whose pages expand to far more text (many pages
#: drawing one shared content stream, say) is refused before that text piles
#: up. It bounds the text kept, not the memory to extract one page: a page's
#: text is read whole before it is counted.
MAX_PDF_CHARS = 50_000_000
#: Most seconds of wall time, and of CPU time where the OS limits it, that
#: :func:`read_pdf_isolated` gives a whole PDF before it stops the reader.
#: Read when called, so it may be changed at run time.
PDF_PARSE_SECONDS = 600
#: The same for a preview sample (:func:`sample_pdf_isolated`), which
#: reads a few middle pages.
PDF_SAMPLE_SECONDS = 60
#: Most bytes of address space the reader process may use (Linux only:
#: macOS does not enforce the limit and Windows has none). On Linux a reader
#: that cannot set it reads nothing; ``None`` reads PDFs without the limit,
#: and anything but ``None`` or a positive whole number raises ValueError.
PDF_PARSE_MEMORY_BYTES: int | None = 2 * 1024**3
#: Most reader processes that run at once, for every caller in this process
#: together (previews and ingestion alike): another waits for one to end, so
#: they hold at most this many times :data:`PDF_PARSE_MEMORY_BYTES`. Each
#: reader is stopped after its own time limit, so the wait ends. Read when a
#: reader starts; ``None`` runs any number.
PDF_MAX_READERS: int | None = 4

_WORKER = Path(__file__).with_name("_pdf_worker.py")
#: The readers running now, under ``_readers``.
_readers = threading.Condition()
_readers_running = 0

_NO_BACKEND = (
    "A PDF library is required for PDF loading. Install one of:\n"
    "  pip install graphrag-sdk[pdf]       # pypdf (default)\n"
    "  pip install graphrag-sdk[pdf-fast]  # PyMuPDF, AGPL-3.0"
)


def _too_many_pages(name: str, count: int, max_pages: int) -> LoaderError:
    return LoaderError(f"PDF {name!r} has {count:,} pages, over max_pages={max_pages:,}.")


class PdfTooLargeError(LoaderError):
    """The PDF holds more than the ``max_bytes`` it was to be read within."""

    def __init__(self, name: str, size: int, max_bytes: int) -> None:
        super().__init__(f"PDF {name!r} holds {size:,} bytes, over {max_bytes:,}.")
        self.size = size
        self.max_bytes = max_bytes


def _too_much_text(name: str, max_chars: int, page: int, count: int) -> LoaderError:
    return LoaderError(
        f"PDF {name!r} has more than max_chars={max_chars:,} characters of text "
        f"(passed on page {page:,} of {count:,})."
    )


def read_pdf_pages(
    pages: Iterable[Any],
    count: int,
    page_text: Callable[[Any], str | None],
    *,
    name: str,
    max_pages: int | None = MAX_PDF_PAGES,
    max_chars: int | None = MAX_PDF_CHARS,
) -> list[str]:
    """The text of each of a PDF's ``count`` pages (``""`` for none), within the limits.

    A PDF of more than ``max_pages`` pages is refused before any page is
    read. Every character a page yields, blank ones too, counts toward
    ``max_chars``, and reading stops at the page that passes it, so at most
    ``max_chars`` and one page of text are held. ``None`` lifts a limit.

    Raises:
        LoaderError: the PDF is over a limit.
    """
    if max_pages is not None and count > max_pages:
        raise _too_many_pages(name, count, max_pages)
    texts: list[str] = []
    total = 0
    for page in pages:
        text = page_text(page) or ""
        total += len(text)
        if max_chars is not None and total > max_chars:
            raise _too_much_text(name, max_chars, len(texts) + 1, count)
        texts.append(text)
    return texts


def join_pdf_pages(texts: list[str], backend: str) -> str:
    """A PDF's text from its pages' text, leaving out pages with none (for
    PyMuPDF, also pages of only whitespace), as :class:`PdfLoader` does."""
    if backend == "pymupdf":
        return "\n\n".join(t for t in texts if t.strip())
    return "\n\n".join(t for t in texts if t)


def read_pdf_isolated(
    data: bytes | os.PathLike[str],
    *,
    name: str,
    max_pages: int | None = MAX_PDF_PAGES,
    max_chars: int | None = MAX_PDF_CHARS,
    seconds: float | None = None,
    memory_bytes: int | None = None,
) -> tuple[list[str], int, str]:
    """``(page texts, page count, backend)`` of the PDF ``data``, read in a
    child process that is stopped if it runs too long or uses too much.
    ``data`` is the PDF's bytes, or the path of a file the child opens
    itself, so this process never holds it.

    A PDF's text is read a whole page at a time, so a small page can make a
    parser use any amount of memory and time before :func:`read_pdf_pages`
    counts its text. The child sets its own CPU-time limit (POSIX) and
    address-space limit (Linux only), and is killed after ``seconds`` of wall
    time on every platform; the parent's memory holds only the result.
    ``seconds`` defaults to :data:`PDF_PARSE_SECONDS` and ``memory_bytes`` to
    :data:`PDF_PARSE_MEMORY_BYTES`.

    Every page is read within ``max_pages`` and ``max_chars``, as
    :func:`read_pdf_pages` does, with the same errors. The child prefers
    PyMuPDF and falls back to pypdf, as :class:`PdfLoader` does. At most
    :data:`PDF_MAX_READERS` children run at once; a call waits for a place.
    Blocking: call it from a worker thread in async code.

    The child is ``sys.executable -I``, so this process must run from a
    Python interpreter that can import the PDF library. A frozen app
    (``sys.frozen``, such as a PyInstaller build) has none and is refused; in
    a host that embeds Python, ``sys.executable`` may name the host itself
    (uWSGI does), and PDFs cannot be read this way there.

    Raises:
        LoaderError: the PDF is over a limit, the parser failed, the
            child process was stopped, or no Python interpreter can start it.
        ImportError: neither PyMuPDF nor pypdf is installed.
        ValueError: ``memory_bytes`` (or :data:`PDF_PARSE_MEMORY_BYTES`) is
            neither None nor a positive whole number.
    """
    opts: dict[str, Any] = {"mode": "all", "max_pages": max_pages, "max_chars": max_chars}
    if not isinstance(data, bytes):
        # Absolute, as written: abspath would drop "link/.." where the link
        # leads elsewhere, and the child could open another file. An absolute
        # path needs no working directory (which may have been removed).
        path = os.fspath(data)
        opts["file"] = path if os.path.isabs(path) else os.path.join(os.getcwd(), path)
        data = b""
    result = _run_reader(data, opts, name=name, seconds=seconds, memory_bytes=memory_bytes)
    error = result.get("error")
    if error is None:
        return list(result["texts"]), int(result["count"]), str(result["backend"])
    if error == "too_many_pages" and max_pages is not None:
        raise _too_many_pages(name, int(result["count"]), max_pages)
    if error == "too_much_text" and max_chars is not None:
        raise _too_much_text(name, max_chars, int(result["page"]), int(result["count"]))
    raise LoaderError(f"Failed to read PDF {name!r}: {error}")


def sample_pdf_isolated(
    data: bytes | BinaryIO,
    *,
    name: str,
    max_chars: int,
    pages: int,
    seconds: float | None = None,
    memory_bytes: int | None = None,
    max_bytes: int | None = None,
) -> tuple[list[str], list[int], int]:
    """``(page texts, their lengths, page count)``: the text of up to
    ``pages`` middle pages of the PDF ``data``, read in a child process as
    :func:`read_pdf_isolated` reads a whole one (``seconds`` defaults to
    :data:`PDF_SAMPLE_SECONDS`).

    ``data`` is the PDF's bytes or a file open for reading. On POSIX the
    child reads that open file itself, from its start (it inherits the
    descriptor), so this process never holds the bytes; elsewhere they are
    read here and sent. A PDF of more than ``max_bytes`` bytes is refused
    with :class:`PdfTooLargeError` before it is parsed, even one that grew
    after its size was checked.

    Pages are read until their text holds ``max_chars`` characters. The
    child collapses each page's whitespace runs to one space and cuts it to
    its middle ``max_chars`` characters, so this process receives less than
    twice ``max_chars`` of them however much a page expands; ``lengths`` are
    the pages' lengths before either.
    Blocking: call it from a worker thread in async code.

    Raises:
        PdfTooLargeError: the PDF holds more than ``max_bytes``.
        LoaderError: the parser failed, or the child process was stopped.
        ImportError: neither PyMuPDF nor pypdf is installed.
        ValueError: ``memory_bytes`` (or :data:`PDF_PARSE_MEMORY_BYTES`) is
            neither None nor a positive whole number.
    """
    if seconds is None:
        seconds = PDF_SAMPLE_SECONDS
    opts: dict[str, Any] = {"mode": "sample", "pages": pages, "max_chars": max_chars}
    fd = None
    if not isinstance(data, bytes):
        if os.name == "posix":
            fd = data.fileno()
            opts.update(fd=fd, max_bytes=max_bytes)
            data = b""
        else:  # no descriptor to pass on: read it here, as the child would
            data = data.read() if max_bytes is None else data.read(max_bytes + 1)
    if max_bytes is not None and len(data) > max_bytes:
        raise PdfTooLargeError(name, len(data), max_bytes)
    result = _run_reader(data, opts, name=name, seconds=seconds, memory_bytes=memory_bytes, fd=fd)
    if result.get("error") == "too_large" and max_bytes is not None:
        raise PdfTooLargeError(name, int(result["size"]), max_bytes)
    if result.get("error") is not None:
        raise LoaderError(f"Failed to read PDF {name!r}: {result['error']}")
    return list(result["texts"]), [int(n) for n in result["lengths"]], int(result["count"])


def _run_reader(
    data: bytes,
    opts: dict[str, Any],
    *,
    name: str,
    seconds: float | None,
    memory_bytes: int | None,
    fd: int | None = None,
) -> dict[str, Any]:
    """The child's result for ``opts``: the pages, or an over-limit error for
    the caller to raise. Raises the errors any read can end in. ``fd`` is an
    open file the child inherits, to read the PDF from."""
    if seconds is None:
        seconds = PDF_PARSE_SECONDS
    if memory_bytes is None:
        memory_bytes = PDF_PARSE_MEMORY_BYTES
    # 0 would set no limit, so only None turns it off.
    memory_bytes = _check_limit("PDF_PARSE_MEMORY_BYTES (memory_bytes)", memory_bytes)
    _check_limit("PDF_MAX_READERS", PDF_MAX_READERS)
    opts = {
        **opts,
        "seconds": max(1, int(seconds)),
        "memory_bytes": memory_bytes,
        "path": [p for p in sys.path if isinstance(p, str)],
    }
    exe, env = _python()
    extra: dict[str, Any] = {}
    if sys.platform == "win32":
        extra["creationflags"] = subprocess.CREATE_NO_WINDOW
    if fd is not None:
        extra["pass_fds"] = (fd,)
    with _reader_place():
        try:
            proc = subprocess.Popen(
                [exe, "-I", str(_WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=env,
                **extra,
            )
        except OSError as exc:
            raise LoaderError(
                f"Could not start the process that reads PDF {name!r}: {exc}"
            ) from exc
        try:
            out, _ = proc.communicate(json.dumps(opts).encode() + b"\n" + data, timeout=seconds)
        except subprocess.TimeoutExpired:
            raise LoaderError(
                f"PDF {name!r} took more than {seconds:g} s to read; its reader was stopped."
            ) from None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
    try:
        result = json.loads(out.decode("utf-8", "surrogatepass")) if out else None
    except ValueError:
        result = None
    if not isinstance(result, dict):
        raise LoaderError(f"PDF {name!r} could not be read: {_stopped(proc.returncode, seconds)}.")
    error = result.get("error")
    if error == "no_backend":
        raise ImportError(_NO_BACKEND)
    if error == "memory":
        limit = result.get("limit") or memory_bytes  # an inherited limit may be lower
        if not limit:
            raise LoaderError(f"PDF {name!r} ran out of memory to read; its reader was stopped.")
        raise LoaderError(
            f"PDF {name!r} needs more than {limit / 2**20:,.0f} MiB of memory "
            "to read; its reader was stopped."
        )
    if error == "no_memory_limit":
        raise LoaderError(
            f"PDF {name!r} was not read: its reader could not limit its memory "
            f"to {memory_bytes / 2**20:,.0f} MiB here. Set "
            "pdf_loader.PDF_PARSE_MEMORY_BYTES = None to read PDFs without that limit."
        )
    if error == "failed":
        raise LoaderError(f"Failed to read PDF {name!r}: {result.get('message', error)}")
    return result


@contextlib.contextmanager
def _reader_place() -> Iterator[None]:
    """Hold one of the :data:`PDF_MAX_READERS` places while a reader runs."""
    global _readers_running
    with _readers:
        _readers.wait_for(lambda: PDF_MAX_READERS is None or _readers_running < PDF_MAX_READERS)
        _readers_running += 1
    try:
        yield
    finally:
        with _readers:
            _readers_running -= 1
            _readers.notify_all()


def _python() -> tuple[str, dict[str, str] | None]:
    """The interpreter to run the reader with, and its environment."""
    exe = sys.executable
    if not exe:
        raise LoaderError("No Python executable to read a PDF with (sys.executable is empty).")
    if getattr(sys, "frozen", False):
        # sys.executable is the app itself, which would run again, not the reader.
        raise LoaderError(
            "PDFs are read in a Python child process, and this frozen app has no "
            "Python interpreter to start one with."
        )
    base = getattr(sys, "_base_executable", None)
    if sys.platform == "win32" and base and os.path.normcase(base) != os.path.normcase(exe):
        # A Windows venv's python.exe starts the real interpreter as its own
        # child, which a kill would miss: run that one, as multiprocessing does.
        return base, {**os.environ, "__PYVENV_LAUNCHER__": exe}
    return exe, None


def _stopped(returncode: int | None, seconds: float) -> str:
    """Why the reader process ended without a result."""
    if returncode is not None and returncode < 0:
        try:
            sig = signal.Signals(-returncode)
        except ValueError:
            return f"its reader was stopped by signal {-returncode}"
        if sig.name == "SIGXCPU":
            return f"its reader used more than {seconds:g} s of CPU time and was stopped"
        if sig.name == "SIGKILL":
            return "its reader was killed (out of memory?)"
        return f"its reader stopped on {sig.name}"
    return f"its reader exited with code {returncode}"


def _check_limit(name: str, value: int | None) -> int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive whole number or None")
    return value


class PdfLoader(LoaderStrategy):
    """Load text from a PDF file.

    Prefers ``PyMuPDF`` (fitz) with ``sort=True`` for layout-preserving extraction
    that keeps table column alignment intact — this materially improves entity
    extraction recall on technical PDFs. Falls back to ``pypdf`` when PyMuPDF
    is not installed.

    Install one of:
      - ``pip install graphrag-sdk[pdf]``       — pypdf (default, Apache-2.0)
      - ``pip install graphrag-sdk[pdf-fast]``  — PyMuPDF (AGPL-3.0, faster + table-aware)

    Args:
        max_pages: Most pages a PDF may have (default 10,000); one with more
            is refused with :class:`LoaderError` before a page is read.
        max_chars: Most characters of text a PDF may yield (default
            50,000,000); reading stops with :class:`LoaderError` at the page
            that passes it, so the text of a small file that expands to far
            more cannot pile up. One page's text is read whole before it is
            counted, so this bounds the text kept, not the memory to extract
            one page. ``None`` lifts either limit.
        isolated: Read the PDF in a child process with time and memory
            limits (:func:`read_pdf_isolated`), so one whose pages expand
            without end is stopped instead of exhausting this process. Use it
            for PDFs you did not write; ``GraphRAGToolkit`` always does.
            The child runs on ``sys.executable``, which a frozen app cannot
            start (see :func:`read_pdf_isolated`).
            Default ``False``: read in this process.
    """

    max_pages: int | None = MAX_PDF_PAGES
    max_chars: int | None = MAX_PDF_CHARS
    isolated: bool = False

    def __init__(
        self,
        *,
        max_pages: int | None = MAX_PDF_PAGES,
        max_chars: int | None = MAX_PDF_CHARS,
        isolated: bool = False,
    ) -> None:
        self.max_pages = _check_limit("max_pages", max_pages)
        self.max_chars = _check_limit("max_chars", max_chars)
        self.isolated = bool(isolated)

    def _read_pages(
        self, path: Path, pages: Iterable[Any], count: int, page_text: Callable[[Any], str | None]
    ) -> list[str]:
        return read_pdf_pages(
            pages,
            count,
            page_text,
            name=str(path),
            max_pages=self.max_pages,
            max_chars=self.max_chars,
        )

    async def load(self, source: str, ctx: Context) -> DocumentOutput:
        ctx.log(f"Loading PDF: {source}")
        return await asyncio.to_thread(self._load_sync, source)

    def _load_sync(self, source: str) -> DocumentOutput:
        path = Path(source)
        if not path.exists():
            raise LoaderError(f"PDF file not found: {source}")
        if self.isolated:
            return self._load_isolated(path)

        # Try PyMuPDF first (better table/layout support)
        try:
            return self._load_with_pymupdf(path)
        except ImportError:
            logger.info("PyMuPDF not available, falling back to pypdf")

        # Fallback to pypdf
        try:
            return self._load_with_pypdf(path)
        except ImportError:
            raise ImportError(_NO_BACKEND)

    def _load_isolated(self, path: Path) -> DocumentOutput:
        """Read the PDF in a child process (:func:`read_pdf_isolated`), which
        opens the file itself: this process never holds its bytes."""
        texts, page_count, backend = read_pdf_isolated(
            path, name=str(path), max_pages=self.max_pages, max_chars=self.max_chars
        )
        full_text = join_pdf_pages(texts, backend)
        logger.info(
            "PDF loaded with %s in a child process: %d pages, %d chars",
            backend,
            page_count,
            len(full_text),
        )
        return DocumentOutput(
            text=full_text,
            document_info=DocumentInfo(
                path=str(path),
                metadata={"page_count": page_count, "loader": "pdf", "pdf_backend": backend},
            ),
        )

    def _load_with_pymupdf(self, path: Path) -> DocumentOutput:
        """Extract text using PyMuPDF with sort=True for table-aware layout."""
        import fitz  # PyMuPDF

        doc = None
        try:
            doc = fitz.open(str(path))
            page_count = len(doc)
            texts = self._read_pages(path, doc, page_count, lambda p: p.get_text(sort=True))
            pages = [t for t in texts if t.strip()]
        except LoaderError:
            raise
        except Exception as exc:
            logger.error("Failed to read PDF %s with PyMuPDF: %s", path, exc)
            logger.debug("PyMuPDF read failure details", exc_info=True)
            raise LoaderError(f"Failed to read PDF {path}: {exc}") from exc
        finally:
            if doc is not None:
                doc.close()

        full_text = "\n\n".join(pages)
        logger.info(
            "PDF loaded with PyMuPDF (sort=True): %d pages, %d chars",
            page_count,
            len(full_text),
        )
        return DocumentOutput(
            text=full_text,
            document_info=DocumentInfo(
                path=str(path),
                metadata={
                    "page_count": page_count,
                    "loader": "pdf",
                    "pdf_backend": "pymupdf",
                },
            ),
        )

    def _load_with_pypdf(self, path: Path) -> DocumentOutput:
        """Extract text using pypdf (fallback)."""
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(path))
            page_count = len(reader.pages)
            texts = self._read_pages(path, reader.pages, page_count, lambda p: p.extract_text())
            pages = [t for t in texts if t]

            full_text = "\n\n".join(pages)
            logger.info(
                "PDF loaded with pypdf: %d pages, %d chars",
                page_count,
                len(full_text),
            )
            return DocumentOutput(
                text=full_text,
                document_info=DocumentInfo(
                    path=str(path),
                    metadata={
                        "page_count": page_count,
                        "loader": "pdf",
                        "pdf_backend": "pypdf",
                    },
                ),
            )
        except LoaderError:
            raise
        except Exception as exc:
            logger.error("Failed to read PDF %s with pypdf: %s", path, exc)
            logger.debug("pypdf read failure details", exc_info=True)
            raise LoaderError(f"Failed to read PDF {path}: {exc}") from exc
