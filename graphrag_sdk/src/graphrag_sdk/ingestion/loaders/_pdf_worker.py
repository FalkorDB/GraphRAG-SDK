# GraphRAG SDK — Ingestion: the child process that reads a PDF
"""Reads one PDF's page text in a child process, under resource limits.

:func:`graphrag_sdk.ingestion.loaders.pdf_loader.read_pdf_isolated` (and
``sample_pdf_isolated``) runs this file by its path with ``python -I``, so
the child imports no part of ``graphrag_sdk``, only the PDF library. Its
stdin holds one JSON line of options, then the PDF's bytes (none when the
options name a file to open, or an open file it inherited: ``fd``, read
within ``max_bytes``); it writes one JSON object to its original stdout,
and anything the PDF library prints goes to stderr instead.

The child sets its own limits before it reads the PDF: CPU seconds
(``RLIMIT_CPU``, on POSIX) and address space (``RLIMIT_AS``, Linux only:
macOS does not enforce it and Windows has no ``resource`` module), keeping
any stricter limit it inherited. The parent stops it after ``seconds`` of
wall time on every platform.

Results: ``{"texts": [...], "count": n, "backend": name}`` (a sample also
has ``"lengths"``, each page's length before it was cut), or
``{"error": kind, ...}`` where kind is ``too_many_pages``, ``too_much_text``,
``too_large`` (the inherited file holds more than ``max_bytes``: ``size``),
``no_backend``, ``memory`` (with the ``limit`` in force), ``no_memory_limit``
(one was asked for on Linux and could not be set, so nothing was read) or
``failed``. The parent turns them into the same errors an in-process read
raises.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from typing import Any, BinaryIO

#: How MuPDF reports an allocation that failed: a RuntimeError such as
#: "code=2: calloc (4104 x 1 bytes) failed", not a MemoryError.
_ALLOC_FAILED = re.compile(r"\b(?:[cm]|re)alloc\b[^\n]{0,200}\bfailed\b")


def _set_limit(name: str, value: int | None, *, extra: int = 0) -> int | None:
    """Lower the resource limit ``name`` to ``value`` (its hard limit to
    ``value + extra``); the soft limit now in force, or None if none was set.

    A stricter limit the process inherited, soft or hard, is kept: the
    reader never gets more than the process that started it had.
    """
    try:
        import resource
    except ImportError:  # Windows
        return None
    kind = getattr(resource, name, None)
    if not value or kind is None:
        return None
    soft, hard = resource.getrlimit(kind)
    if soft != resource.RLIM_INFINITY:
        value = min(value, soft)
    cap = value + extra
    if hard != resource.RLIM_INFINITY:
        value, cap = min(value, hard), min(cap, hard)
    try:
        resource.setrlimit(kind, (value, cap))
    except (ValueError, OSError):
        return None  # the OS does not let this process set it
    return value


def _open(source: bytes | str) -> tuple[int, str, Any]:
    """``(page count, backend, text of page i)`` of the PDF's bytes, or of
    the file at a path, preferring PyMuPDF."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        if isinstance(source, str):
            doc = fitz.open(source)
        else:
            doc = fitz.open(stream=source, filetype="pdf")
        return len(doc), "pymupdf", lambda i: doc[i].get_text(sort=True)
    from pypdf import PdfReader  # ImportError: no backend

    reader = PdfReader(source if isinstance(source, str) else io.BytesIO(source))
    return len(reader.pages), "pypdf", lambda i: reader.pages[i].extract_text()


def _middle(text: str, max_chars: int) -> str:
    """The middle ``max_chars`` characters of ``text``, without the words cut
    at either end, as ``graphrag_sdk.tools.files.middle_sample`` cuts them."""
    if len(text) <= max_chars:
        return text
    start = (len(text) - max_chars) // 2
    end = start + max_chars
    space = text.find(" ", start, start + 80)
    if space != -1:
        start = space + 1
    space = text.rfind(" ", end - 80, end)
    if space > start:
        end = space
    return text[start:end]


def _read(source: bytes | str, opts: dict[str, Any]) -> dict[str, Any]:
    try:
        count, backend, page_text = _open(source)
    except ImportError:
        return {"error": "no_backend"}
    max_chars = opts.get("max_chars")
    texts: list[str] = []
    if opts["mode"] == "sample":
        # A few middle pages, stopping once their text holds max_chars. A
        # page's whitespace runs are collapsed, as the sample's are, so a page
        # of mostly layout spaces still gives text, and it is cut to its middle
        # max_chars characters here: the pages before the last hold fewer than
        # max_chars, so less than twice max_chars is sent however much one
        # page expands. lengths are the pages' lengths before either.
        lengths: list[int] = []
        held = 0
        first = count // 2
        for i in range(first, min(first + opts["pages"], count)):
            text = page_text(i) or ""
            lengths.append(len(text))
            text = " ".join(text.split())
            held += len(text)
            texts.append(_middle(text, max_chars))
            if held >= max_chars:
                break
        return {"texts": texts, "lengths": lengths, "count": count, "backend": backend}
    max_pages = opts.get("max_pages")
    if max_pages is not None and count > max_pages:
        return {"error": "too_many_pages", "count": count}
    total = 0
    for i in range(count):
        text = page_text(i) or ""
        total += len(text)
        if max_chars is not None and total > max_chars:
            return {"error": "too_much_text", "page": i + 1, "count": count}
        texts.append(text)
    return {"texts": texts, "count": count, "backend": backend}


def _apply_limits(opts: dict[str, Any]) -> tuple[int | None, dict[str, Any] | None]:
    """Set the reader's limits: ``(the address-space limit in force, None)``,
    or ``(None, error result)`` when a memory limit was asked for on Linux
    and could not be set, so the PDF is not read without it."""
    memory = opts.get("memory_bytes") if sys.platform == "linux" else None
    capped = _set_limit("RLIMIT_AS", memory)
    if memory is not None and capped is None:  # 0 sets no limit either
        return None, {"error": "no_memory_limit"}
    # Past the soft limit the OS sends SIGXCPU, past the hard one SIGKILL.
    # The parent's wall-time limit applies whether or not this one is set.
    _set_limit("RLIMIT_CPU", opts.get("seconds"), extra=5)
    return capped, None


def main() -> None:
    # The result goes to the original stdout; whatever the PDF library prints
    # goes to stderr, so it cannot break the result.
    result_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    stdin = sys.stdin.buffer
    opts = json.loads(stdin.readline())
    sys.path[:] = opts["path"]  # the parent's, to find the PDF library
    result = _result(opts, stdin)
    result_out.write(json.dumps(result, ensure_ascii=False).encode("utf-8", "surrogatepass"))
    result_out.close()


def _from_descriptor(fd: int, max_bytes: int | None) -> bytes | dict[str, Any]:
    """The bytes of the open file ``fd`` from its start, or a ``too_large``
    error when it holds more than ``max_bytes`` (it may have grown since the
    parent checked its size)."""
    with os.fdopen(fd, "rb") as fh:
        fh.seek(0)
        data = fh.read() if max_bytes is None else fh.read(max_bytes + 1)
        if max_bytes is not None and len(data) > max_bytes:
            return {"error": "too_large", "size": max(os.fstat(fd).st_size, len(data))}
    return data


def _result(opts: dict[str, Any], stdin: BinaryIO) -> dict[str, Any]:
    """The result for ``opts``, under the limits it sets. The PDF is ``opts``'
    ``file`` (opened here), its ``fd`` (inherited) or the rest of ``stdin``,
    which is not read when the limits cannot be set: the parent ignores what
    it could not send."""
    capped, refused = _apply_limits(opts)
    if refused:
        return refused
    try:
        if opts.get("fd") is not None:
            source = _from_descriptor(opts["fd"], opts.get("max_bytes"))
            if isinstance(source, dict):
                return source
            return _read(source, opts)
        return _read(opts.get("file") or stdin.read(), opts)
    except MemoryError:  # reading the bytes, or parsing them
        return {"error": "memory", "limit": capped}
    except Exception as exc:  # the parser's own failure, reported as a LoaderError
        message = (str(exc) or type(exc).__name__)[:2000]
        if capped and _ALLOC_FAILED.search(message):
            return {"error": "memory", "limit": capped}
        return {"error": "failed", "message": message}


if __name__ == "__main__":
    main()
