# GraphRAG SDK — Ingestion: the child process that reads a PDF
"""Reads one PDF's page text in a child process, under resource limits.

:func:`graphrag_sdk.ingestion.loaders.pdf_loader.read_pdf_isolated` (and
``sample_pdf_isolated``) runs this file by its path with ``python -I``, so
the child imports no part of ``graphrag_sdk``, only the PDF library. Its
stdin holds one JSON line of options, then the PDF's bytes; it writes one
JSON object to its original stdout, and anything the PDF library prints goes
to stderr instead.

The child sets its own limits before it reads the PDF: CPU seconds
(``RLIMIT_CPU``, on POSIX) and address space (``RLIMIT_AS``, Linux only:
macOS does not enforce it and Windows has no ``resource`` module). The
parent stops it after ``seconds`` of wall time on every platform.

Results: ``{"texts": [...], "count": n, "backend": name}`` (a sample also
has ``"lengths"``, each page's length before it was cut), or
``{"error": kind, ...}`` where kind is ``too_many_pages``, ``too_much_text``,
``no_backend``, ``memory`` or ``failed``. The parent turns them into the same
errors an in-process read raises.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
from typing import Any

#: How MuPDF reports an allocation that failed: a RuntimeError such as
#: "code=2: calloc (4104 x 1 bytes) failed", not a MemoryError.
_ALLOC_FAILED = re.compile(r"\b(?:[cm]|re)alloc\b[^\n]{0,200}\bfailed\b")


def _set_limit(name: str, value: int | None, *, extra: int = 0) -> bool:
    """Set the resource limit ``name``; whether it was set."""
    try:
        import resource
    except ImportError:  # Windows
        return False
    kind = getattr(resource, name, None)
    if not value or kind is None:
        return False
    _, hard = resource.getrlimit(kind)
    cap = value + extra
    if hard != resource.RLIM_INFINITY:
        value, cap = min(value, hard), min(cap, hard)
    try:
        resource.setrlimit(kind, (value, cap))
    except (ValueError, OSError):
        return False  # the OS does not let this process set it
    return True


def _open(data: bytes) -> tuple[int, str, Any]:
    """``(page count, backend, text of page i)``, preferring PyMuPDF."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        fitz = None
    if fitz is not None:
        doc = fitz.open(stream=data, filetype="pdf")
        return len(doc), "pymupdf", lambda i: doc[i].get_text(sort=True)
    from pypdf import PdfReader  # ImportError: no backend

    reader = PdfReader(io.BytesIO(data))
    return len(reader.pages), "pypdf", lambda i: reader.pages[i].extract_text()


def _read(data: bytes, opts: dict[str, Any]) -> dict[str, Any]:
    try:
        count, backend, page_text = _open(data)
    except ImportError:
        return {"error": "no_backend"}
    max_chars = opts.get("max_chars")
    texts: list[str] = []
    if opts["mode"] == "sample":
        # A few middle pages, stopping once they hold max_chars. Each is cut
        # to its middle max_chars characters here: the pages before the last
        # hold fewer than max_chars, so less than twice max_chars is sent
        # however much one page expands.
        lengths: list[int] = []
        first = count // 2
        for i in range(first, min(first + opts["pages"], count)):
            text = page_text(i) or ""
            lengths.append(len(text))
            start = max(0, (len(text) - max_chars) // 2)
            texts.append(text[start : start + max_chars])
            if sum(lengths) >= max_chars:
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


def main() -> None:
    # The result goes to the original stdout; whatever the PDF library prints
    # goes to stderr, so it cannot break the result.
    result_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    stdin = sys.stdin.buffer
    opts = json.loads(stdin.readline())
    sys.path[:] = opts["path"]  # the parent's, to find the PDF library
    capped = _set_limit("RLIMIT_AS", opts.get("memory_bytes") if sys.platform == "linux" else None)
    # Past the soft limit the OS sends SIGXCPU, past the hard one SIGKILL.
    _set_limit("RLIMIT_CPU", opts.get("seconds"), extra=5)
    data = stdin.read()
    try:
        result = _read(data, opts)
    except MemoryError:
        result = {"error": "memory"}
    except Exception as exc:  # the parser's own failure, reported as a LoaderError
        message = (str(exc) or type(exc).__name__)[:2000]
        if capped and _ALLOC_FAILED.search(message):
            result = {"error": "memory"}
        else:
            result = {"error": "failed", "message": message}
    del data
    result_out.write(json.dumps(result, ensure_ascii=False).encode("utf-8", "surrogatepass"))
    result_out.close()


if __name__ == "__main__":
    main()
