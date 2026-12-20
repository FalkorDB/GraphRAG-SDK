# GraphRAG SDK — Ingestion: PDF Loader

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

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
        raise LoaderError(f"PDF {name!r} has {count:,} pages, over max_pages={max_pages:,}.")
    texts: list[str] = []
    total = 0
    for page in pages:
        text = page_text(page) or ""
        total += len(text)
        if max_chars is not None and total > max_chars:
            raise LoaderError(
                f"PDF {name!r} has more than max_chars={max_chars:,} characters of text "
                f"(passed on page {len(texts) + 1:,} of {count:,})."
            )
        texts.append(text)
    return texts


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
    """

    max_pages: int | None = MAX_PDF_PAGES
    max_chars: int | None = MAX_PDF_CHARS

    def __init__(
        self, *, max_pages: int | None = MAX_PDF_PAGES, max_chars: int | None = MAX_PDF_CHARS
    ) -> None:
        self.max_pages = _check_limit("max_pages", max_pages)
        self.max_chars = _check_limit("max_chars", max_chars)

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

        # Try PyMuPDF first (better table/layout support)
        try:
            return self._load_with_pymupdf(path)
        except ImportError:
            logger.info("PyMuPDF not available, falling back to pypdf")

        # Fallback to pypdf
        try:
            return self._load_with_pypdf(path)
        except ImportError:
            raise ImportError(
                "A PDF library is required for PDF loading. Install one of:\n"
                "  pip install graphrag-sdk[pdf]       # pypdf (default)\n"
                "  pip install graphrag-sdk[pdf-fast]  # PyMuPDF, AGPL-3.0"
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
