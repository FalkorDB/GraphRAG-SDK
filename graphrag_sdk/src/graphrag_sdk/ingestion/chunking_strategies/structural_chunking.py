# GraphRAG SDK — Ingestion: Structural Chunking
#
# A format-agnostic chunker that groups parsed DocumentElements.
# Keeps paragraphs and their hierarchical context (headers) together.
#
# Delegates oversized blocks to a fallback chunker (e.g., SentenceTokenCapChunking).

from __future__ import annotations

import tiktoken

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import DocumentElement, DocumentOutput, TextChunk, TextChunks
from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy


class StructuralChunking(ChunkingStrategy):
    """Groups document elements based on structure, constrained by a token cap.

    Reads ``document.elements`` (a tree/list of ``DocumentElement``).
    Groups them into chunks up to ``max_tokens``.
    If a single element exceeds ``max_tokens``, delegates it to ``fallback_chunker``.

    Args:
        fallback_chunker: Chunker to handle oversized elements. Default: SentenceTokenCapChunking.
            Its ``max_tokens`` and ``encoding_name``, when it has them, also
            apply to the structural chunks; otherwise the defaults below do.
        max_tokens: Maximum tokens per structural chunk. Default: 384
            (measured best for relationship extraction; see
            SentenceTokenCapChunking for why).
        encoding_name: tiktoken encoding to use. Default ``cl100k_base``.
    """

    _UNSET = object()

    def __init__(
        self,
        fallback_chunker: ChunkingStrategy | None = None,
        max_tokens: int | object = _UNSET,
        encoding_name: str | object = _UNSET,
        overlap_sentences: int | object = _UNSET,
    ) -> None:
        super().__init__()

        if fallback_chunker is not None:
            _conflicts = [
                name
                for name, val in [
                    ("max_tokens", max_tokens),
                    ("encoding_name", encoding_name),
                    ("overlap_sentences", overlap_sentences),
                ]
                if val is not StructuralChunking._UNSET
            ]
            if _conflicts:
                raise TypeError(
                    f"StructuralChunking: {', '.join(_conflicts)} cannot be used together "
                    "with 'fallback_chunker'. Configure those parameters on the "
                    "fallback chunker directly."
                )
            self.fallback_chunker = fallback_chunker
            cap = getattr(fallback_chunker, "max_tokens", None)
            if cap is None:
                cap = 384
            elif not isinstance(cap, int) or isinstance(cap, bool):
                raise TypeError(
                    "StructuralChunking: the fallback chunker's 'max_tokens' must be an "
                    f"int, got {type(cap).__name__}."
                )
            elif cap < 1:
                raise ValueError(
                    f"StructuralChunking: the fallback chunker's 'max_tokens' must be >= 1, "
                    f"got {cap}."
                )
            self.max_tokens = cap
            encoding = getattr(fallback_chunker, "encoding_name", None)
            self.encoding_name = (
                encoding if encoding in tiktoken.list_encoding_names() else "cl100k_base"
            )
        else:
            self.max_tokens = max_tokens if max_tokens is not StructuralChunking._UNSET else 384
            self.encoding_name = (
                encoding_name if encoding_name is not StructuralChunking._UNSET else "cl100k_base"
            )
            _overlap = (
                overlap_sentences if overlap_sentences is not StructuralChunking._UNSET else 2
            )

            from graphrag_sdk.ingestion.chunking_strategies.sentence_token_cap import (
                SentenceTokenCapChunking,
            )

            self.fallback_chunker = SentenceTokenCapChunking(
                max_tokens=self.max_tokens,
                encoding_name=self.encoding_name,
                overlap_sentences=_overlap,
            )

    async def chunk(self, text: str, ctx: Context) -> TextChunks:
        ctx.log("StructuralChunking: No structural elements found. Delegating to fallback chunker.")
        return await self.fallback_chunker.chunk(text, ctx)

    async def chunk_document(self, document: DocumentOutput, ctx: Context) -> TextChunks:
        if not document.elements:
            return await self.chunk(document.text, ctx)

        ctx.log(f"StructuralChunking: processing {len(document.elements)} root elements.")
        enc = tiktoken.get_encoding(self.encoding_name)
        chunks: list[TextChunk] = []
        chunk_index = 0

        # Flatten elements
        flat_elements: list[DocumentElement] = []

        def _flatten(elements: list[DocumentElement]) -> None:
            for el in elements:
                if el.content and el.content.strip():
                    flat_elements.append(el)
                # Note: MarkdownLoader currently produces a flat list, but
                # future loaders (e.g. HTML parsers) may emit nested elements.
                if el.children:
                    _flatten(el.children)

        _flatten(document.elements)

        if not flat_elements:
            return await self.chunk(document.text, ctx)

        buf: list[str] = []
        buf_tokens = 0
        buf_breadcrumbs: list[str] = []  # union of breadcrumbs for elements in buf

        def _flush_buffer() -> None:
            nonlocal chunk_index, buf, buf_tokens, buf_breadcrumbs
            if not buf:
                return
            chunks.append(
                TextChunk(
                    text="\n\n".join(buf),
                    index=chunk_index,
                    metadata={
                        "strategy": "structural_chunking",
                        "token_count": buf_tokens,
                        "breadcrumbs": list(buf_breadcrumbs),
                    },
                )
            )
            chunk_index += 1
            buf = []
            buf_tokens = 0
            buf_breadcrumbs = []

        sep_tokens = len(enc.encode("\n\n"))

        for el in flat_elements:
            # Build element text with context prefix
            prefix = " > ".join(el.breadcrumbs) if el.breadcrumbs else ""
            # Don't duplicate the prefix if the element
            # content already starts with it (e.g. headers)
            if prefix and el.type != "header":
                el_text = f"{prefix}\n{el.content}"
            else:
                el_text = el.content or ""

            el_tokens = len(enc.encode(el_text, disallowed_special=()))

            if el_tokens > self.max_tokens:
                # Emit current buffer first
                _flush_buffer()

                # Delegate the huge element
                ctx.log(f"Delegating oversized element ({el_tokens} tokens) to fallback chunker")
                sub_chunks = await self.fallback_chunker.chunk(el.content or "", ctx)
                total_parts = len(sub_chunks.chunks)
                for idx, sc in enumerate(sub_chunks.chunks, start=1):
                    part_suffix = f" [Part {idx}/{total_parts}]" if total_parts > 1 else ""

                    prefix_str = ""
                    if prefix and el.type != "header":
                        prefix_str = f"{prefix}{part_suffix}\n"
                    elif total_parts > 1:
                        prefix_str = f"[Fragmented Element - Part {idx}/{total_parts}]\n"

                    final_text = f"{prefix_str}{sc.text}"
                    final_tokens = len(enc.encode(final_text, disallowed_special=()))

                    if final_tokens > self.max_tokens:
                        ctx.log(
                            f"StructuralChunking warning: Fallback chunk {idx}/{total_parts} "
                            f"exceeds max_tokens after prefixing "
                            f"({final_tokens} > {self.max_tokens})"
                        )

                    new_metadata = dict(sc.metadata)
                    new_metadata["token_count"] = final_tokens
                    new_metadata["breadcrumbs"] = list(el.breadcrumbs) if el.breadcrumbs else []

                    # No ``uid``: the pipeline assigns deterministic chunk
                    # ids after chunking and overwrites whatever is set here.
                    chunks.append(
                        TextChunk(
                            text=final_text,
                            index=chunk_index,
                            metadata=new_metadata,
                        )
                    )
                    chunk_index += 1
                continue

            candidate_tokens = buf_tokens + (sep_tokens + el_tokens if buf else el_tokens)

            if candidate_tokens <= self.max_tokens:
                buf.append(el_text)
                buf_tokens = candidate_tokens
                # Merge this element's breadcrumbs into the buffer's breadcrumb list
                for crumb in el.breadcrumbs or []:
                    if crumb not in buf_breadcrumbs:
                        buf_breadcrumbs.append(crumb)
            else:
                # Emit current buffer
                _flush_buffer()
                buf = [el_text]
                buf_tokens = el_tokens
                buf_breadcrumbs = list(el.breadcrumbs) if el.breadcrumbs else []

        # Emit any remaining buffer
        _flush_buffer()

        ctx.log(f"StructuralChunking produced {len(chunks)} chunks")
        return TextChunks(chunks=chunks)
