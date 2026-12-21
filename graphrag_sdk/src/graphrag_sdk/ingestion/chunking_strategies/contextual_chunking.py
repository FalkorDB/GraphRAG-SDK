# GraphRAG SDK — Ingestion: Contextual Chunking
#
# Anthropic's approach: for each chunk, ask the LLM to generate a
# short context summary ("This chunk is from Chapter 3, describing
# Elias's confrontation with the harbor master...") and prepend it
# to the chunk text before embedding.
#
# Better context per chunk → better retrieval for co-reference and
# cross-document questions.
#
# Cost: 1 extra LLM call per chunk during ingestion.
# Reference: https://www.anthropic.com/news/contextual-retrieval

from __future__ import annotations

import re

import tiktoken

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import DocumentOutput, TextChunk, TextChunks
from graphrag_sdk.core.providers import LLMInterface
from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy

_CONTEXT_PROMPT = (
    "Here is a document:\n"
    "<document>\n"
    "{full_document}\n"
    "</document>\n\n"
    "Here is a chunk from that document:\n"
    "<chunk>\n"
    "{chunk_text}\n"
    "</chunk>\n\n"
    "Write a short (1-2 sentence) context that situates this chunk within "
    "the overall document. Focus on who/what/where so that a reader of only "
    "this chunk can understand its place in the document. "
    "Reply with ONLY the context sentences, nothing else."
)

_PLACEHOLDER_RE = re.compile(r"\{(full_document|chunk_text)\}")


def _build_context_prompt(full_document: str, chunk_text: str) -> str:
    # One pass over the template only: chained str.replace() would rewrite
    # placeholder-like text inside the already-inserted document (#429).
    values = {"full_document": full_document, "chunk_text": chunk_text}
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], _CONTEXT_PROMPT)


class ContextualChunking(ChunkingStrategy):
    """Contextual chunking: chunking + LLM-generated context prefix.

    Each chunk gets a short LLM-generated context summary prepended to
    its text before storage and embedding.  This dramatically improves
    retrieval for questions that require cross-chunk co-reference
    resolution (e.g. pronouns, "the town", "the battle").

    Chunks are first produced by the ``base_chunker``, then enriched
    with LLM context in a single batched call.

    Args:
        llm: LLM provider used to generate context summaries.
        base_chunker: The underlying chunking strategy to use. When supplied,
            ``max_tokens`` and ``overlap_sentences`` must **not** be passed —
            configure those directly on the base chunker. If omitted, defaults to
            ``SentenceTokenCapChunking(max_tokens, overlap_sentences, encoding_name)``.
        max_tokens: Token cap per chunk for the default base chunker. Default 384.
            Ignored (and forbidden) when *base_chunker* is provided.
        overlap_sentences: Sentence overlap for the default base chunker. Default 2.
            Ignored (and forbidden) when *base_chunker* is provided.
        encoding_name: tiktoken encoding for token counting (document
            truncation and chunk ``token_count`` metadata). With a custom
            *base_chunker*, an explicit value overrides the encoding inherited
            from the base chunker's ``encoding_name`` attribute (falling back
            to ``cl100k_base`` when the base chunker has none, or when its
            value is not a tiktoken encoding). Without a
            *base_chunker*, it also configures the default base chunker.
            Default ``cl100k_base``.
        max_document_tokens: Maximum tokens of the source document included in each
            context prompt. Documents exceeding this are truncated before being sent
            to the LLM, preventing context-window overflows on large inputs. Default 16 000.

    Example::

        # No base chunker — shorthand kwargs configure the default one
        chunker = ContextualChunking(llm=my_llm, max_tokens=256, overlap_sentences=1)

        # Custom base chunker — configure it directly; its encoding is inherited
        chunker = ContextualChunking(llm=my_llm, base_chunker=StructuralChunking(max_tokens=384))
        result = await chunker.chunk_document(doc, ctx)
    """

    _UNSET = object()  # sentinel for "caller did not pass this kwarg"

    def __init__(
        self,
        llm: LLMInterface,
        base_chunker: ChunkingStrategy | None = None,
        max_tokens: int | object = _UNSET,
        overlap_sentences: int | object = _UNSET,
        encoding_name: str | object = _UNSET,
        max_document_tokens: int = 16_000,
    ) -> None:
        super().__init__()
        self.llm = llm

        if encoding_name is not ContextualChunking._UNSET and not isinstance(encoding_name, str):
            raise TypeError("ContextualChunking: encoding_name must be a string.")

        if base_chunker is not None:
            # max_tokens/overlap_sentences only configure the default base
            # chunker. encoding_name stays allowed: it selects the encoding
            # for document-truncation token counting, overriding the one
            # inherited from the base chunker below.
            _conflicts = [
                name
                for name, val in (
                    ("max_tokens", max_tokens),
                    ("overlap_sentences", overlap_sentences),
                )
                if val is not ContextualChunking._UNSET
            ]
            if _conflicts:
                raise TypeError(
                    f"ContextualChunking: {', '.join(_conflicts)} "
                    "cannot be used together with 'base_chunker'. "
                    "Configure those parameters on the base_chunker directly."
                )
            self.base_chunker = base_chunker
            if isinstance(encoding_name, str):
                _encoding_name = encoding_name
            else:
                # Inherit the base chunker's tokenizer (e.g. a sentence
                # chunker configured with o200k_base) so max_document_tokens
                # is counted the way the caller configured chunking, instead
                # of silently assuming cl100k_base. Base chunkers without an
                # encoding_name (fixed-size, callable, ...) keep the default.
                _base_encoding = getattr(base_chunker, "encoding_name", None)
                _encoding_name = "cl100k_base"
                if isinstance(_base_encoding, str) and _base_encoding:
                    # A custom base chunker may carry an encoding_name that
                    # is not a tiktoken encoding at all (e.g. "utf-8" for
                    # its own byte counting). That worked before inheritance
                    # existed, so only inherit values tiktoken supports and
                    # keep the cl100k_base fallback otherwise. Validate by
                    # name only: get_encoding() would load the tokenizer
                    # (downloading its BPE data on a cold cache), so merely
                    # constructing this chunker must not require network.
                    if _base_encoding in tiktoken.list_encoding_names():
                        _encoding_name = _base_encoding
        else:
            _max_tokens = max_tokens if max_tokens is not ContextualChunking._UNSET else 384
            _overlap = (
                overlap_sentences if overlap_sentences is not ContextualChunking._UNSET else 2
            )
            _encoding_name = encoding_name if isinstance(encoding_name, str) else "cl100k_base"

            from graphrag_sdk.ingestion.chunking_strategies.sentence_token_cap import (
                SentenceTokenCapChunking,
            )

            self.base_chunker = SentenceTokenCapChunking(
                max_tokens=_max_tokens,
                overlap_sentences=_overlap,
                encoding_name=_encoding_name,
            )

        self.encoding_name = _encoding_name
        self.max_document_tokens = max_document_tokens

    async def chunk(self, text: str, ctx: Context) -> TextChunks:
        ctx.log(f"Chunking text via base chunker: {self.base_chunker.__class__.__name__}")
        raw_chunks = await self.base_chunker.chunk(text, ctx)
        return await self._enrich_chunks(raw_chunks, text, ctx)

    async def chunk_document(self, document: DocumentOutput, ctx: Context) -> TextChunks:
        ctx.log(f"Chunking document via base chunker: {self.base_chunker.__class__.__name__}")
        raw_chunks = await self.base_chunker.chunk_document(document, ctx)
        return await self._enrich_chunks(raw_chunks, document.text, ctx)

    async def _enrich_chunks(
        self, raw_chunks: TextChunks, document_text: str, ctx: Context
    ) -> TextChunks:
        if not raw_chunks.chunks:
            return raw_chunks

        enc = tiktoken.get_encoding(self.encoding_name)

        # Truncate the document reference to avoid exceeding the LLM context window.
        # disallowed_special=(): document / LLM text containing a literal
        # special-token string (e.g. "<|start|>") is ordinary input to
        # count, not a control token; the default would raise ValueError.
        doc_tokens = enc.encode(document_text, disallowed_special=())
        if len(doc_tokens) > self.max_document_tokens:
            ctx.log(
                f"Document ({len(doc_tokens)} tokens) exceeds max_document_tokens "
                f"({self.max_document_tokens}); truncating for context prompts."
            )
            # Decode the token bytes rather than the tokens: enc.decode() replaces a
            # character the cut falls inside with U+FFFD, which is absent from the
            # document and reads as corruption to the LLM.
            document_ref = enc.decode_bytes(doc_tokens[: self.max_document_tokens]).decode(
                "utf-8", errors="ignore"
            )
        else:
            document_ref = document_text

        prompts = [_build_context_prompt(document_ref, chunk.text) for chunk in raw_chunks.chunks]

        ctx.log(f"Generating context for {len(prompts)} chunks via LLM...")
        batch_results = await self.llm.abatch_invoke(prompts)

        # Build result map: index → context string
        context_map: dict[int, str] = {}
        for item in batch_results:
            if item.ok:
                context_map[item.index] = item.response.content.strip()
            else:
                ctx.log(
                    f"Context generation failed for chunk {item.index}: {item.error}",
                )
                context_map[item.index] = ""

        # Build final TextChunk list
        enriched_chunks: list[TextChunk] = []
        for i, chunk in enumerate(raw_chunks.chunks):
            context = context_map.get(i, "")
            enriched_text = f"{context}\n\n{chunk.text}" if context else chunk.text

            # Merge metadata
            new_metadata = dict(chunk.metadata)
            new_metadata.update(
                {
                    "contextual_enriched": bool(context),
                    "context_prefix": context,
                    "original_chunk": chunk.text,
                    "token_count": len(enc.encode(enriched_text, disallowed_special=())),
                    "char_count": len(enriched_text),
                    "strategy": "contextual_chunking",
                    "base_strategy": chunk.metadata.get("strategy"),
                }
            )

            enriched_chunks.append(
                TextChunk(
                    text=enriched_text,
                    index=chunk.index,
                    metadata=new_metadata,
                    uid=chunk.uid,  # Preserve the UID for graph provenance
                )
            )

        ctx.log(f"ContextualChunking produced {len(enriched_chunks)} enriched chunks")
        return TextChunks(chunks=enriched_chunks)
