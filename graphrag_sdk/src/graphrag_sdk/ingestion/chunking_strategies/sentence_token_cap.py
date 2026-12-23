# GraphRAG SDK — Ingestion: Sentence + Token Cap Chunking
#
# Best of both worlds: never splits mid-sentence (sentence boundaries via
# regex) AND enforces a token cap per chunk (via tiktoken).
# No LLM or embedder needed — tiktoken is a core dependency.

from __future__ import annotations

import re

import tiktoken

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import TextChunk, TextChunks
from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class SentenceTokenCapChunking(ChunkingStrategy):
    """Sentence-boundary chunking with a hard token cap per chunk.

    Splits text at sentence endings then greedily merges sentences into
    chunks as long as the total token count stays within ``max_tokens``.
    Once adding the next sentence would exceed the cap, the current chunk
    is emitted and a new one begins, overlapping by ``overlap_sentences``
    sentences for context continuity.

    Args:
        max_tokens: Token cap per chunk. Default 384.

            384 was originally chosen to match GLiNER's ``config.max_len``,
            because the entity extractor called ``predict_entities()`` on whole
            chunks and silently dropped anything past that limit. **Both of
            those facts have since changed**: the extractor now windows long
            text, and the default model's limit is 2048. The NER argument for
            384 no longer applies.

            384 is still the default because it independently won on a second,
            larger effect. The relationship extractor returns a roughly constant
            number of relationships per call regardless of how much text it is
            given — doubling the input grew the reply by 1.3% — so smaller
            chunks mean more calls and more extracted facts. Measured on an
            11-document benchmark with the current default model, chunk 384 vs
            768: entity F1 0.574 vs 0.563, relation F1 0.237 vs 0.223. With the
            previous model, quality fell monotonically as chunks grew
            (0.233 / 0.221 / 0.204 at 384 / 768 / 1536).

            Note this cuts against most RAG guidance, which suggests 1024+.
            Those defaults come from pipelines that use an LLM for entity
            extraction and do not share this per-call ceiling.

            Raising the cap is therefore a way to trade recall for lower cost,
            not a quality improvement.
        overlap_sentences: Sentences shared between consecutive chunks. Default 2.
        encoding_name: tiktoken encoding to use. Default ``cl100k_base`` (GPT-4/3.5).
        max_overlap_fraction: Most of a chunk's tokens the next chunk may
            repeat (``0.5``: each chunk advances by at least half its tokens).
            Default ``None``: only ``overlap_sentences`` limits the overlap.

    Example::

        chunker = SentenceTokenCapChunking(max_tokens=384, overlap_sentences=2)
        result = await chunker.chunk(text, ctx)
    """

    def __init__(
        self,
        max_tokens: int = 384,
        overlap_sentences: int = 2,
        encoding_name: str = "cl100k_base",
        max_overlap_fraction: float | None = None,
    ) -> None:
        super().__init__()
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be non-negative")
        self.max_tokens = max_tokens
        self.overlap_sentences = overlap_sentences
        self.encoding_name = encoding_name
        self.max_overlap_fraction = max_overlap_fraction

    async def chunk(self, text: str, ctx: Context) -> TextChunks:
        ctx.log(
            f"Chunking text ({len(text)} chars) with "
            f"SentenceTokenCapChunking(max_tokens={self.max_tokens}, "
            f"overlap={self.overlap_sentences})"
        )

        enc = tiktoken.get_encoding(self.encoding_name)

        sentences = [s.strip() for s in _SENTENCE_END.split(text.strip()) if s.strip()]
        token_counts = [len(enc.encode(s, disallowed_special=())) for s in sentences]

        chunks: list[TextChunk] = []
        index = 0
        start = 0

        while start < len(sentences):
            buf: list[str] = []
            buf_tokens = 0
            j = start

            while j < len(sentences):
                # The cap applies to the chunk as it will be stored, so count
                # the joined text rather than the sentences added up: a space
                # join does not always cost a whole extra token, and summing
                # per-sentence counts overstates the chunk.
                candidate = " ".join([*buf, sentences[j]])
                # A chunk can hold text that looks like a special token, which
                # the encoder refuses unless told to encode it as ordinary text.
                candidate_tokens = len(enc.encode(candidate, disallowed_special=()))
                if candidate_tokens <= self.max_tokens:
                    buf.append(sentences[j])
                    buf_tokens = candidate_tokens
                    j += 1
                else:
                    break

            if not buf:
                # Single sentence exceeds cap — emit as-is
                buf = [sentences[start]]
                buf_tokens = token_counts[start]
                j = start + 1

            chunk_text = " ".join(buf)
            chunks.append(
                TextChunk(
                    text=chunk_text,
                    index=index,
                    metadata={
                        "strategy": "sentence_token_cap",
                        "max_tokens": self.max_tokens,
                        # Sentences the next chunk repeats; set below.
                        "overlap_sentences": 0,
                        "token_count": buf_tokens,
                        "sentence_count": len(buf),
                        "char_count": len(chunk_text),
                    },
                )
            )
            index += 1

            if j >= len(sentences):
                break

            # Roll back by overlap_sentences for next window
            overlap = self.overlap_sentences
            if self.max_overlap_fraction is not None:
                budget = buf_tokens * self.max_overlap_fraction
                kept = repeated = 0
                while kept < overlap and j - kept - 1 > start:
                    repeated += token_counts[j - kept - 1]
                    if repeated > budget:
                        break
                    kept += 1
                overlap = kept
            start = max(j - overlap, start + 1)
            chunks[-1].metadata["overlap_sentences"] = j - start

        ctx.log(f"SentenceTokenCapChunking produced {len(chunks)} chunks")
        return TextChunks(chunks=chunks)
