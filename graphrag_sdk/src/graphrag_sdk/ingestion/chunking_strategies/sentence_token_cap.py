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
from graphrag_sdk.ingestion.evidence import SENTENCE_END

_SENTENCE_END = re.compile(SENTENCE_END)

# How close to the cap a chunk may get before the running token count is
# re-derived from the joined text. Encoding " " + sentence carries the merge
# at the boundary, so the running total is exact for every append that stays
# this far below the cap; re-encoding is only needed where a token of drift
# could change whether the next sentence fits.
_RECOUNT_MARGIN = 8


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

        # Each sentence after the first carries its own joiner: a space where
        # the text has whitespace, nothing where CJK sentences are adjacent.
        text = text.strip()
        ends = [m.end() for m in _SENTENCE_END.finditer(text)]
        pieces = [text[lo:hi] for lo, hi in zip([0, *ends], [*ends, len(text)]) if lo < hi]
        sentences = [" " + s.lstrip() if s[0].isspace() else s for s in pieces]
        # Cost of appending a sentence to a chunk: the joiner plus the
        # sentence. Encoding the joiner with the sentence carries the merge at
        # the boundary, so a chunk's token count can be carried forward instead
        # of re-derived from the whole chunk on every append.
        join_token_counts = [len(enc.encode(s, disallowed_special=())) for s in sentences]

        def standalone_tokens(i: int) -> int:
            return len(enc.encode(sentences[i].lstrip(), disallowed_special=()))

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
                if not buf:
                    first_tokens = standalone_tokens(j)
                    if first_tokens > self.max_tokens:
                        break
                    buf.append(sentences[j].lstrip())
                    buf_tokens = first_tokens
                    j += 1
                    continue

                # Carrying the running total forward and adding only the
                # joiner and the new sentence keeps this linear: encoding
                # the prefixed sentence already includes the merge at the boundary,
                # so re-encoding the whole chunk is only needed once the chunk
                # is near the cap, where a token of drift could decide whether
                # the next sentence fits.
                running_tokens = buf_tokens + join_token_counts[j]
                if running_tokens <= self.max_tokens - _RECOUNT_MARGIN:
                    buf.append(sentences[j])
                    buf_tokens = running_tokens
                    j += 1
                    continue

                candidate = "".join([*buf, sentences[j]])
                # A chunk can hold text that looks like a special token, which
                # the encoder refuses unless told to encode it as ordinary text.
                candidate_tokens = len(enc.encode(candidate, disallowed_special=()))
                if candidate_tokens <= self.max_tokens:
                    buf.append(sentences[j])
                    buf_tokens = candidate_tokens
                    j += 1
                    continue
                break

            if not buf:
                # Single sentence exceeds cap — emit as-is
                buf = [sentences[start].lstrip()]
                buf_tokens = standalone_tokens(start)
                j = start + 1

            chunk_text = "".join(buf)
            # Report the count of the text as stored, whatever route the
            # running total took to get here.
            buf_tokens = len(enc.encode(chunk_text, disallowed_special=()))
            # Sentences joined without a space can encode to more tokens
            # together than apart, which the running total does not see: give
            # sentences back until the stored text is within the cap.
            while buf_tokens > self.max_tokens and len(buf) > 1:
                buf.pop()
                j -= 1
                chunk_text = "".join(buf)
                buf_tokens = len(enc.encode(chunk_text, disallowed_special=()))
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
                kept = 0
                while kept < overlap and j - kept - 1 > start:
                    repeated = "".join(sentences[j - kept - 1 : j])
                    if len(enc.encode(repeated, disallowed_special=())) > budget:
                        break
                    kept += 1
                overlap = kept
            start = max(j - overlap, start + 1)
            chunks[-1].metadata["overlap_sentences"] = j - start

        ctx.log(f"SentenceTokenCapChunking produced {len(chunks)} chunks")
        return TextChunks(chunks=chunks)
