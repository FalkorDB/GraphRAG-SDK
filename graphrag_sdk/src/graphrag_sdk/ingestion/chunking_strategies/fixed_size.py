# GraphRAG SDK — Ingestion: Fixed-Size Chunking

from __future__ import annotations

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import TextChunk, TextChunks
from graphrag_sdk.ingestion.chunking_strategies.base import ChunkingStrategy


class FixedSizeChunking(ChunkingStrategy):
    """Split text into fixed-size character windows with optional overlap.

    Args:
        chunk_size: Maximum number of characters per chunk. Defaults to
            1000 for general-purpose use; the GraphRAG-Bench benchmark
            configuration uses ``chunk_size=1500`` for richer per-extraction
            context, which trades more LLM tokens per call for better
            entity/relationship recall.
        chunk_overlap: Number of overlapping characters between consecutive
            chunks. ~10% of ``chunk_size`` is a reasonable default —
            prevents entity loss at chunk boundaries.

    Example::

        # Default — fast, small chunks
        chunker = FixedSizeChunking()

        # Benchmark-tuned — better recall, more tokens
        chunker = FixedSizeChunking(chunk_size=1500, chunk_overlap=200)
    """

    def __init__(
        self,
        chunk_size: int = 1000,  # Default 1000 chars; benchmark uses 1500 for richer context
        chunk_overlap: int = 100,  # ~10% overlap prevents entity loss at chunk boundaries
    ) -> None:
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def chunk(self, text: str, ctx: Context) -> TextChunks:
        ctx.log(
            f"Chunking text ({len(text)} chars) with "
            f"size={self.chunk_size}, overlap={self.chunk_overlap}"
        )

        chunks: list[TextChunk] = []
        step = self.chunk_size - self.chunk_overlap
        start = 0
        index = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk_text = text[start:end]

            if chunk_text.strip():  # Skip purely whitespace chunks
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        index=index,
                        metadata={
                            "start_char": start,
                            "end_char": end,
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.chunk_overlap,
                        },
                    )
                )
                index += 1

            if end == len(text):
                # Another window would only repeat this one's overlap
                break

            start += step

        ctx.log(f"Created {len(chunks)} chunks")
        return TextChunks(chunks=chunks)
