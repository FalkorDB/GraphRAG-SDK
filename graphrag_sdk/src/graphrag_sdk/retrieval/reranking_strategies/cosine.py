# GraphRAG SDK — Retrieval: Cosine Reranker
# Embedding-based reranking using cosine similarity.

from __future__ import annotations

import logging

import numpy as np

from graphrag_sdk.core.context import Context
from graphrag_sdk.core.models import RetrieverResult, RetrieverResultItem
from graphrag_sdk.core.providers import Embedder
from graphrag_sdk.retrieval.reranking_strategies.base import RerankingStrategy

logger = logging.getLogger(__name__)


class CosineReranker(RerankingStrategy):
    """Rerank retrieval results by cosine similarity to the query.

    Batch-embeds the query and all item contents, computes cosine
    similarity, and returns the top_k items sorted by similarity. An item
    whose embedding failed ranks last, with a score of ``None``.

    Args:
        embedder: Embedding provider for vectorising texts.
        top_k: Maximum number of items to return.
    """

    def __init__(self, embedder: Embedder, top_k: int = 15) -> None:
        if top_k < 0:
            # A negative limit slices from the end: -1 returned every item but the last.
            raise ValueError(f"top_k must be zero or more, got {top_k}")
        self._embedder = embedder
        self._top_k = top_k

    async def rerank(
        self,
        query: str,
        result: RetrieverResult,
        ctx: Context,
    ) -> RetrieverResult:
        if not result.items:
            return result

        texts = [query] + [item.content for item in result.items]
        ctx.ensure_budget("cosine reranker embedding")
        vectors = await self._embedder.aembed_documents(
            texts,
            timeout=ctx.provider_timeout_seconds("cosine reranker embedding"),
        )

        query_vec = np.array(vectors[0])
        q_norm = np.linalg.norm(query_vec)
        if q_norm == 0:
            return RetrieverResult(items=result.items[: self._top_k], metadata=result.metadata)

        scored: list[tuple[int, float | None]] = []
        for i, vec in enumerate(vectors[1:]):
            # A failed embedding comes back as [] or None: there is no score.
            if vec is None or len(vec) == 0:
                scored.append((i, None))
                continue
            v = np.array(vec)
            v_norm = np.linalg.norm(v)
            if v_norm == 0:
                scored.append((i, 0.0))
            else:
                sim = float(np.dot(query_vec, v) / (q_norm * v_norm))
                scored.append((i, sim))

        # Unscored items sort below every similarity, including -1.0.
        scored.sort(key=lambda x: float("-inf") if x[1] is None else x[1], reverse=True)

        items = []
        for idx, score in scored[: self._top_k]:
            original = result.items[idx]
            items.append(
                RetrieverResultItem(
                    content=original.content,
                    metadata=original.metadata,
                    score=score,
                )
            )

        return RetrieverResult(items=items, metadata=result.metadata)
